"""VB on a single RTX 5090. Compare full fixed-input updates before live trials."""

import argparse
from collections import Counter
from contextlib import contextmanager
from itertools import islice, pairwise
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys

from src.nuclr_runtime import configure_nuclr_allocator

if __name__ == "__main__":
    configure_nuclr_allocator()
    os.environ["WANDB_MODE"] = "disabled"
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")

import torch
import triton
from omegaconf import OmegaConf

from scripts.benchmark_vb_b200 import configuration, pair_digest
from scripts.benchmark_vb_temporal import layer_check, run, snapshot, variant
from scripts.profile_vb_b200 import instrument
from src.artifacts.lifecycle import atomic_json
from src.utils import instantiate
from src.utils.run_resources import check_free_storage, require_idle_gpu


def trainer_for(args, micro, *, parcc=False):
    args.candidate = micro
    args.check_inputs = not parcc  # PARCC uses the preset registry and data root.
    cfg = configuration(args)
    trainer = instantiate(cfg.trainer, cfg=cfg)
    if (len(trainer.train_dataset.recording_ids), trainer.optimizer_steps_per_epoch,
            trainer.accumulation_steps, len(trainer.train_loader)) != (88, 448, 84 // micro, 37598 // micro):
        raise RuntimeError("Unexpected VB setup")
    OmegaConf.save(trainer.cfg, args.output / f"vb-{micro}.yaml", resolve=True)
    return trainer


@contextmanager
def implementation(trainer, name):
    if name in ("stock", "recompute", "save_p", "save_both"):
        with variant(trainer.model, name):
            yield
    else:
        from scripts.vb_fast import optimized
        with optimized(trainer, name):
            yield


def replay_inputs(name, batches):
    if name not in ("stock", "recompute", "save_p", "save_both", "norm"):
        from scripts.vb_fast import prepare
        # Replay excludes CPU collation. The live loader includes this in workers.
        return [prepare(b) for b in batches]
    return batches


def timed(t, name, batches, gradients=None, *, half_update=False):
    batches = replay_inputs(name, batches)
    with implementation(t, name):
        result = run(t, "stock", batches, gradients=gradients, half_update=half_update)
    if not all(map(math.isfinite, result["losses"])):
        raise RuntimeError("Nonfinite loss")
    result["mode"] = name
    return result


def profile(t, name, batches):
    # Complete CPU-side packing before both the initial event and the wall timer.
    batches = replay_inputs(name, batches)
    marks = []

    def mark(label):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        marks.append((label, event))

    with instrument(t, mark):
        mark("other")
        block = timed(t, name, batches)
        mark("end")
        torch.cuda.synchronize()
    counts = Counter(k for k, _ in marks)
    if counts["optimizer"] != block["updates"]:
        raise ValueError("Missing updates")
    for phase, depth in [("temporal", 6), ("ffn", 10), ("spatial", 4), ("loss", 1)]:
        for suffix in ("_fwd", "_bwd"):
            if counts[phase + suffix] != depth * len(batches):
                raise ValueError(f"Incomplete {phase} profile {counts}")
    times = Counter()
    for (key, start), (_, stop) in pairwise(marks):
        times[key] += start.elapsed_time(stop) / block["updates"]
    block.update(ms_per_update=dict(times), events=dict(counts))
    return block


def compare(t, args, report, save, *, activity=None):
    loader = t.train_loader
    acc = t.accumulation_steps
    loader.sampler.set_epoch(0)
    torch.manual_seed(42)
    n = 3 + args.rounds * args.steps
    try:
        batches = list(islice(loader, n * acc))
    finally:
        loader.shutdown_workers()
    if len(batches) != n * acc or any(
        b is None or len(b["unit_seqlen"]) != 2 * args.micro for b in batches
    ):
        raise ValueError("Incomplete pairs")
    report["digests"] = [
        hashlib.sha256("".join(sorted(h for b in batches[i:i+acc] for h in pair_digest(b))).encode()).hexdigest()
        for i in range(0, len(batches), acc)
    ]
    report["units"] = [sum(len(b["unit_ids"]) for b in batches[i:i+acc])
                       for i in range(0, len(batches), acc)]
    print("Warming compiled VB model", flush=True)
    report["warmup"] = timed(t, "stock", batches[:3*acc])
    restore = snapshot(t)
    batches = batches[3*acc:]
    report["layer"] = layer_check(t.model)
    save()
    eligible = []
    for name in dict.fromkeys(["stock", *args.modes]):
        restore()
        if "error" in report["layer"].get(name, {}):
            print("Layer check failed", name, report["layer"][name], flush=True)
            continue
        grads = []
        block = timed(t, name, batches[:acc], gradients=grads)
        grad, loss = grads[0], block["losses"][0]
        if name == "stock":
            ref, base = grad, loss
        err = float((grad - ref).norm() / ref.norm())
        check = dict(grad_rel_l2=err, loss_abs=abs(loss-base),
                     cosine=float(torch.nn.functional.cosine_similarity(grad, ref, dim=0)))
        report["checks"][name] = check
        print("CHECK", name, check, flush=True)
        save()
        if err < .01 and abs(loss-base) < .005 and name in args.modes:
            eligible.append(name)
    if not eligible:
        raise ValueError("No valid candidates")
    for r in range(args.rounds):
        size = acc * args.steps
        group = batches[r*size:(r+1)*size]
        for name in eligible if r % 2 == 0 else reversed(eligible):
            restore()
            block = timed(t, name, group)
            block["round"] = r
            report["blocks"].append(block)
            print("BLOCK", name, r, round(block["pairs_s"], 2), round(block["allocated_gib"], 3), flush=True)
            save()
    for name in eligible:
        rows = [b for b in report["blocks"] if b["mode"] == name]
        ms = sum(b["ms"] for b in rows) / len(rows)
        report["summary"][name] = dict(ms=ms, pairs_s=84000/ms,
                                        peak_gib=max(b["allocated_gib"] for b in rows))
        if name in args.profile:
            restore()
            profile(t, name, batches[:acc])
            restore()
            p = profile(t, name, batches[:size])
            p["control_ms"] = rows[0]["ms"]
            report["profile"][name] = p
            print("PROFILE", name, json.dumps(p), flush=True)
            save()
    if activity is not None:
        for name in eligible:
            restore()
            report["activity"][name] = activity(t, name, batches[:2*acc])
            print("ACTIVITY", name, json.dumps(report["activity"][name]), flush=True)
            save()
    if args.trace:
        from scripts.profile_vb_b200 import trace_summary
        from src.utils.util import move_to_device
        restore()
        with implementation(t, "recompute"):
            b = move_to_device(batches[0], t.device)
            with torch.profiler.profile(activities=[
                torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA,
            ]) as trace:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    z = t.model(**b["model_inputs"])
                z.sum().backward()
                torch.cuda.synchronize()
        report["trace"] = trace_summary(trace)
        print("TRACE", json.dumps(report["trace"]), flush=True)
        save()
    if set(eligible) != set(args.modes):
        raise RuntimeError("Some requested candidates did not pass")


def compiler_headers(path):
    """Use existing CPython headers only for compiler subprocesses of this job."""
    if path is None:
        return
    if not (path / "Python.h").is_file():
        raise FileNotFoundError(path / "Python.h")
    header = (path / "patchlevel.h").read_text()
    for key, n in zip(("MAJOR", "MINOR"), sys.version_info[:2]):
        if not re.search(rf"^#define\s+PY_{key}_VERSION\s+{n}\b", header, re.M):
            raise ValueError("CPython header version mismatch")
    os.environ["CPATH"] = os.pathsep.join(filter(None, (str(path), os.getenv("CPATH"))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", default="/home/jposchl/data/processed")
    parser.add_argument("--python-include", type=Path)
    parser.add_argument("--micro", type=int, default=4, choices=(3, 4, 6, 7))
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 7))
    parser.add_argument("--steps", type=int, default=4, choices=range(2, 9))
    parser.add_argument("--rounds", type=int, default=4, choices=(2, 4, 6))
    parser.add_argument("--modes", nargs="+", default=["stock", "recompute", "save_p"])
    parser.add_argument("--profile", nargs="*", default=["stock", "recompute"])
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    compiler_headers(args.python_include)
    free = check_free_storage(args.output, 2)
    idle = require_idle_gpu(os.getenv("CUDA_VISIBLE_DEVICES", "0"))
    torch.set_num_threads(1)
    if torch.cuda.device_count() != 1 or "5090" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Select one idle RTX 5090")
    torch.cuda.set_device(0)
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(complete=False, torch=str(torch.__version__), triton=triton.__version__,
                  gpu=torch.cuda.get_device_name(), free_disk_gib=free, idle=idle,
                  seed=42, batch=84, micro=args.micro, workers=args.workers,
                  modes=args.modes, blocks=[], profile={}, checks={}, summary={})

    def save():
        atomic_json(args.output / "results.json", report)

    save()
    t = trainer_for(args, args.micro)
    try:
        compare(t, args, report, save)
        report["complete"] = True
        save()
        print("SUMMARY", json.dumps(report["summary"]), flush=True)
    finally:
        t.logger.finish()


if __name__ == "__main__":
    main()
