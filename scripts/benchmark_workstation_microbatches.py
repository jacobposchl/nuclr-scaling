"""Find NuCLR micro-batch limits on one idle GPU without publishing a run."""

import argparse
import gc
import io
import itertools
import json
import os
from pathlib import Path
import time

from src.nuclr_runtime import configure_nuclr_allocator

if __name__ == "__main__":
    configure_nuclr_allocator()
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")

import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from scripts.benchmark_pretraining_batches import check_gradients, full_population_stress
from src.artifacts.lifecycle import atomic_json
from src.utils import instantiate
from src.utils.run_resources import require_idle_gpu

PRESETS = {
    "vb": ("train_nuclr_vb_pretrain_parcc_50k", 88),
    "vc": ("train_nuclr_vc_pretrain_parcc_50k", 42),
    "ibl": ("train_nuclr_ibl_pretrain_qc_10m_parcc_50epochs", 391),
}
SIZES = [m for m in range(1, 85) if 84 % m == 0]


class FirstUpdates:
    """Truncate only iteration. The trainer already built the full epoch schedule."""

    def __init__(self, trainer, updates):
        self.loader = trainer.train_loader
        self.sampler = self.loader.sampler
        self.passes = trainer.accumulation_steps * updates

    def __len__(self):
        return self.passes

    def __iter__(self):
        return itertools.islice(self.loader, self.passes)


def sampled(trainer, args, row):
    warmup = 2
    stream = FirstUpdates(trainer, args.updates + warmup)
    trainer.train_loader = stream
    counts = []
    start = None

    def record(module, positional, kwargs, result):
        counts.append((len(kwargs["seqlen"]) // 2, len(kwargs["unit_ids"])))

    def after_step(*unused):
        nonlocal start
        row["completed"] += 1
        if row["completed"] == warmup:
            torch.cuda.synchronize()
            start = time.monotonic()

    row.update(completed=0, warmup=warmup)
    trainer.ssl_loss.register_forward_hook(record, with_kwargs=True)
    trainer.optimizer.register_step_post_hook(after_step)
    try:
        trainer.train_epoch()
        torch.cuda.synchronize()
        elapsed = time.monotonic() - start
        if trainer.train_step != warmup + args.updates or len(counts) != len(stream):
            raise RuntimeError("Incomplete benchmark updates")
        if not all(p.isfinite().all() for group in trainer.optimizer.param_groups for p in group["params"]):
            raise RuntimeError("Nonfinite trained parameters")
        row.update(usable_pairs=sum(n for n, _ in counts), max_neurons=max(u for _, u in counts),
                   timed_updates=args.updates, seconds=elapsed, pairs_per_s=args.updates * 84 / elapsed)
        # Size the trained encoder, projector, Adam and scheduler without disk writes.
        with io.BytesIO() as buffer:
            torch.save(dict(cfg=trainer.cfg, **{k: v.state_dict() for k, v in trainer.to_ckpt.items()}), buffer)
            row["checkpoint_bytes_estimate"] = buffer.tell()
        row["periodic_checkpoints"] = trainer.cfg.num_epochs // trainer.cfg.ckpt.every_n_epochs
    finally:
        stream.loader.shutdown_workers()


def trial(name, kind, micro, args):
    preset, sessions = PRESETS[name]
    with initialize_config_dir(config_dir=str(Path.cwd() / "configs"), version_base="1.2"):
        cfg = compose(config_name=preset)
    if cfg.batch_size != 84 or cfg.views.duration != 20 or cfg.ckpt.resume or cfg.ckpt.load_from:
        raise ValueError("Expected a fresh 84-pair, 20-second preset")
    cfg.data_root = str(args.data_root)
    cfg.dataset.registry = "configs/registries/allen_full_non_opto_ibl.json"
    cfg.num_workers = args.workers
    cfg.micro_batch_size = micro
    cfg.ckpt.enable = cfg.save_embs.enable = False
    cfg.wandb.mode = "disabled"
    cfg.output_dir = str(args.output)
    OmegaConf.update(cfg, "disable_pbar", True, force_add=True)
    trainer = instantiate(cfg.trainer, cfg=cfg)
    base = trainer.train_dataset.dataset
    if len(base.recording_ids) != sessions:
        raise ValueError("Unexpected training split")
    rid = max(base.recording_ids, key=lambda r: len(base._recordings[r][2]["rows"]))
    dataset, session, desc = base._recordings[rid]
    largest = dict(recording_id=rid, dataset_id=dataset, session_id=session, units=len(desc["rows"]))
    row = dict(dataset=name, mode=kind, micro=micro, accumulation=trainer.accumulation_steps,
               steps_per_epoch=trainer.optimizer_steps_per_epoch, sessions=sessions,
               largest=largest, seed=cfg.seed, compiled=cfg.compile_kernels)
    OmegaConf.save(trainer.cfg, args.output / f"{name}-{micro}.yaml", resolve=True)
    trainer.optimizer.register_step_pre_hook(check_gradients)
    torch.cuda.reset_peak_memory_stats()
    retries = torch.cuda.memory_stats()["num_alloc_retries"]
    try:
        if kind == "sampled":
            sampled(trainer, args, row)
        else:
            full_population_stress(trainer, largest, micro)
        row["status"] = "passed"
    except torch.OutOfMemoryError as exc:
        row.update(status="oom", detail=str(exc))
    finally:
        trainer.logger.finish()
    row.update(allocated_gib=torch.cuda.max_memory_allocated()/2**30,
               reserved_gib=torch.cuda.max_memory_reserved()/2**30,
               retries=torch.cuda.memory_stats()["num_alloc_retries"] - retries)
    if not any(s.get("is_expandable") for s in torch.cuda.memory_snapshot()):
        raise RuntimeError("No expandable CUDA segments in use")
    return row


def search(name, kind, args, report):
    # Measure 21 directly for all three cohorts. Also time the smaller reference
    # sizes and the conservative stress candidates for comparison.
    if kind == "sampled":
        probes = [21, 14, 28, 42] if name == "ibl" else [21, 6, 7]
    else:
        probes = [7, 12, 14, 21] if name == "ibl" else [4, 6]
    passed, failed = -1, len(SIZES)
    while probes or failed - passed > 1:
        i = SIZES.index(probes.pop(0)) if probes else (passed + failed) // 2
        micro = SIZES[i]
        print("START", name, kind, micro, flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        row = trial(name, kind, micro, args)
        report["trials"].append(row)
        print("RESULT", json.dumps(row), flush=True)
        atomic_json(args.output / "summary.json", report)
        if row["status"] == "passed":
            passed = max(passed, i)
        else:
            failed = min(failed, i)
        if passed >= failed:
            raise RuntimeError("Non-monotone memory results. Inspect recorded trials.")
    return SIZES[passed] if passed >= 0 else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--datasets", choices=PRESETS, nargs="+", default=list(PRESETS))
    parser.add_argument("--time-micros", nargs="+", type=int, choices=SIZES,
                        help="Time one explicit micro-batch per selected dataset, skipping the search")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--updates", type=int, default=12)
    args = parser.parse_args()
    if args.time_micros and len(args.time_micros) != len(args.datasets):
        parser.error("Supply one size per dataset")
    if not 1 <= args.updates <= 100 or not 1 <= args.workers <= 8:
        parser.error("Expected 1–100 timed updates and 1–8 workers")
    idle = require_idle_gpu(os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Select exactly one GPU")
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(gpu=torch.cuda.get_device_name(), capacity_gib=torch.cuda.get_device_properties(0).total_memory/2**30,
                  idle=idle, torch=str(torch.__version__), allocator=os.environ["PYTORCH_ALLOC_CONF"],
                  trials=[], limits={})
    for index, name in enumerate(args.datasets):
        if args.time_micros:
            gc.collect()
            torch.cuda.empty_cache()
            row = trial(name, "sampled", args.time_micros[index], args)
            report["trials"].append(row)
            print("RESULT", json.dumps(row), flush=True)
            atomic_json(args.output / "summary.json", report)
            continue
        report["limits"][name] = {}
        for mode in ("sampled", "stress"):
            report["limits"][name][mode] = search(name, mode, args, report)
            atomic_json(args.output / "summary.json", report)
    print("LIMITS", report["limits"], flush=True)


if __name__ == "__main__":
    main()
