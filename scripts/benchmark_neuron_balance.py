"""Profile a 2 x 2 packing/allocator experiment with production NuCLR components.

Real, deterministic CPU view pairs in an 84-pair update. Includes collation,
prefetch, transfer, BF16 forward/backward, weighted gradient accumulation and
AdamW. Separate processes isolate the allocator. No checkpoints or W&B.
"""
import argparse
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import zlib

from scripts.nuclr_batch_plan import SPLITS
from src.artifacts.lifecycle import atomic_json


def collate_update(pairs, micro, policy):
    from scripts.validate_neuron_balance import grouped, sizes
    counts = sizes(pairs)
    # Check the same data and retained identities after undoing the permutation.
    checks = [None] * len(pairs)
    batches = []
    for group, x in grouped(pairs, micro, policy):
        bins = x["model_inputs"]["bins"].numpy()
        begin = 0
        for i in group:
            end = begin + counts[i]
            view1, view2 = pairs[i]
            checks[i] = (view1["unit_seqlen"], view2["unit_seqlen"],
                         zlib.crc32(bins[begin:end]), zlib.crc32("\0".join(x["unit_ids"][begin:end].tolist()).encode()))
            begin = end
        assert len(bins) == begin
        batches.append(x)
    return (batches, dict(crc=hashlib.sha256(json.dumps(checks).encode()).hexdigest(),
                          units=sum(counts), usable=sum(n > 0 for n in counts),
                          max_units=max(len(x["unit_ids"]) for x in batches)))


def train_update(batches, model, loss_fn, acc):
    import torch
    from scripts.validate_neuron_balance import objective
    from src.utils import move_to_device
    for cpu_batch in batches:
        x = move_to_device(cpu_batch, torch.device("cuda"))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = model(**x["model_inputs"])
            if not torch.isfinite(z).all():
                raise ValueError("Nonfinite embeddings")
            loss, logs = objective(loss_fn, z, x)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite loss")
        acc.backward(loss, logs)
        del x, z, loss
    result = acc.step()
    if not result:
        raise ValueError("Empty optimizer update")
    return result


def run_trial(args):
    import torch
    from scripts.validate_neuron_balance import MICRO, Pairs, components, optimizer
    from src.trainers.gradient_accumulation import GradientAccumulator

    name, policy, allocator = args.trial
    path = args.output / f"{name}-{policy}-{allocator}.json"
    torch.set_num_threads(1)
    micro = args.micro or MICRO[name]
    torch.cuda.set_device(0)
    model, loss_fn, settings = components(name, args.seed, compile_kernels=name != "ibl")
    model.train()
    settings.update(micro=micro, policy=policy, allocator=os.environ["PYTORCH_ALLOC_CONF"],
                    backend=torch.cuda.memory.get_allocator_backend(), workers=args.workers,
                    warmup=args.warmup, repeats=args.repeats, steps=args.steps)
    n = args.warmup + args.repeats * args.steps
    ds = Pairs(name, model, args.seed, n)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=None, collate_fn=partial(collate_update, micro=micro, policy=policy),
        num_workers=args.workers, multiprocessing_context="fork", prefetch_factor=1, pin_memory=True,
        timeout=120)
    opt = optimizer(model, loss_fn, settings)
    acc = GradientAccumulator(opt, weighted=True)
    result = dict(name=name, settings=settings, status="running", blocks=[], updates=[])
    stream = iter(loader)
    try:
        for rep in range(args.repeats + 1):
            length = args.warmup if not rep else args.steps
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            prior = torch.cuda.memory_stats()["num_alloc_retries"]
            wait = 0.
            start = time.perf_counter()
            for _ in range(length):
                begin = time.perf_counter()
                batches, row = next(stream)
                wait += time.perf_counter()-begin
                logs = train_update(batches, model, loss_fn, acc)
                row.update(loss=logs["train/loss"], matches=logs["train/loss_weight"], passes=len(batches))
                result["updates"].append(row)
                del batches
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-start
            mem = torch.cuda.memory_stats()
            block = dict(block=rep, pairs=length*84, seconds=elapsed, input_wait_s=wait,
                         pairs_per_s=length*84/elapsed, allocated=torch.cuda.max_memory_allocated()/2**30,
                         reserved=torch.cuda.max_memory_reserved()/2**30,
                         split=mem["inactive_split_bytes.all.peak"]/2**30,
                         retries=mem["num_alloc_retries"]-prior)
            print(name, policy, allocator, rep, block, flush=True)
            result["blocks"].append(block)
            atomic_json(path, result)
        if not all(p.isfinite().all() for group in opt.param_groups for p in group["params"]):
            raise ValueError("Nonfinite parameters")
        result["status"] = "completed"
    except torch.OutOfMemoryError as error:
        result.update(status="oom", detail=str(error))
        print(name, policy, allocator, "OOM", len(result["updates"]), flush=True)
    atomic_json(path, result)


def suite(args):
    args.output.mkdir(exist_ok=False, parents=True)
    results = {}
    order = [("consecutive", "default"), ("balanced", "expand"),
             ("balanced", "default"), ("consecutive", "expand")]
    # Rotate condition order across datasets to reduce systematic startup bias.
    for i, name in enumerate(args.datasets):
        baseline = None
        for policy, allocator in order[i:] + order[:i]:
            setting = "expandable_segments:" + ("True" if allocator == "expand" else "False")
            env = dict(os.environ, PYTORCH_ALLOC_CONF=setting, PYTORCH_CUDA_ALLOC_CONF=setting,
                       TORCHINDUCTOR_COMPILE_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                       MKL_NUM_THREADS="1")
            key = f"{name}-{policy}-{allocator}"
            print("START", key, flush=True)
            cmd = [sys.executable, "-u", "-m", "scripts.benchmark_neuron_balance",
                   *sys.argv[1:], "--trial", name, policy, allocator]
            # The nested run directory exceeds Linux's AF_UNIX path limit
            # for the file-descriptor sharing sockets used by DataLoader.
            # Only ephemeral IPC and temporary files use this private path.
            with tempfile.TemporaryDirectory(prefix="nuclr-", dir="/tmp") as scratch:
                env["TMPDIR"] = scratch
                subprocess.run(cmd, env=env, check=True)
            result = json.loads((args.output / f"{key}.json").read_text())
            if result["status"] == "completed":
                matched = [(r["crc"], r["matches"], r["units"], r["usable"]) for r in result["updates"]]
                if baseline is None:
                    baseline = matched
                if matched != baseline:
                    raise ValueError(f"{key}: changed window content, identity or loss weight")
            results[key] = dict(status=result["status"], blocks=result["blocks"],
                                micro=result["settings"]["micro"],
                                usable=sum(r["usable"] for r in result["updates"][args.warmup:]),
                                max_units=max((r["max_units"] for r in result["updates"][args.warmup:]), default=0))
            atomic_json(args.output / "summary.json", results)
    if any(row["status"] != "completed" for row in results.values()):
        raise RuntimeError("Incomplete comparison, inspect trial OOM records")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", choices=SPLITS, nargs="+", default=list(SPLITS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--micro", type=int)
    parser.add_argument("--trial", nargs=3)
    args = parser.parse_args()
    if args.micro and (args.micro < 1 or 84 % args.micro):
        parser.error("Micro-batch size must divide 84")
    if args.trial:
        run_trial(args)
    else:
        suite(args)
