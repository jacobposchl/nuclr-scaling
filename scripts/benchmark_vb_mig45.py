"""Matched VB kernel and live-loader benchmarks on one Slurm B200 MIG45."""

import argparse
import gc
import json
import os
import time
from collections import Counter
from contextlib import contextmanager
from functools import partial
from pathlib import Path

MODES = ("stock", "recompute", "fused_proj")
GIB = 2**30


def step_limits(allocation):
    # Validate the scheduler context before importing numerical libraries.
    env = os.environ
    step = env.get("SLURM_STEP_ID", "")
    if (env.get("SLURM_JOB_ID") != allocation or not step.isdecimal()
            or env.get("SLURM_JOB_PARTITION") != "b200-mig45"
            or int(env.get("SLURM_CPUS_PER_TASK", "0")) != 6):
        raise RuntimeError("Expected the specified six-CPU Slurm step on b200-mig45")
    cpus = sorted(os.sched_getaffinity(0))
    if not 1 <= len(cpus) <= 6:
        raise RuntimeError(f"Unexpected Slurm CPU affinity {cpus}")
    env.update(WANDB_MODE="disabled", TORCHINDUCTOR_COMPILE_THREADS="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", BLIS_NUM_THREADS="1")
    return dict(allocation=allocation, step=step, cpus=cpus,
                partition=env["SLURM_JOB_PARTITION"], mem_mib=env.get("SLURM_MEM_PER_NODE"))


def gpu_limits():
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one visible MIG device")
    torch.cuda.set_device(0)
    gpu = torch.cuda.get_device_properties(0)
    info = dict(name=gpu.name, capacity_gib=gpu.total_memory/GIB, sms=gpu.multi_processor_count)
    if "B200" not in gpu.name or not 40 <= info["capacity_gib"] <= 46:
        raise RuntimeError(f"Expected one B200 MIG45, received {info}")
    info["free_gib"] = torch.cuda.mem_get_info()[0]/GIB
    if info["free_gib"] < 32:
        raise RuntimeError(f"Insufficient free memory on the assigned instance {info}")
    # Only query the assigned MIG instance. Never read utilization on its parent.
    try:
        import pynvml as nv
        nv.nvmlInit()
        try:
            uuid = str(gpu.uuid).removeprefix("MIG-")
            handle = nv.nvmlDeviceGetHandleByUUID("MIG-" + uuid)
            if not nv.nvmlDeviceIsMigDeviceHandle(handle):
                raise RuntimeError("No MIG handle")
            nv.nvmlDeviceGetUtilizationRates(handle)
            info["instance_nvml"] = "supported"
        finally:
            nv.nvmlShutdown()
    except Exception as exc:
        info["instance_nvml"] = type(exc).__name__
    return info


def union_us(intervals):
    """Length of the union, counting concurrent kernels exactly once."""
    total = 0.0
    end = float("-inf")
    for start, stop in sorted(intervals):
        total += max(0.0, stop - max(start, end))
        end = max(end, stop)
    return total


def activity_summary(trace, wall_ms, updates):
    """Use CUDA timestamps, not CPU enqueue times."""
    durations = Counter()
    kernels, device = [], []
    for event in trace.events():
        if event.device_type.name != "CUDA":
            continue
        interval = (event.time_range.start, event.time_range.end)
        device.append(interval)
        if not event.name.lower().startswith(("memcpy", "memset", "[cuda memcpy", "[cuda memset")):
            kernels.append(interval)
            durations[event.name[:180]] += (interval[1] - interval[0])/1000
    if not kernels:
        return dict(error="No CUDA kernel events in this trace")
    wall = wall_ms * 1000
    active = union_us(kernels)
    all_cuda = union_us(device)
    if not 0 < active <= all_cuda <= wall * 1.001:
        raise RuntimeError("Inconsistent trace and wall clocks")
    return dict(updates=updates, wall_ms_per_update=wall_ms/updates,
                kernel_count=len(kernels), kernel_busy_pct=100*active/wall,
                device_busy_pct=100*all_cuda/wall, top_kernel_ms=durations.most_common(6))


def trace_activity(t, name, batches):
    import torch
    from scripts.benchmark_vb_5090 import timed

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as trace:
        block = timed(t, name, batches)
    return activity_summary(trace, block["ms"] * block["updates"], block["updates"])


@contextmanager
def trace_tail(row, updates):
    import torch

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as trace:
        torch.cuda.synchronize()
        start = time.perf_counter()
        yield
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
    row["activity"] = activity_summary(trace, elapsed * 1000, updates)
    print("LIVE_ACTIVITY", row["mode"], json.dumps(row["activity"]), flush=True)


def run_benchmark(args, report):
    import torch
    import triton
    from scripts.benchmark_vb_5090 import compare, trainer_for
    from scripts.benchmark_vb_live import trial
    from src.artifacts.lifecycle import atomic_json
    from src.utils.run_resources import check_free_storage

    args.base = args.output
    check_free_storage(args.base, 2)
    args.base.mkdir(parents=True, exist_ok=False)
    args.workers = 4
    args.micro = 6
    args.modes = args.profile = MODES
    args.trace = False  # Use the complete two-update activity trace instead.
    args.steps = args.block
    args.trace_updates = 12 if args.extended_live else 2
    report.update(complete=False, torch=str(torch.__version__), triton=triton.__version__,
                  seed=42, micro=6, batch=84, workers=args.workers, rounds=args.rounds,
                  block=args.block, checks={}, blocks=[], summary={}, profile={}, activity={},
                  live=[], live_warmup=4, live_updates=args.live, trace_updates=args.trace_updates)

    def save():
        atomic_json(args.base / "results.json", report)

    save()
    factory = partial(trainer_for, parcc=True)
    if not args.extended_live:
        torch.manual_seed(42)
        trainer = factory(args, args.micro)
        try:
            compare(trainer, args, report, save, activity=trace_activity)
            if set(report["activity"]) != set(MODES):
                raise RuntimeError("A variant failed the first-update numerical checks")
        finally:
            trainer.logger.finish()
        del trainer
        for name, row in report["summary"].items():
            row["speedup"] = row["pairs_s"]/report["summary"]["stock"]["pairs_s"]
            print("REPLAY", name, json.dumps(row), flush=True)
        save()
    else:
        report.update(rounds=0, block=0)

    # Fresh trainer per mode. Include CPU collation, loading and transfers.
    args.epoch = args.stress = False
    args.warm, args.steps = report["live_warmup"], args.live
    for name in MODES:
        gc.collect()
        torch.cuda.empty_cache()
        torch.manual_seed(42)
        row = dict(mode=name, micro=args.micro)
        report["live"].append(row)
        trial(args, name, args.micro, row, save, trainer_factory=factory, trace_tail=trace_tail)
        reference = report["live"][0]
        if (row["unit_counts"] != reference["unit_counts"]
                or [w for _, w in row["losses"]] != [w for _, w in reference["losses"]]):
            raise RuntimeError("Live retained neuron or positive-match counts differ")
        save()
    if any("error" in a for a in [*report["activity"].values(), *(r["activity"] for r in report["live"])]):
        raise RuntimeError("Missing CUDA activity, see measurements in results.json")
    report["complete"] = True
    save()
    print("COMPLETE", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allocation", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, choices=(2, 4), default=4)
    parser.add_argument("--block", type=int, choices=range(2, 6), default=4)
    parser.add_argument("--live", type=int, choices=range(4, 33), default=16)
    parser.add_argument("--extended-live", action="store_true",
                        help="Live only, with 12 extra traced updates per variant after timing")
    args = parser.parse_args()
    report = step_limits(args.allocation)
    from src.nuclr_runtime import configure_nuclr_allocator
    configure_nuclr_allocator()
    report["gpu"] = gpu_limits()
    print("RESOURCES", json.dumps(report), flush=True)
    run_benchmark(args, report)


if __name__ == "__main__":
    main()
