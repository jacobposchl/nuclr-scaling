"""Isolate the actual compiled VB FFN and screen projection layouts on a 5090."""

import argparse
import json
import os
from pathlib import Path
from statistics import median

from src.nuclr_runtime import configure_nuclr_allocator

if __name__ == "__main__":
    configure_nuclr_allocator()
    os.environ["WANDB_MODE"] = "disabled"
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")

import torch
import triton
from scripts.benchmark_vb_5090 import compiler_headers
from scripts.vb_geglu import feed_forward
from src.artifacts.lifecycle import atomic_json
from src.models.unit_encoders.nuclr import FFN
from src.utils.run_resources import check_free_storage, require_idle_gpu


def setup():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--python-include", type=Path, required=True)
    args = parser.parse_args()
    compiler_headers(args.python_include)
    idle = require_idle_gpu(os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    free = check_free_storage(args.output, 2)
    if torch.cuda.device_count() != 1 or "5090" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Select one idle RTX 5090")
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    torch.manual_seed(42)
    torch._dynamo.config.recompile_limit = 64
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  triton=triton.__version__, idle=idle, free_gib=free, complete=False, rows=[])
    return report, lambda: atomic_json(args.output / "results.json", report)


def measure(ops, repeats=10, rounds=5):
    """Median block times with alternating orders. No allocations in the event loop itself."""
    samples = {name: [] for name in ops}
    for op in ops.values():
        for _ in range(4):
            op()
    torch.cuda.synchronize()
    for r in range(rounds):
        for name in ops if r % 2 == 0 else reversed(ops):
            op = ops[name]
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(repeats):
                op()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) / repeats)
    return {name: round(median(v), 6) for name, v in samples.items()}


def random(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)


def matmuls(tokens, k, n):
    x, w, dy, bias = random(tokens, k), random(n, k), random(tokens, n), random(n)
    wt = w.T.contiguous()
    dx, y, dw = torch.empty_like(x), torch.empty_like(dy), torch.empty_like(w)
    dwt = torch.empty_like(wt)
    ops = dict(fwd=lambda: torch.addmm(bias, x, w.T, out=y),
               fwd_contig=lambda: torch.addmm(bias, x, wt, out=y),
               fwd_nobias=lambda: torch.mm(x, w.T, out=y),
               dx=lambda: torch.mm(dy, w, out=dx),
               dx_trans=lambda: torch.mm(dy, wt.T, out=dx),
               dw=lambda: torch.mm(dy.T, x, out=dw),
               dw_rev=lambda: torch.mm(x.T, dy, out=dwt),
               bias=lambda: dy.sum(0))
    results = {}
    default = torch.backends.cuda.preferred_blas_library()
    try:
        for backend in ("cublas", "cublaslt"):
            try:
                torch.backends.cuda.preferred_blas_library(backend)
                results[backend] = measure(ops)
            except (RuntimeError, ValueError) as exc:
                results[backend] = dict(error=str(exc)[:400])
    finally:
        torch.backends.cuda.preferred_blas_library(default)
    return results


def run_block(units, rank):
    layer = FFN(256, 4, 0.3, True).cuda().train()
    x = random(units, 20, 256) if rank == 3 else random(units * 20, 256)
    x.requires_grad_(True)
    dy = torch.randn_like(x)

    def step():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = feed_forward(layer, False, True, x)
        torch.autograd.grad(z, (x, *layer.parameters()), dy)

    ms = measure({"control": step}, repeats=6, rounds=4)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                             torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(3):
            step()
        torch.cuda.synchronize()
    # GPU annotations can span multiple kernels. Only retain device kernels/copies.
    activities = [(e.name[:300], round(e.time_range.elapsed_us(), 3)) for e in prof.events()
                  if e.device_type.name == "CUDA" and not e.name.startswith("##")]
    return dict(ms=ms["control"], kernels_us=activities, gpu_ms=sum(t for _, t in activities) / 3000)


def main():
    report, save = setup()
    for count in (6183, 3091, 6144, 3072):
        row = dict(units=count, tokens=count*20)
        report["rows"].append(row)
        if count in (6183, 3091):
            for rank in (3, 2):
                result = run_block(count, rank)
                row[f"rank{rank}"] = result
                print("BLOCK", count, rank, result["ms"], result["gpu_ms"], flush=True)
                save()
        for k, n in ((256, 2048), (1024, 256)):
            row[str(n)] = matmuls(count*20, k, n)
            print("PROJECT", count, n, json.dumps(row[str(n)]), flush=True)
            save()
    report["complete"] = True
    save()


if __name__ == "__main__":
    main()
