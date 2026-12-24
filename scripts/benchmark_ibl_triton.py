"""Time disposable IBL-only NuCLR optimizer updates on a Betty B200 or MIG45."""

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import time

from src.nuclr_runtime import configure_nuclr_allocator

if __name__ == "__main__":
    configure_nuclr_allocator()
    os.environ.update(WANDB_MODE="disabled", TORCHINDUCTOR_COMPILE_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      NUMEXPR_NUM_THREADS="1", BLIS_NUM_THREADS="1")

import torch
import triton
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from scripts.benchmark_pretraining_batches import check_gradients
from scripts.benchmark_workstation_microbatches import FirstUpdates, PRESETS
from src.artifacts.lifecycle import atomic_json
from src.nn.nuclr_temporal import temporal_forward
from src.utils import instantiate


def device_info():
    job = os.getenv("SLURM_JOB_ID", "")
    partition = os.getenv("SLURM_JOB_PARTITION")
    if not job.isdecimal() or partition not in ("dgx-b200", "b200-mig45"):
        raise RuntimeError("Expected a Betty B200 or MIG45 Slurm job")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one visible GPU")
    torch.cuda.set_device(0)
    gpu = torch.cuda.get_device_properties(0)
    capacity = gpu.total_memory / 2**30
    if "B200" not in gpu.name or not (40 <= capacity <= 46 if partition == "b200-mig45" else capacity >= 160):
        raise RuntimeError(f"Unexpected device on {partition}: {gpu.name}, {capacity:.2f} GiB")
    return dict(job=job, step=os.getenv("SLURM_STEP_ID"), partition=partition, gpu=gpu.name,
                capacity_gib=capacity, sms=gpu.multi_processor_count, torch=str(torch.__version__),
                triton=triton.__version__, allocator=os.environ["PYTORCH_ALLOC_CONF"])


def measure(t, args):
    total = args.warmup + args.blocks * args.block_updates
    stream = FirstUpdates(t, total)
    t.train_loader = stream
    calls = Counter()
    counts, losses, blocks = [], [], []
    start = None
    steps = 0

    def executed(layer, inputs, output):
        calls[layer] += 1

    def retained(module, inputs, kwargs, result):
        logs = result[1]
        counts.append((len(kwargs["seqlen"]) // 2, len(kwargs["unit_ids"]), int(logs["train/loss_weight"])))
        losses.append(float(logs["train/loss"]))

    def check_warmup(optimizer, *unused):
        if steps + 1 == args.warmup:
            check_gradients(optimizer)

    def boundary(*unused):
        # The final optimizer hook fires before the iterator and workers shut down.
        nonlocal steps, start
        steps += 1
        if steps < args.warmup or (steps - args.warmup) % args.block_updates:
            return
        torch.cuda.synchronize()
        now = time.perf_counter()
        if start is not None:
            blocks.append(now - start)
            print(f"TIMED step={steps} seconds_per_update={blocks[-1] / args.block_updates:.4f}", flush=True)
        start = now

    layers = [b[0] for b in t.model.t_blocks] + [b[2] for b in t.model.st_blocks]
    for layer in layers:
        if layer.forward.__func__ is not temporal_forward:
            raise RuntimeError("Temporal Triton kernel was not installed")
        layer.register_forward_hook(executed)
    t.ssl_loss.register_forward_hook(retained, with_kwargs=True)
    t.optimizer.register_step_pre_hook(check_warmup)
    t.optimizer.register_step_post_hook(boundary)
    torch.cuda.reset_peak_memory_stats()
    try:
        t.train_epoch()
        allocated = torch.cuda.max_memory_allocated() / 2**30
        reserved = torch.cuda.max_memory_reserved() / 2**30
    finally:
        stream.loader.shutdown_workers()

    runs = [calls[layer] for layer in layers]
    if (steps != total or t.train_step != total or len(blocks) != args.blocks
            or len(counts) != len(stream) or runs != [len(stream)] * 6):
        raise RuntimeError(f"Incomplete updates or temporal kernel coverage: {steps}, {runs}")
    if not all(map(math.isfinite, losses)) or not all(
            p.isfinite().all().item() for g in t.optimizer.param_groups for p in g["params"]):
        raise RuntimeError("Nonfinite loss or trained parameters")
    if not any(s.get("is_expandable") for s in torch.cuda.memory_snapshot()):
        raise RuntimeError("No expandable CUDA segments in use")

    timed = steps - args.warmup
    seconds = sum(blocks)
    pairs, units, matches = zip(*counts)
    return dict(warmup_updates=args.warmup, block_updates=args.block_updates, block_seconds=blocks,
                block_pairs_per_s=[84 * args.block_updates / v for v in blocks],
                timed_updates=timed, timed_seconds=seconds, seconds_per_update=seconds / timed,
                pairs_per_s=84 * timed / seconds, projected_50000_hours=50000 * seconds / timed / 3600,
                projected_55500_hours=55500 * seconds / timed / 3600,
                peak_allocated_gib=allocated, peak_reserved_gib=reserved, peaks_include_warmup=True,
                temporal_calls_per_layer=runs, sampled_pairs=84 * steps, usable_pairs=sum(pairs),
                retained_unit_views=sum(units), max_unit_views_per_microbatch=max(units),
                positive_matches=sum(matches), retained_counts_sha256=hashlib.sha256(
                    json.dumps(counts, separators=(",", ":")).encode()).hexdigest(),
                counts_per_microbatch=counts, final_microbatch_loss=losses[-1])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--warmup", type=int, default=6)
    p.add_argument("--block-updates", type=int, default=20)
    p.add_argument("--blocks", type=int, default=3)
    p.add_argument("--kernels", choices=("temporal", "temporal_ffn"), default="temporal")
    p.add_argument("--seed", type=int, choices=(42, 43, 44), default=42)
    p.add_argument("--micro-batch-size", type=int, choices=(14, 28), default=14)
    p.add_argument("--compile-kernels", action="store_true")
    p.add_argument("--ram-preload-workers", type=int, choices=range(1, 7))
    args = p.parse_args()
    if min(args.workers, args.warmup, args.block_updates, args.blocks) < 1:
        p.error("Workers, warmup, block size and block count must be positive")
    if args.warmup + args.blocks * args.block_updates >= 1110:
        p.error("Stay within the full optimizer updates of the first IBL epoch")
    report = device_info()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    preset, sessions = PRESETS["ibl"]
    with initialize_config_dir(config_dir=str(Path.cwd() / "configs"), version_base="1.2"):
        cfg = compose(config_name=preset)
    cfg.output_dir = str(args.output)
    cfg.num_workers = args.workers
    cfg.ckpt.enable = cfg.save_embs.enable = False
    cfg.wandb.mode = "disabled"
    OmegaConf.update(cfg, "disable_pbar", True, force_add=True)
    OmegaConf.update(cfg, "triton_kernels", args.kernels, force_add=True)
    if (cfg.compile_kernels or cfg.ckpt.resume or cfg.ckpt.load_from
            or (cfg.batch_size, cfg.micro_batch_size, cfg.num_epochs, cfg.seed) != (84, 14, 50, 42)):
        raise ValueError("Expected the fresh eager IBL-only 50-epoch preset")
    cfg.seed = args.seed
    cfg.micro_batch_size = args.micro_batch_size
    cfg.compile_kernels = args.compile_kernels
    for field in ("split_manifest", "registry"):
        cfg.dataset[field] = str(Path(cfg.dataset[field]).resolve(strict=True))
    if args.ram_preload_workers:
        OmegaConf.update(cfg, "ram_windows", True, force_add=True)
        OmegaConf.update(cfg, "ram_preload_workers", args.ram_preload_workers, force_add=True)
    t = instantiate(cfg.trainer, cfg=cfg)
    try:
        if (len(t.train_dataset.dataset.recording_ids) != sessions or t.accumulation_steps != 84 // args.micro_batch_size
                or t.optimizer_steps_per_epoch != 1110 or t.ssl_loss.weighting != "positive_matches"):
            raise RuntimeError("Unexpected IBL population, schedule or loss")
        if len(t.train_loader.sampler) != 93212 or len(t.train_loader) * args.micro_batch_size != 93212:
            raise ValueError("Unexpected number of IBL training pairs")
        if args.ram_preload_workers:
            report["ram_table"] = t.ram_table
            if t.ram_table["verified_windows"] != sessions:
                raise ValueError("IBL cache verification incomplete")
        OmegaConf.save(t.cfg, args.output / "resolved_config.yaml", resolve=True)
        report.update(preset=preset, sessions=sessions, workers=args.workers, kernels=args.kernels,
                      batch_size=84, micro_batch_size=args.micro_batch_size, steps_per_epoch=1110,
                      seed=args.seed, compile_kernels=args.compile_kernels)
        report.update(measure(t, args))
    finally:
        t.logger.finish()
    atomic_json(args.output / "results.json", report)
    print("COMPLETE", json.dumps({k: v for k, v in report.items() if k != "counts_per_microbatch"}), flush=True)


if __name__ == "__main__":
    main()
