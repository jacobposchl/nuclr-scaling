"""Compare VB-only micro-batches on one full B200, or validate CPU inputs."""

import argparse
import hashlib
from itertools import islice
import json
import logging
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import time

from src.nuclr_runtime import configure_nuclr_allocator

if __name__ == "__main__":
    configure_nuclr_allocator()
    os.environ["WANDB_MODE"] = "disabled"
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")

import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from scripts.benchmark_pretraining_batches import check_gradients, full_population_stress
from scripts.benchmark_workstation_microbatches import FirstUpdates
from src.artifacts.lifecycle import atomic_json
from src.trainers.nuclr_pretrainer import NuCLRPreTrainer
from src.utils import instantiate

PRESET = "train_nuclr_vb_pretrain_parcc_50k"
MICROS = (21, 28, 42)
BATCH = 84
WARMUP, BLOCKS, STEPS = 4, 3, 10
CHECK_UPDATES = 2


def plan(micro, windows=37598):
    if micro not in MICROS or windows != 37598:
        raise ValueError("Expected a VB-only candidate and 37,598 sampler windows")
    pairs = windows // micro * micro
    return dict(micro=micro, accumulation=BATCH // micro, pairs_per_epoch=pairs,
                final_update=pairs % BATCH or BATCH, steps_per_epoch=(pairs+BATCH-1)//BATCH,
                same_exposure_as_21=pairs == windows // 21 * 21)


def configuration(args):
    with initialize_config_dir(config_dir=str(Path.cwd() / "configs"), version_base="1.2"):
        cfg = compose(config_name=PRESET)
    if (cfg.batch_size, cfg.seed, cfg.num_epochs, cfg.views.duration, cfg.precision,
            cfg.compile_kernels, cfg.samples_per_recording) != (84, 42, 112, 20, "bf16", True, None):
        raise ValueError("Unexpected VB preset")
    if cfg.ckpt.load_from or cfg.ckpt.resume or cfg.dataset.split_manifest != "configs/splits/vb_pretrain_only.json":
        raise ValueError("Require the original VB split and fresh initialization")
    cfg.micro_batch_size = args.candidate
    cfg.num_workers = args.workers
    cfg.output_dir = str(args.output)
    cfg.wandb.mode = "disabled"
    cfg.ckpt.enable = cfg.save_embs.enable = False
    OmegaConf.update(cfg, "disable_pbar", True, force_add=True)
    if args.check_inputs:
        cfg.data_root = args.data_root
        cfg.dataset.registry = "configs/registries/allen_full_non_opto_ibl.json"
    return cfg


def cpu_loader(cfg):
    # Only instantiate the CPU tokenizer and production sampler, never a CUDA trainer.
    trainer = NuCLRPreTrainer.__new__(NuCLRPreTrainer)
    trainer.cfg, trainer.world_size = cfg, 1
    trainer.logger = logging.getLogger(__name__)
    trainer.model = instantiate(cfg.model)
    trainer.setup_train_loader()
    return trainer


def pair_digest(batch):
    """Hash each complete pair in view order. Ignore micro-batch permutations."""
    start = 0
    lengths = batch["unit_seqlen"].reshape(-1, 2)
    bins = batch["model_inputs"]["bins"].numpy()
    for a, b in lengths.tolist():
        end = start + a + b
        h = hashlib.sha256(f"{a},{b}|".encode())
        h.update(bins[start:end].tobytes())
        for key in ("unit_ids", "probe_ids"):
            h.update("\0".join(batch[key][start:end]).encode())
        yield h.hexdigest()
        start = end
    if start != len(bins):
        raise ValueError("Inconsistent pair boundaries")


def check_inputs(trainer):
    loader = trainer.train_loader
    loader.sampler.set_epoch(0)
    digests = []
    try:
        stream = iter(loader)
        for _ in range(CHECK_UPDATES):
            hashes = [h for batch in islice(stream, trainer.accumulation_steps)
                      for h in pair_digest(batch)]
            if len(hashes) != BATCH:
                raise ValueError("Incomplete CPU check update")
            digests.append(hashlib.sha256("".join(sorted(hashes)).encode()).hexdigest())
    finally:
        loader.shutdown_workers()
    return digests


def measure(trainer, row):
    """Use full production Adam and LR scheduling, truncating only iteration."""
    stream = FirstUpdates(trainer, WARMUP + BLOCKS * STEPS)
    trainer.train_loader = stream
    row.update(completed=0, blocks=[], retained_per_update=[])
    last = None
    units = pairs = 0

    def observe(module, positional, kwargs, output):
        nonlocal units, pairs
        units += len(kwargs["unit_ids"])
        pairs += len(kwargs["seqlen"]) // 2

    def step(*unused):
        nonlocal last, units, pairs
        if pairs != BATCH:
            raise ValueError(f"Expected 84 usable pairs, got {pairs}")
        row["retained_per_update"].append(units)
        units = pairs = 0
        row["completed"] += 1
        offset = row["completed"] - WARMUP
        if offset >= 0 and offset % STEPS == 0:
            torch.cuda.synchronize()
            now = time.monotonic()
            if last is not None:
                row["blocks"].append(STEPS * BATCH / (now - last))
            last = now

    hook = trainer.ssl_loss.register_forward_hook(observe, with_kwargs=True)
    timer = trainer.optimizer.register_step_post_hook(step)
    try:
        trainer.train_epoch()
        if trainer.train_step != WARMUP + BLOCKS * STEPS or len(row["blocks"]) != BLOCKS:
            raise RuntimeError("Incomplete benchmark")
        if not all(p.isfinite().all() for group in trainer.optimizer.param_groups for p in group["params"]):
            raise RuntimeError("Nonfinite model weights")
        row["pairs_per_second"] = median(row["blocks"])
    finally:
        hook.remove()
        timer.remove()
        stream.loader.shutdown_workers()


def profile(fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_stats()["num_alloc_retries"]
    status = "passed"
    try:
        fn()
        torch.cuda.synchronize()
    except torch.OutOfMemoryError:
        status = "oom"
    return dict(status=status, allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                retries=torch.cuda.memory_stats()["num_alloc_retries"] - before)


def candidate(args):
    torch.set_num_threads(1)
    if not args.check_inputs:
        if not os.environ.get("SLURM_JOB_ID") or torch.cuda.device_count() != 1:
            raise RuntimeError("Use a Slurm step with exactly one visible GPU")
        torch.cuda.set_device(0)
        gpu = torch.cuda.get_device_properties(0)
        if "B200" not in gpu.name or "MIG" in gpu.name or gpu.total_memory < 140 * 2**30:
            raise RuntimeError("This benchmark requires one full B200")
    cfg = configuration(args)
    trainer = cpu_loader(cfg) if args.check_inputs else instantiate(cfg.trainer, cfg=cfg)
    base = trainer.train_dataset.dataset
    row = plan(args.candidate, len(trainer.train_loader.sampler))
    if (len(base.recording_ids) != 88 or trainer.accumulation_steps != row["accumulation"]
            or len(trainer.train_loader) * args.candidate != row["pairs_per_epoch"]):
        raise ValueError("Production loader does not match the intended VB schedule")
    OmegaConf.save(trainer.cfg, args.output / f"micro-{args.candidate}.yaml", resolve=True)
    # Each worker receives whole updates. Reset worker and model RNGs identically
    # for each size, independently of how many forward passes an update takes.
    torch.manual_seed(cfg.seed)
    if args.check_inputs:
        row["update_digests"] = check_inputs(trainer)
        return row
    if trainer.optimizer_steps_per_epoch != 448:
        raise RuntimeError("Schedule changed")
    row.update(gpu=gpu.name, capacity_gib=gpu.total_memory / 2**30, torch=str(torch.__version__))
    trainer.optimizer.register_step_pre_hook(check_gradients)
    try:
        row["sampled"] = profile(lambda: measure(trainer, row))
        if row["sampled"]["status"] == "passed":
            if not any(s.get("is_expandable") for s in torch.cuda.memory_snapshot()):
                raise RuntimeError("No expandable CUDA segments in use")
            rid = max(base.recording_ids, key=lambda r: len(base._recordings[r][2]["rows"]))
            row["largest"] = dict(recording_id=rid, units=len(base._recordings[rid][2]["rows"]))
            torch.cuda.empty_cache()
            row["stress"] = profile(lambda: full_population_stress(trainer, row["largest"], args.candidate))
    finally:
        trainer.logger.finish()
    return row


def rank(rows):
    passed = [r for r in rows if r["sampled"]["status"] == "passed"]
    if passed and any(r["retained_per_update"] != passed[0]["retained_per_update"] for r in passed):
        raise ValueError("Retained neuron counts differ across candidates")
    def fastest(options):
        best = max(options, key=lambda r: r["pairs_per_second"], default=None)
        return best["micro"] if best else None
    safe = [r for r in passed if r["stress"]["status"] == "passed"]
    return dict(fastest_sampled=fastest(passed), fastest_stress_pass=fastest(safe),
                fastest_same_exposure_stress_pass=fastest(r for r in safe if r["same_exposure_as_21"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--check-inputs", action="store_true", help="CPU data validation only")
    parser.add_argument("--data-root", default="/home/jposchl/data/processed", help="Workstation CPU check only")
    parser.add_argument("--candidate", type=int, choices=MICROS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.workers is None:
        args.workers = 2 if args.check_inputs else min(28, int(os.getenv("SLURM_CPUS_PER_TASK", "28")))
    if not 1 <= args.workers <= 28:
        parser.error("Use 1–28 workers within the allocated CPU count")
    if args.candidate:
        row = candidate(args)
        atomic_json(args.output / f"micro-{args.candidate}.json", row)
        return
    if not args.check_inputs and not os.getenv("SLURM_JOB_ID"):
        parser.error("Run inside your existing B200 allocation, or use --check-inputs on the workstation")
    args.output.mkdir(exist_ok=False, parents=True)
    rows = []
    report = dict(preset=PRESET, seed=42, batch=BATCH, workers=args.workers,
                  slurm_job=os.getenv("SLURM_JOB_ID"), check_inputs=args.check_inputs,
                  warmup_updates=WARMUP, timed_blocks=BLOCKS, updates_per_block=STEPS, trials=rows)
    for micro in MICROS:
        print(f"VB micro {micro} x {BATCH//micro}", flush=True)
        # A fresh process per size prevents OOMs or allocator history carrying over.
        subprocess.run([sys.executable, "-u", "-m", "scripts.benchmark_vb_b200",
                        *sys.argv[1:], "--candidate", str(micro)], check=True)
        row = json.loads((args.output / f"micro-{micro}.json").read_text())
        rows.append(row)
        print(json.dumps(row), flush=True)
        atomic_json(args.output / "summary.json", report)
    if args.check_inputs:
        if len({tuple(r["update_digests"]) for r in rows}) != 1:
            raise RuntimeError("Augmented VB pairs changed between micro-batches")
        report["matched_updates"] = CHECK_UPDATES
    else:
        report.update(rank(rows))
    report["complete"] = True
    atomic_json(args.output / "summary.json", report)
    print("VB RESULT", json.dumps({k: v for k, v in report.items() if k != "trials"}), flush=True)


if __name__ == "__main__":
    main()
