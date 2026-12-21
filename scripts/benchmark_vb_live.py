"""Live VB benchmark. Fixed 84 draws per full update, disposable weights only."""

import argparse
from functools import partial
import gc
from itertools import islice
import json
import math
import os
from pathlib import Path
import time

from src.nuclr_runtime import configure_nuclr_allocator

if __name__ == "__main__":
    configure_nuclr_allocator()
    os.environ["WANDB_MODE"] = "disabled"
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")

import torch
import triton

from scripts.benchmark_pretraining_batches import full_population_stress
from scripts.benchmark_vb_5090 import compiler_headers, trainer_for, implementation
from scripts.vb_fast import prepare_update
from src.artifacts.lifecycle import atomic_json
from src.utils.run_resources import check_free_storage, require_idle_gpu


class EpochBatches:
    """Truncate before balancing so both runs draw the B200 tail's exact 42 pairs."""

    def __init__(self, original, micro):
        self.original = original
        self.count = 37590 // micro

    def __len__(self):
        return self.count

    def __iter__(self):
        return islice(self.original, self.count)


class Stream:
    """Time contiguous production updates. Only the final partial update is truncated."""

    def __init__(self, t, row, args, *, trace_tail=None):
        self.loader = t.train_loader
        self.sampler = self.loader.sampler
        self.acc = t.accumulation_steps
        self.t = t
        self.row = row
        self.warm = args.warm
        self.steps = args.steps
        self.micro = row["micro"]
        self.epoch = args.epoch
        self.trace_tail = trace_tail
        self.trace_updates = getattr(args, "trace_updates", 2) if trace_tail else 0
        if self.epoch and trace_tail is not None:
            raise ValueError("Additional trace updates require a short benchmark")
        self.losses = []
        if self.epoch and 37590 % self.micro:
            raise ValueError("Require exact 37,590-pair epoch")
        if self.epoch:
            updates = self.loader._loader.batch_sampler
            updates.sampler = EpochBatches(self.loader.batch_sampler, self.micro)
        self.passes = 37590 // self.micro if self.epoch else self.acc * (self.warm + self.steps)

    def __len__(self):
        return self.passes + self.trace_updates * self.acc

    def __iter__(self):
        torch.cuda.synchronize()
        start = time.perf_counter()
        source = iter(self.loader)
        last = start
        units = pairs = peak = wait = 0
        block = self.row["blocks"] = []
        self.row["unit_counts"] = []
        count = 0
        for i in range(self.passes):
            now = time.perf_counter()
            batch = next(source)
            wait += time.perf_counter() - now
            if batch is None or len(batch["unit_seqlen"]) != self.micro * 2:
                raise RuntimeError("Unexpected discarded pair")
            pairs += self.micro
            units += len(batch["unit_ids"])
            count += len(batch["unit_ids"])
            peak = max(peak, len(batch["unit_ids"]))
            yield batch
            step = self.t.train_step
            if (i + 1) % self.acc and i + 1 < self.passes:
                continue
            if step != math.ceil((i + 1) / self.acc):
                raise RuntimeError("Skipped optimizer step")
            self.row["unit_counts"].append(count)
            count = 0
            if step != self.warm and (step - self.warm) % self.steps and i + 1 < self.passes:
                continue
            torch.cuda.synchronize()
            now = time.perf_counter()
            duration = now - last
            block.append(dict(end=step, pairs=pairs, units=units, seconds=duration,
                              pairs_s=pairs/duration, loader_s=wait, max_units=peak,
                              allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                              reserved_gib=torch.cuda.max_memory_reserved()/2**30))
            print("LIVE", self.row["mode"], self.micro, json.dumps(block[-1]), flush=True)
            units = pairs = wait = peak = 0
            torch.cuda.reset_peak_memory_stats()
            last = now
        self.row["elapsed"] = last - start
        self.row["pairs"] = sum(b["pairs"] for b in block)
        self.row["rate"] = sum(b["pairs"] for b in block[1:]) / sum(b["seconds"] for b in block[1:])
        self.row["peak"] = max(b["allocated_gib"] for b in block)
        self.row["reserved"] = max(b["reserved_gib"] for b in block)
        if self.trace_tail:
            # Continue the same loader, keeping tracing outside the measured rate.
            trace_wait = 0.0
            with self.trace_tail(self.row, self.trace_updates):
                for index in range(self.trace_updates * self.acc):
                    started = time.perf_counter()
                    batch = next(source)
                    trace_wait += time.perf_counter() - started
                    if batch is None or len(batch["unit_seqlen"]) != self.micro * 2:
                        raise RuntimeError("Missing pairs in traced updates")
                    count += len(batch["unit_ids"])
                    if (index + 1) % self.acc == 0:
                        self.row["unit_counts"].append(count)
                        count = 0
                    yield batch
            self.row["trace_loader_s"] = trace_wait


def trial(args, mode, micro, row, save, *, trainer_factory=trainer_for, trace_tail=None):
    args.output = args.base / f"{mode}-{micro}"
    args.output.mkdir()
    t = trainer_factory(args, micro)
    stream = Stream(t, row, args, trace_tail=trace_tail)
    if mode not in ("stock", "recompute", "save_p", "save_both", "norm"):
        loader = t.train_loader._loader
        loader.collate_fn = partial(prepare_update, original=loader.collate_fn)
    t.train_loader = stream
    torch.manual_seed(42)
    original = t.logger.log_dict

    def capture(logs):
        stream.losses.append((float(logs["train/loss"]), int(logs["train/loss_weight"])))
        original(logs)

    t.logger.log_dict = capture
    torch.cuda.reset_peak_memory_stats()
    try:
        with implementation(t, mode):
            try:
                t.train_epoch()
            finally:
                stream.loader.shutdown_workers()
            if t.train_step != len(stream.losses) or len(stream.losses) != math.ceil(len(stream) / stream.acc):
                raise RuntimeError("Incomplete trial")
            if not all(math.isfinite(v) and w > 0 for v, w in stream.losses):
                raise RuntimeError("Invalid loss or weight")
            if not all(p.isfinite().all() for g in t.optimizer.param_groups for p in g["params"]):
                raise RuntimeError("Nonfinite parameters")
            row.update(losses=stream.losses, updates=t.train_step)
            save()
            if args.stress:
                base = t.train_dataset.dataset
                rid = max(base.recording_ids, key=lambda r: len(base._recordings[r][2]["rows"]))
                largest = dict(recording_id=rid, units=len(base._recordings[rid][2]["rows"]))
                if largest["units"] != 1088:
                    raise RuntimeError("Unexpected maximum population")
                try:
                    full_population_stress(t, largest, micro)
                    row["stress"] = dict(status="passed", **largest,
                                         allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                                         reserved_gib=torch.cuda.max_memory_reserved()/2**30)
                except torch.OutOfMemoryError:
                    row["stress"] = dict(status="oom", **largest)
                print("STRESS", mode, micro, row["stress"], flush=True)
    finally:
        t.logger.finish()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--data-root", default="/home/jposchl/data/processed")
    p.add_argument("--python-include", type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    p.add_argument("--trial", nargs=2, action="append", required=True, metavar=("MODE", "MICRO"))
    p.add_argument("--steps", type=int, default=12, choices=range(2, 65))
    p.add_argument("--warm", type=int, default=3, choices=range(1, 7))
    p.add_argument("--epoch", action="store_true")
    p.add_argument("--stress", action="store_true")
    args = p.parse_args()
    compiler_headers(args.python_include)
    args.base = args.output
    free = check_free_storage(args.base, 2)
    idle = require_idle_gpu(os.getenv("CUDA_VISIBLE_DEVICES", "0"))
    torch.set_num_threads(1)
    if torch.cuda.device_count() != 1 or "5090" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Expected one 5090")
    torch.cuda.set_device(0)
    args.base.mkdir(parents=True, exist_ok=False)
    report = dict(complete=False, gpu=torch.cuda.get_device_name(), idle=idle, free_disk_gib=free,
                  torch=str(torch.__version__), triton=triton.__version__, seed=42, batch=84,
                  trials=[], epoch=args.epoch, warm=args.warm, steps=args.steps, workers=args.workers)

    def save():
        atomic_json(args.base / "results.json", report)

    save()
    for mode, size in args.trial:
        micro = int(size)
        if not mode.isidentifier() or micro not in (2, 3, 4, 6, 7):
            raise ValueError("Unexpected trial")
        row = dict(mode=mode, micro=micro)
        report["trials"].append(row)
        gc.collect()
        torch.cuda.empty_cache()
        trial(args, mode, micro, row, save)
        save()
    report["complete"] = True
    save()


if __name__ == "__main__":
    main()
