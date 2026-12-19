"""Bounded seed-42 VB profile. No checkpoints, W&B runs or parameter reuse."""

import argparse
import json
import os
import time
from collections import Counter
from contextlib import ExitStack, contextmanager
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

# Sandwich two timed blocks between controls. Warm up both execution paths.
BLOCKS = (
    ("warmup", 4),
    ("warm_profile", 2),
    ("control", 8),
    ("profile", 8),
    ("profile", 8),
    ("control", 8),
    ("trace", 1),
)
MICRO, ACCUM = 21, 4
PAIRS = MICRO * ACCUM
LAYERS = {"temporal": 6, "spatial": 4, "ffn": 10}


def reduce_marks(marks, updates, wall_ms):
    """Intervals are disjoint on one CUDA stream, including exposed host gaps."""
    totals, counts = Counter(), Counter()
    rows = []
    for (name, start), (_, stop) in pairwise(marks):
        if name == "loader" and counts[name] % ACCUM == 0:
            rows.append(Counter())
        duration = start.elapsed_time(stop)
        rows[-1][name] += duration
        totals[name] += duration
        counts[name] += 1
    expected = {"optimizer": updates}
    for name in ("loader", "transfer", "loss_fwd", "loss_bwd"):
        expected[name] = updates * ACCUM
    for name, depth in LAYERS.items():
        for direction in ("fwd", "bwd"):
            expected[f"{name}_{direction}"] = depth * updates * ACCUM
    if len(rows) != updates or any(counts[k] != v for k, v in expected.items()):
        raise RuntimeError(f"Incomplete timing coverage: {counts}")
    times = {name: total / updates for name, total in totals.items()}
    return {
        "ms_per_update": times,
        "updates_ms": rows,
        "counts": counts,
        "stream_to_wall": sum(totals.values()) / wall_ms,
    }


def summary(blocks):
    result = {}
    for kind in ("control", "profile"):
        group = [b for b in blocks if b["kind"] == kind]
        count = sum(b["updates"] for b in group)
        ms = sum(b["wall_ms"] for b in group) / count
        result[kind] = {
            "updates": count,
            "ms": ms,
            "pairs_s": PAIRS * 1000 / ms,
            "units_per_update": sum(b["units"] for b in group) / count,
            "host_next_ms": sum(b["host_next_ms"] for b in group) / count,
            "allocated_gib": max(b["allocated_gib"] for b in group),
            "reserved_gib": max(b["reserved_gib"] for b in group),
        }
    totals = Counter()
    for block in group:
        for row in block["updates_ms"]:
            totals.update(row)
    times = {name: ms / count for name, ms in totals.items()}
    result["ms_per_update"] = times
    result["wall_change_pct"] = 100 * (
        result["profile"]["ms"] / result["control"]["ms"] - 1
    )
    result["coverage"] = sum(times.values()) / result["profile"]["ms"]
    return result


@contextmanager
def instrument(trainer, mark):
    """Instrument the live training loop, leaving the compiler and gradient math alone."""
    from src.trainers import nuclr_pretrainer as loop

    def wrap(original, name, after="other"):
        def timed(*args, **kwargs):
            mark(name)
            value = original(*args, **kwargs)
            mark(after)
            return value

        return timed

    with ExitStack() as stack:

        def hooks(module, name):
            def enter(mod, args):
                mark(name + "_fwd")

            def leave(mod, args, out):
                mark("encoder_other_fwd")
                # Each residual branch is a single-input sublayer. The output
                # gradient arrives first, then the input gradient including skip.
                out.register_hook(lambda grad: mark(name + "_bwd"))
                args[0].register_hook(lambda grad: mark("encoder_other_bwd"))

            stack.callback(module.register_forward_pre_hook(enter).remove)
            stack.callback(module.register_forward_hook(leave).remove)

        def model_out(mod, args, out):
            mark("other")
            out.register_hook(lambda grad: mark("encoder_other_bwd"))

        model = trainer.model
        stack.callback(
            model.register_forward_pre_hook(lambda *_: mark("encoder_other_fwd")).remove
        )
        stack.callback(model.register_forward_hook(model_out).remove)
        for t, ff in model.t_blocks:
            hooks(t, "temporal")
            hooks(ff, "ffn")
        for s, sf, t, tf in model.st_blocks:
            hooks(s, "spatial")
            hooks(sf, "ffn")
            hooks(t, "temporal")
            hooks(tf, "ffn")
        loss = trainer.ssl_loss
        stack.callback(
            loss.register_forward_pre_hook(lambda *_: mark("loss_fwd")).remove
        )
        stack.callback(loss.register_forward_hook(lambda *_: mark("other")).remove)
        for obj, method, name in (
            (loop, "move_to_device", "transfer"),
            (loop.GradientAccumulator, "backward", "loss_bwd"),
            (loop.GradientAccumulator, "step", "optimizer"),
        ):
            stack.enter_context(
                patch.object(obj, method, wrap(getattr(obj, method), name))
            )
        yield


def trace_summary(prof):
    """Separate diagnostic only. Do not add overlapping kernel/host times to the event budget."""
    devices, waits = Counter(), Counter()
    for event in prof.events():
        if event.device_type.name == "CUDA":
            devices[event.name] += event.time_range.elapsed_us() / 1000
        elif event.name in {
            "cudaStreamSynchronize",
            "cudaDeviceSynchronize",
            "cudaEventSynchronize",
        }:
            waits[event.name] += 1
    return {
        "cuda_sum_ms": sum(devices.values()),
        "cpu_sync_calls": waits,
        "top_kernels_ms": [(name[:240], ms) for name, ms in devices.most_common(15)],
    }


class ProfileStream:
    """Truncate iteration only, after the trainer constructs its full LR schedule."""

    def __init__(self, trainer, output, report):
        self.trainer = trainer
        self.loader = trainer.train_loader
        self.sampler = self.loader.sampler
        self.output = output
        self.report = report

    def __len__(self):
        return ACCUM * sum(n for _, n in BLOCKS)

    def __iter__(self):
        import torch

        from src.artifacts.lifecycle import atomic_json

        source = iter(self.loader)
        for kind, updates in BLOCKS:
            measured = kind in {"profile", "warm_profile"}
            marks = []
            wait_ms = units = 0
            before = self.trainer.train_step
            trace = None
            print(f"VB profile: {kind} {updates} updates", flush=True)

            def mark(label, marks=marks):
                event = torch.cuda.Event(enable_timing=True)
                event.record()
                marks.append((label, event))

            with ExitStack() as stack:
                if measured:
                    stack.enter_context(instrument(self.trainer, mark))
                if kind == "trace":
                    # Use only the final update for operator diagnostics, after
                    # both controls and both timed blocks have been saved.
                    try:
                        trace = stack.enter_context(
                            torch.profiler.profile(
                                activities=[
                                    torch.profiler.ProfilerActivity.CPU,
                                    torch.profiler.ProfilerActivity.CUDA,
                                ]
                            )
                        )
                    except RuntimeError as error:
                        self.report["trace_warning"] = str(error)[:300]
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                for _ in range(updates * ACCUM):
                    if measured:
                        mark("loader")
                    ready = time.perf_counter()
                    batch = next(source)
                    wait_ms += (time.perf_counter() - ready) * 1000
                    if measured:
                        mark("other")
                    if batch is None or len(batch["unit_seqlen"]) != 2 * MICRO:
                        raise RuntimeError("Expected 21 intact VB pairs")
                    units += len(batch["unit_ids"])
                    yield batch
                if measured:
                    mark("end")
                torch.cuda.synchronize()
                wall = (time.perf_counter() - start) * 1000
            if self.trainer.train_step != before + updates:
                raise RuntimeError("Skipped optimizer update")
            block = {
                "kind": kind,
                "updates": updates,
                "wall_ms": wall,
                "host_next_ms": wait_ms,
                "units": units,
                "allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                "reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            }
            if measured:
                block.update(reduce_marks(marks, updates, wall))
            if trace is not None:
                try:
                    self.report["trace"] = trace_summary(trace)
                except (AttributeError, RuntimeError, ValueError) as error:
                    self.report["trace_warning"] = str(error)[:300]
            self.report["blocks"].append(block)
            if len(self.report["blocks"]) >= len(BLOCKS) - 1:
                self.report["summary"] = summary(self.report["blocks"])
            atomic_json(self.output / "profile.json", self.report)
            print(
                f"VB {kind} {wall / updates:.1f} ms/update, {units / updates:.0f} units",
                flush=True,
            )


def main():
    from src.nuclr_runtime import configure_nuclr_allocator

    configure_nuclr_allocator()
    os.environ["WANDB_MODE"] = "disabled"
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
    import torch
    from omegaconf import OmegaConf

    from scripts.benchmark_vb_b200 import configuration
    from src.artifacts.lifecycle import atomic_json
    from src.utils import instantiate

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    torch.set_num_threads(1)
    if not os.getenv("SLURM_JOB_ID") or torch.cuda.device_count() != 1:
        raise RuntimeError("A single GPU in an existing allocation is required")
    torch.cuda.set_device(0)
    gpu = torch.cuda.get_device_properties(0)
    if "B200" not in gpu.name or "MIG" in gpu.name or gpu.total_memory < 140 * 2**30:
        raise RuntimeError("Expected one full B200")
    output.mkdir(exist_ok=False, parents=True)
    cfg = configuration(
        SimpleNamespace(candidate=MICRO, workers=28, output=output, check_inputs=False)
    )
    trainer = instantiate(cfg.trainer, cfg=cfg)
    if (
        trainer.accumulation_steps != ACCUM
        or trainer.optimizer_steps_per_epoch != 448
        or len(trainer.train_dataset.recording_ids) != 88
        or len(trainer.train_loader) != 1790
    ):
        raise RuntimeError("Unexpected VB setup")
    OmegaConf.save(trainer.cfg, output / "resolved.yaml", resolve=True)
    report = {
        "complete": False,
        "slurm_job": os.environ["SLURM_JOB_ID"],
        "gpu": gpu.name,
        "torch": str(torch.__version__),
        "batch": PAIRS,
        "micro": MICRO,
        "accumulation": ACCUM,
        "workers": cfg.num_workers,
        "seed": cfg.seed,
        "blocks": [],
    }
    stream = ProfileStream(trainer, output, report)
    trainer.train_loader = stream
    torch.manual_seed(cfg.seed)
    try:
        trainer.train_epoch()
        if trainer.train_step != len(stream) // ACCUM or len(report["blocks"]) != len(
            BLOCKS
        ):
            raise RuntimeError("Incomplete profile")
        if not all(
            p.isfinite().all()
            for group in trainer.optimizer.param_groups
            for p in group["params"]
        ):
            raise RuntimeError("Nonfinite weights")
        report.update(complete=True, updates=trainer.train_step)
        atomic_json(output / "profile.json", report)
        print("VB RESULT", json.dumps(report["summary"]), flush=True)
    finally:
        stream.loader.shutdown_workers()
        trainer.logger.finish()


if __name__ == "__main__":
    main()
