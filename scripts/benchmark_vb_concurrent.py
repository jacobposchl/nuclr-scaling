"""Bounded live VB runs on one full B200. No seed training or saved weights."""

import argparse
import json
import multiprocessing as mp
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

BATCH = 84
WARM = 6
BLOCK = 8
N = 4 * BLOCK
GIB = 2**30
PLAN = (
    ("solo14", 14, (42,)),
    ("solo12", 12, (42,)),
    ("solo21", 21, (42,)),
    ("dual14", 14, (42, 142)),
)


def cpu_split(cpus, peers):
    slots = sorted(cpus)[:28]
    if len(slots) != 28 or peers not in (1, 2):
        raise ValueError("This trial requires 28 CPU slots and at most two processes")
    return [slots[i::peers] for i in range(peers)]


def combined(rows):
    """Divide total work by elapsed time to finish BOTH runs, including skew."""
    if not rows or any(len(r["times"]) != N + 1 for r in rows):
        raise ValueError("Incomplete timing")
    if len({r["gpu_uuid"] for r in rows}) != 1 or len({r["seed"] for r in rows}) != len(
        rows
    ):
        raise ValueError("Expected independent seeds on the same GPU")
    start = min(r["times"][0] for r in rows)
    end = max(r["times"][-1] for r in rows)
    overlap = min(r["times"][-1] for r in rows) - max(r["times"][0] for r in rows)
    if overlap <= 0:
        raise ValueError("No overlap")
    elapsed = end - start
    per_process = [BATCH * N / (r["times"][-1] - r["times"][0]) for r in rows]
    by_block = []
    for i in range(0, N, BLOCK):
        # Common elapsed time between milestones reached by all participants.
        lo = max(r["times"][i] for r in rows) if i else start
        hi = max(r["times"][i + BLOCK] for r in rows)
        by_block.append(BATCH * len(rows) * BLOCK / (hi - lo))
    return {
        "pairs_s": BATCH * N * len(rows) / elapsed,
        "individual_pairs_s": per_process,
        "elapsed_s": elapsed,
        "overlap_s": overlap,
        "block_pairs_s": by_block,
        "hours_for_two": elapsed / N * 50176 * (2 / len(rows)) / 3600,
        "train_used_gib": max(r["device_train_gib"] for r in rows),
        "stress_used_gib": max(r["device_stress_gib"] for r in rows),
        "stress_free_gib": min(r["capacity_gib"] for r in rows)
        - max(r["device_stress_gib"] for r in rows),
    }


class Meter:
    """Device-wide usage includes all contexts, allocator pools and other overhead."""

    def __init__(self, torch):
        self.torch = torch
        self.peak = 0
        self.samples = 0
        self.stop = threading.Event()

    def sample(self):
        free, total = self.torch.cuda.mem_get_info(0)
        used = (total - free) / GIB
        self.peak = max(self.peak, used)
        self.samples += 1
        return used

    def poll(self):
        while not self.stop.wait(0.025):
            self.sample()

    def __enter__(self):
        self.sample()
        self.thread = threading.Thread(target=self.poll, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join()
        self.sample()


class Live:
    """Keep production loader workers alive. Sync processes only at trial boundaries."""

    def __init__(self, trainer, barrier, row, publish):
        self.trainer = trainer
        self.loader = trainer.train_loader
        self.sampler = self.loader.sampler
        self.accum = trainer.accumulation_steps
        self.barrier = barrier
        self.row = row
        self.publish = publish

    def __len__(self):
        return (WARM + N) * self.accum

    def __iter__(self):
        import torch

        source = iter(self.loader)
        for _ in range(WARM * self.accum):
            yield next(source)
        torch.cuda.synchronize()
        if self.trainer.train_step != WARM:
            raise RuntimeError("Incomplete warmup")
        self.publish("ready")
        torch.cuda.reset_peak_memory_stats()
        with Meter(torch) as meter:
            self.barrier.wait()
            times = [time.monotonic()]
            units, wait = [], 0.0
            for step in range(N):
                retained = 0
                for _ in range(self.accum):
                    tick = time.monotonic()
                    batch = next(source)
                    wait += time.monotonic() - tick
                    if (
                        batch is None
                        or len(batch["unit_seqlen"]) * self.accum != 2 * BATCH
                    ):
                        raise RuntimeError("Expected 84 intact VB pairs")
                    retained += len(batch["unit_ids"])
                    yield batch
                torch.cuda.synchronize()
                times.append(time.monotonic())
                units.append(retained)
                if (step + 1) % BLOCK == 0:
                    print(
                        "TIMING",
                        self.row["name"],
                        self.row["seed"],
                        step + 1,
                        round(BATCH * BLOCK / (times[-1] - times[-1 - BLOCK]), 2),
                        flush=True,
                    )
            self.barrier.wait()
        if self.trainer.train_step != WARM + N:
            raise RuntimeError("Missing optimizer updates")
        self.row.update(
            times=times,
            units=units,
            loader_ms_per_update=wait * 1000 / N,
            device_train_gib=meter.peak,
            train_samples=meter.samples,
            allocated_gib=torch.cuda.max_memory_allocated() / GIB,
            reserved_gib=torch.cuda.max_memory_reserved() / GIB,
        )
        self.publish("timed")


def stress(trainer, barrier, row):
    """Hold both forward graphs resident together before each backward."""
    import torch

    from scripts.benchmark_pretraining_batches import full_population_stress

    base = trainer.train_dataset.dataset
    rid = max(base.recording_ids, key=lambda r: len(base._recordings[r][2]["rows"]))
    largest = {"recording_id": rid, "units": len(base._recordings[rid][2]["rows"])}
    if largest["units"] != 1088 or len(base.recording_ids) != 88:
        raise RuntimeError("Wrong VB cohort")
    samples = []

    def hold(*unused):
        torch.cuda.synchronize()
        barrier.wait()
        samples.append(
            {
                "used_gib": meter.sample(),
                "live_gib": torch.cuda.memory_allocated() / GIB,
                "reserved_gib": torch.cuda.memory_reserved() / GIB,
            }
        )
        barrier.wait()

    barrier.wait()
    with Meter(torch) as meter:
        hook = trainer.ssl_loss.register_forward_hook(hold)
        try:
            full_population_stress(trainer, largest, row["micro"])
            barrier.wait()
        finally:
            hook.remove()
    if len(samples) != 3:
        raise RuntimeError("Incomplete stress")
    row.update(
        largest=largest,
        held=samples,
        device_stress_gib=meter.peak,
        stress_samples=meter.samples,
        stress_allocated_gib=torch.cuda.max_memory_allocated() / GIB,
        stress_reserved_gib=torch.cuda.max_memory_reserved() / GIB,
    )


def worker(path, name, micro, seed, cpus, barrier):
    from src.nuclr_runtime import configure_nuclr_allocator

    os.sched_setaffinity(0, cpus)
    configure_nuclr_allocator()
    import torch
    from omegaconf import OmegaConf

    from scripts.benchmark_vb_b200 import configuration
    from scripts.benchmark_vb_temporal import variant
    from src.artifacts.lifecycle import atomic_json
    from src.utils import instantiate

    row = {
        "pid": os.getpid(),
        "seed": seed,
        "micro": micro,
        "accum": BATCH // micro,
        "name": name,
        "cpus": sorted(os.sched_getaffinity(0)),
        "workers": len(cpus),
    }

    def publish(state):
        row["state"] = state
        atomic_json(path / "result.json", row)
        print("VB", name, seed, state, flush=True)

    trainer = None
    try:
        publish("setup")
        torch.set_num_threads(1)
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Require one visible GPU")
        torch.cuda.set_device(0)
        gpu = torch.cuda.get_device_properties(0)
        if "B200" not in gpu.name or "MIG" in gpu.name or gpu.total_memory < 140 * GIB:
            raise RuntimeError("Require one full B200")
        row.update(
            gpu=gpu.name,
            gpu_uuid=str(gpu.uuid),
            capacity_gib=gpu.total_memory / GIB,
            torch=str(torch.__version__),
        )
        cfg = configuration(
            SimpleNamespace(
                candidate=micro, workers=len(cpus), output=path, check_inputs=False
            )
        )
        cfg.seed = seed
        trainer = instantiate(cfg.trainer, cfg=cfg)
        if (
            trainer.accumulation_steps * micro != BATCH
            or trainer.optimizer_steps_per_epoch != 448
            or len(trainer.train_dataset.recording_ids) != 88
            or len(trainer.train_loader.sampler) != 37598
        ):
            raise RuntimeError("Unexpected VB schedule")
        row["epoch_pairs"] = len(trainer.train_loader) * micro
        OmegaConf.save(trainer.cfg, path / "resolved.yaml", resolve=True)
        source = Live(trainer, barrier, row, publish)
        trainer.train_loader = source
        torch.manual_seed(seed)
        with variant(trainer.model, "recompute"):
            publish("warmup")
            try:
                trainer.train_epoch()
            finally:
                source.loader.shutdown_workers()
            if not all(
                p.isfinite().all()
                for g in trainer.optimizer.param_groups
                for p in g["params"]
            ):
                raise RuntimeError("Nonfinite model")
            publish("stress")
            stress(trainer, barrier, row)
            publish("passed")
    except BaseException as exc:
        barrier.abort()
        row["error"] = f"{type(exc).__name__}: {exc}"[:1100]
        publish("oom" if isinstance(exc, torch.OutOfMemoryError) else "failed")
        raise
    finally:
        if trainer is not None:
            trainer.logger.finish()


def main():
    from src.artifacts.lifecycle import atomic_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    if (
        not os.getenv("SLURM_JOB_ID")
        or int(os.getenv("SLURM_CPUS_PER_TASK", "28")) < 28
    ):
        raise RuntimeError("Requires an existing 28-CPU B200 step")
    os.environ.update(
        WANDB_MODE="disabled",
        TORCHINDUCTOR_COMPILE_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "complete": False,
        "allocation": os.environ["SLURM_JOB_ID"],
        "warmup": WARM,
        "updates": N,
        "trials": {},
    }
    ctx = mp.get_context("spawn")
    for name, micro, seeds in PLAN:
        print("START", name, flush=True)
        cpus = cpu_split(os.sched_getaffinity(0), len(seeds))
        barrier = ctx.Barrier(len(seeds), timeout=480)
        paths = [output / f"{name}-{seed}" for seed in seeds]
        processes = []
        for path, seed, slots in zip(paths, seeds, cpus, strict=True):
            path.mkdir()
            process = ctx.Process(
                target=worker, args=(path, name, micro, seed, slots, barrier)
            )
            process.start()
            processes.append(process)
        while any(p.is_alive() for p in processes):
            for p in processes:
                p.join(timeout=0.5)
                if p.exitcode not in (None, 0):
                    barrier.abort()
        rows = [json.loads((path / "result.json").read_text()) for path in paths]
        trial = {"workers": rows, "exits": [p.exitcode for p in processes]}
        report["trials"][name] = trial
        if any(trial["exits"]) or any(r["state"] != "passed" for r in rows):
            atomic_json(output / "summary.json", report)
            raise RuntimeError(f"{name} failed. See worker receipts")
        trial["summary"] = combined(rows)
        print("RESULT", name, json.dumps(trial["summary"]), flush=True)
        atomic_json(output / "summary.json", report)
    report["complete"] = True
    atomic_json(output / "summary.json", report)


if __name__ == "__main__":
    main()
