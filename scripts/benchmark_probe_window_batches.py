"""Disposable production-loader benchmark for batch sizing and CPU utilization."""

import argparse
from collections import Counter
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import threading
import time


def main():
    from src.nuclr_runtime import configure_nuclr_allocator
    configure_nuclr_allocator()

    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--artifact-root", required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--micro-batch-size", type=int, required=True)
    parser.add_argument("--workers", type=int, default=28)
    parser.add_argument("--warmup-updates", type=int, default=20)
    parser.add_argument("--timed-updates", type=int, default=100)
    parser.add_argument("--stress", action="store_true")
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID") or not os.environ.get("SLURM_STEP_ID"):
        raise RuntimeError("Use a step in an existing authorized GPU allocation")
    if not 1 <= args.timed_updates <= 300 or not 1 <= args.warmup_updates <= 50:
        parser.error("Benchmark must be bounded: warmup 1–50, timed updates 1–300")

    import torch
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from torch_brain.datasets import DatasetIndex
    from src.trainers.gradient_accumulation import GradientAccumulator
    from src.utils import instantiate, move_to_device
    from src.utils.run_resources import require_idle_gpu
    from scripts.run_allen_pretraining import freeze_data_inputs

    require_idle_gpu(os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one GPU")
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    result = dict(state="running", purpose="batch_benchmark", training_started=False,
                  tracking_status="disabled", updates=[],
                  weights_discarded=True, job_id=os.environ["SLURM_JOB_ID"],
                  step_id=os.environ["SLURM_STEP_ID"], host=os.uname().nodename,
                  batch_size=args.batch_size, micro_batch_size=args.micro_batch_size,
                  workers=args.workers, cpus_per_task=os.environ.get("SLURM_CPUS_PER_TASK"),
                  allowed_cpu_ids=sorted(os.sched_getaffinity(0)),
                  torch_cpu_threads=torch.get_num_threads(),
                  thread_environment={k: os.environ.get(k) for k in
                                      ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")})
    def save():
        (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    save()
    try:
        with initialize_config_dir(config_dir=str(Path("configs").resolve()), version_base="1.2"):
            cfg = compose(config_name="train_nuclr_joint_inductive_probe_window_150k")
        cfg.batch_size, cfg.micro_batch_size, cfg.num_workers = args.batch_size, args.micro_batch_size, args.workers
        steps = math.ceil(sum(cfg.expected_probe_window_capacity.values()) / cfg.batch_size)
        cfg.num_epochs = round(150000 / steps)
        cfg.output_dir = str(output)
        cfg.artifact_root = str(Path(args.artifact_root).resolve())
        OmegaConf.update(cfg, "disable_pbar", True, force_add=True)
        cfg.ckpt.enable = False
        cfg.save_embs.enable = False
        cfg.wandb.mode = "disabled"
        cfg.wandb.job_type = "benchmark"
        for key in ("registry", "split_manifest"):
            cfg.dataset[key] = str(Path(cfg.dataset[key]).resolve())
        freeze_data_inputs(cfg, output, args.artifact_root)
        trainer = instantiate(cfg.trainer, cfg=cfg)
        assert trainer.optimizer_steps_per_epoch == steps
        OmegaConf.save(trainer.cfg, output / "resolved_config.yaml", resolve=True)
        result.update(steps_per_epoch=steps, epochs_near_150k=cfg.num_epochs,
                      steps_at_planned_epochs=steps * cfg.num_epochs,
                      accumulation_steps=trainer.accumulation_steps)
        accumulator = GradientAccumulator(trainer.optimizer, weighted=True)

        def backward(batch):
            if batch is None:
                raise RuntimeError("Unexpected discarded probe pair")
            batch = move_to_device(batch, "cuda")
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                z = trainer.model(**batch["model_inputs"])
                assert torch.isfinite(z).all()
                loss, logs = trainer.ssl_loss(x=z, seqlen=batch["unit_seqlen"],
                    unit_ids=batch["unit_ids"], probe_ids=batch["probe_ids"], prefix="train/")
            assert torch.isfinite(loss) and logs["train/loss_weight"] == len(batch["unit_seqlen"]) // 2
            accumulator.backward(loss, logs)

        def check_gradients():
            assert all(torch.isfinite(p.grad).all() for group in trainer.optimizer.param_groups
                       for p in group["params"] if p.grad is not None)

        parent_pid = os.getpid()
        def cpu_snapshot():
            snapshot = {}
            pending = [parent_pid]
            ticks = os.sysconf("SC_CLK_TCK")
            while pending:
                pid = pending.pop()
                try:
                    # Linux stat fields 14/15 are user/system CPU ticks. Split
                    # after the parenthesized command, which may contain spaces.
                    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
                    snapshot[pid] = (int(fields[11]) + int(fields[12])) / ticks
                    pending.extend(int(child) for child in
                                   Path(f"/proc/{pid}/task/{pid}/children").read_text().split())
                except (FileNotFoundError, ProcessLookupError):
                    continue
            return snapshot

        gpu_samples = []
        telemetry_errors = []
        gpu_uuid = str(torch.cuda.get_device_properties(0).uuid)
        if not gpu_uuid.startswith("GPU-"):
            gpu_uuid = "GPU-" + gpu_uuid
        @contextmanager
        def telemetry():
            stop = threading.Event()
            def monitor():
                while not stop.is_set():
                    try:
                        raw = subprocess.check_output([
                            "nvidia-smi", "--id=" + gpu_uuid,
                            "--query-gpu=utilization.gpu,utilization.memory,memory.used",
                            "--format=csv,noheader,nounits"], text=True, timeout=3,
                            stderr=subprocess.DEVNULL)
                        gpu_samples.append([float(v.strip()) for v in raw.strip().split(",")])
                    except Exception as error:
                        telemetry_errors.append(str(error))
                    stop.wait(1.)
            thread = threading.Thread(target=monitor, daemon=True)
            thread.start()
            try:
                yield
            finally:
                stop.set()
                thread.join(timeout=4)

        iterator_start = time.monotonic()
        iterator = iter(trainer.train_loader)
        result["iterator_startup_seconds"] = time.monotonic() - iterator_start
        loader_waits = []
        update_times = []
        actual_dataset_pairs = Counter()

        def update(timed=False):
            began = time.monotonic()
            for _ in range(trainer.accumulation_steps):
                waiting = time.monotonic()
                batch = next(iterator)
                if timed:
                    loader_waits.append(time.monotonic() - waiting)
                    # Pairs are interleaved views; identify each from its first unit.
                    offset = 0
                    lengths = batch["unit_seqlen"].tolist()
                    for i in range(0, len(lengths), 2):
                        actual_dataset_pairs[str(batch["unit_ids"][offset]).split("/")[0]] += 1
                        offset += lengths[i] + lengths[i + 1]
                backward(batch)
            assert accumulator.weight == cfg.batch_size
            logs = accumulator.step()
            trainer.lr_scheduler.step()
            trainer.train_step += 1
            # The bounded trace is written with result.json outside the timed region.
            result["updates"].append({**logs, "train/step": trainer.train_step,
                                      "phase": "timed" if timed else "warmup"})
            if timed:
                update_times.append(time.monotonic() - began)

        for i in range(args.warmup_updates):
            update()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start_cpu = cpu_snapshot()
        worker_pids = trainer.train_loader.worker_pids()
        result["loader_worker_processes"] = len(worker_pids)
        result["worker_cpu_affinity"] = sorted(os.sched_getaffinity(worker_pids[0])) if worker_pids else []
        print(f"TIMING_START batch={cfg.batch_size} micro={cfg.micro_batch_size} workers={len(worker_pids)}", flush=True)
        with telemetry():
            started = time.monotonic()
            for i in range(args.timed_updates):
                update(timed=True)
                if (i + 1) % 25 == 0:
                    print(f"TIMING_PROGRESS updates={i + 1}/{args.timed_updates}", flush=True)
            torch.cuda.synchronize()
            elapsed = time.monotonic() - started
            end_cpu = cpu_snapshot()
        main_cpu = end_cpu[parent_pid] - start_cpu[parent_pid]
        workers_cpu = sum(end_cpu.get(pid, 0.) - start_cpu.get(pid, 0.) for pid in worker_pids)
        timed_pairs = args.timed_updates * cfg.batch_size
        assert sum(actual_dataset_pairs.values()) == timed_pairs
        seconds_per_step = elapsed / args.timed_updates
        result.update(timed_updates=args.timed_updates, warmup_updates=args.warmup_updates,
            elapsed_seconds=elapsed, seconds_per_update=seconds_per_step,
            pairs_per_second=timed_pairs / elapsed,
            hours_for_150k_updates=seconds_per_step * 150000 / 3600,
            hours_for_27_epochs_sample_exposure=460829 * 27 / (timed_pairs / elapsed) / 3600,
            hours_for_nearest_epoch_budget=seconds_per_step * steps * cfg.num_epochs / 3600,
            median_update_seconds=statistics.median(update_times),
            loader_wait_seconds=sum(loader_waits), loader_wait_fraction=sum(loader_waits) / elapsed,
            main_cpu_core_equivalents=main_cpu / elapsed,
            loader_cpu_core_equivalents=workers_cpu / elapsed,
            total_cpu_core_equivalents=sum(max(0., total - start_cpu.get(pid, 0.))
                                          for pid, total in end_cpu.items()) / elapsed,
            workers_with_cpu_activity=sum(end_cpu.get(pid, 0.) > start_cpu.get(pid, 0.) for pid in worker_pids),
            mixed_peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            mixed_peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
            actual_dataset_pairs=dict(actual_dataset_pairs), gpu_telemetry_samples=len(gpu_samples),
            gpu_utilization_mean=statistics.mean(x[0] for x in gpu_samples) if gpu_samples else None,
            gpu_memory_utilization_mean=statistics.mean(x[1] for x in gpu_samples) if gpu_samples else None,
            gpu_telemetry_errors=telemetry_errors[:3],
            gpu=torch.cuda.get_device_name(0), gpu_total_memory_gib=torch.cuda.get_device_properties(0).total_memory / 2**30)
        save()
        # Test finite gradients on one further disposable update.
        for _ in range(trainer.accumulation_steps):
            backward(next(iterator))
        check_gradients()
        accumulator.step()
        if args.stress:
            base = trainer.train_dataset.dataset
            counts = Counter(row["probe_uid"] for _, _, desc in base._recordings.values()
                             for row in desc["rows"] if row["probe_uid"] in base.probe_sources)
            largest = max(counts, key=counts.get)
            sampler = trainer.train_loader.sampler.sampler
            lower, _ = sampler.domains[largest]
            index = DatasetIndex(largest, float(lower[0]), float(lower[0] + cfg.views.duration))
            base.transform = None
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            print(f"STRESS_START micro={cfg.micro_batch_size} neurons={counts[largest]}", flush=True)
            ds = trainer.train_dataset
            backward(ds.collate([ds[index] for _ in range(cfg.micro_batch_size)], two_view=True))
            check_gradients()
            trainer.optimizer.zero_grad()
            result.update(stress_peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                          stress_probe=largest, stress_neurons=counts[largest], stress_state="passed")
        result["state"] = "passed"
        save()
        print(json.dumps(result, indent=2), flush=True)
    except Exception as error:
        result.update(state="failed", error=f"{type(error).__name__}: {error}")
        save()
        raise


if __name__ == "__main__":
    main()
