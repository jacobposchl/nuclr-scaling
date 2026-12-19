"""Bounded batch calibration on an existing single-GPU allocation.

Uses the production training loop and accumulation, fixed sampled windows and
augmentations, isolated candidate processes, and separate full-population stress
tests. No checkpoint is saved. Timing does not determine convergence quality.
"""

import argparse
from collections import Counter
import itertools
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

from src.nuclr_runtime import configure_nuclr_allocator

if __name__ == "__main__":
    configure_nuclr_allocator()

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from torch_brain.datasets import DatasetIndex

from src.artifacts.store import implementation_stamp, write_json
from src.datasets.constrastive_wrapper import ContrastiveDatasetWrapper
from src.trainers.nuclr_batching import NuCLRTrainLoader
from src.utils import instantiate, move_to_device


def check_gradients(optimizer, *unused):
    gradients = [p.grad for group in optimizer.param_groups for p in group["params"] if p.grad is not None]
    if not gradients or not torch.stack([torch.isfinite(g).all() for g in gradients]).all().item():
        raise RuntimeError("Missing or nonfinite gradients")


class FixedSampler(torch.utils.data.Sampler):
    def __init__(self, size):
        self.size = size

    def __iter__(self):
        return iter(range(self.size))

    def __len__(self):
        return self.size

    def set_epoch(self, epoch):
        pass


class FixedPairs(torch.utils.data.Dataset):
    collate = staticmethod(ContrastiveDatasetWrapper.collate)

    def __init__(self, dataset, indices, seed):
        self.dataset, self.indices, self.seed = dataset, indices, seed

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        # Runs in CPU data-loader workers. Keep views and dropout identical
        # across candidates regardless of batching or worker scheduling.
        seed = self.seed + index
        random.seed(seed)
        np.random.seed(seed)
        torch.random.default_generator.manual_seed(seed)
        self.dataset._rng = np.random.default_rng(seed)
        if hasattr(self.dataset, "_worker_seed"):
            worker = torch.utils.data.get_worker_info()
            self.dataset._worker_seed = worker.seed if worker is not None else None
        return self.dataset[DatasetIndex(**self.indices[index])]


def configuration(args, output):
    with initialize_config_dir(config_dir=str(Path.cwd() / "configs"), version_base="1.2"):
        cfg = compose(config_name=args.config, overrides=args.override)
    cfg.batch_size, cfg.micro_batch_size = args.batch, args.micro or 3
    cfg.ckpt.enable = False
    cfg.save_embs.enable = False
    cfg.wandb.mode = "disabled"
    cfg.wandb.dir = str(output / "wandb")
    OmegaConf.update(cfg, "disable_pbar", True, force_add=True)
    if cfg.num_workers < 1:
        raise ValueError("Calibration needs workers to isolate augmentation seeds from model RNG")
    return cfg


def prepare(args, output):
    cfg = configuration(args, output)
    trainer = instantiate(cfg.trainer, cfg=cfg)
    base = trainer.train_dataset.dataset
    inventory = []
    for rid, (dataset, session, desc) in base._recordings.items():
        inventory.append(dict(recording_id=rid, dataset_id=dataset, session_id=session,
                              units=len(desc["rows"]), intervals=desc["intervals"]))
    trainer.train_loader.sampler.set_epoch(0)
    if hasattr(base, "probe_sources"):
        quotas = Counter(x.recording_id for x in trainer.train_loader.sampler)
        if (set(quotas) != set(base.probe_sources)
                or sum(quotas.values()) != cfg.samples_per_epoch
                or max(quotas.values()) - min(quotas.values()) > 1):
            raise RuntimeError("Production sampler did not preserve equal probe quotas")
        write_json(output / "probe_quotas.json", dict(
            eligible_probes=len(quotas), quota_min=min(quotas.values()),
            quota_max=max(quotas.values()), probes_by_dataset=base.provenance["probes_by_dataset"],
            samples_per_epoch=sum(quotas.values())))
    indices = [dict(recording_id=x.recording_id, start=float(x.start), end=float(x.end))
               for x in itertools.islice(iter(trainer.train_loader.sampler), args.samples)]
    if len(indices) != args.samples:
        raise ValueError("Dataset has fewer windows than the calibration sample")
    write_json(output / "inventory.json", inventory)
    write_json(output / "windows.json", indices)
    write_json(output / "workload.json", dict(
        sessions=dict(Counter(row["dataset_id"] for row in inventory)),
        sampled_pairs_by_dataset=dict(Counter(x["recording_id"].split("/")[0] for x in indices)),
        windows_per_epoch=len(trainer.train_loader.sampler), samples=len(indices),
        selection="First fixed seeded windows from the configured production sampler",
        implementation=implementation_stamp(), gpu=torch.cuda.get_device_name(0),
        job_id=os.environ.get("SLURM_JOB_ID")))
    OmegaConf.save(trainer.cfg, output / "resolved_config.yaml", resolve=True)
    trainer.logger.finish()


def full_population_stress(trainer, largest, micro):
    """Repeat the largest eligible population with both views at full retention."""
    cfg = trainer.cfg
    base = trainer.train_dataset.dataset
    dataset, session, desc = base._recordings[largest["recording_id"]]
    begin = next(a for a, b in desc["intervals"] if b-a >= cfg.views.duration)
    data = base.registry.window(dataset, session, begin, begin+cfg.views.duration, desc)
    if hasattr(base, "probe_sources"):
        # Equal-probe training presents one insertion per pair. Stress the
        # largest eligible insertion without dropout, rather than a session
        # containing several probes (which would violate the objective).
        counts = Counter(row["probe_uid"] for _, _, info in base._recordings.values()
                         for row in info["rows"] if row["probe_uid"] in base.probe_sources)
        probe = max(counts, key=counts.get)
        rid = base.probe_sources[probe]
        dataset, session, desc = base._recordings[rid]
        begin = next(a for a, b in desc["intervals"] if b-a >= cfg.views.duration)
        data = base.get_raw_window(DatasetIndex(probe, begin, begin+cfg.views.duration))
        largest = dict(dataset_id=dataset, session_id=session, units=len(data.units), probe_uid=probe)
    item = dict(model_inputs=trainer.model.tokenize(data), unit_seqlen=len(data.units),
                unit_ids=data.units.id.tolist(), probe_ids=data.units.probe_id.tolist())
    cpu_stress = ContrastiveDatasetWrapper.collate([(item, item)] * micro, two_view=True)
    torch.cuda.reset_peak_memory_stats()
    stress = move_to_device(cpu_stress, trainer.device)
    # Three passes cover Adam states and already-resident accumulated grads.
    for index in range(3):
        with torch.autocast("cuda", dtype=trainer.precision.dtype):
            z = trainer.model(**stress["model_inputs"])
            loss, _ = trainer.ssl_loss(z, stress["unit_seqlen"], stress["unit_ids"], stress["probe_ids"])
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite stress loss")
        loss.backward()
        if index == 0:
            trainer.optimizer.step()
            trainer.optimizer.zero_grad(set_to_none=True)
        del z, loss
    check_gradients(trainer.optimizer)
    trainer.optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    return largest


def candidate(args, output):
    result = dict(micro_batch_size=args.micro, batch_size=args.batch, status="running")
    path = output / f"micro{args.micro}_batch{args.batch}.json"
    stage = "setup"
    try:
        cfg = configuration(args, output)
        trainer = instantiate(cfg.trainer, cfg=cfg)
        result.update(encoder_parameters=sum(p.numel() for p in trainer.model.parameters()),
                      projector_parameters=sum(p.numel() for p in trainer.ssl_loss.parameters()))
        trainer.optimizer.register_step_pre_hook(check_gradients)
        inventory = json.loads((output / "inventory.json").read_text())
        largest = max(inventory, key=lambda x: x["units"])
        stage = "full_population_stress"
        largest = full_population_stress(trainer, largest, args.micro)
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        peak = torch.cuda.max_memory_allocated() / 2**30
        result.update(stress_peak_gib=peak, total_gpu_gib=total,
                      stress_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                      stress_population={k: largest[k] for k in ("dataset_id", "session_id", "units", "probe_uid") if k in largest},
                      headroom_fraction=1-peak/total, eligible=peak <= total*0.85)
        # Reinitialize after stress so every timing candidate starts identically.
        trainer.logger.finish()
        del trainer
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        trainer = instantiate(cfg.trainer, cfg=cfg)
        trainer.optimizer.register_step_pre_hook(check_gradients)
        indices = json.loads((output / "windows.json").read_text())
        fixed = FixedPairs(trainer.train_dataset, indices, cfg.seed)
        trainer.train_loader = NuCLRTrainLoader(
            fixed, FixedSampler(len(fixed)), args.micro, trainer.accumulation_steps, cfg,
            drop_last=False,
        )
        counts = Counter()
        losses = []
        def record(module, positional, kwargs, output_tuple):
            counts["pairs"] += len(kwargs["seqlen"]) // 2
            losses.append(float(output_tuple[0].detach()))
        hook = trainer.ssl_loss.register_forward_hook(record, with_kwargs=True)
        stage = "mixed_data_timing"
        timings = []
        expected_usable = None
        # Full fixed-sample warmup populates the same files for every candidate.
        for repeat in range(args.repeats + 1):
            counts.clear()
            losses.clear()
            start_steps = trainer.train_step
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start = time.monotonic()
            trainer.train_epoch()
            torch.cuda.synchronize()
            elapsed = time.monotonic() - start
            # The production wrapper can drop unusable views (e.g. no units
            # after augmentation). Require the same usable cohort each pass,
            # rather than assuming every sampled window produces a pair.
            if not 0 < counts["pairs"] <= len(fixed) or not np.isfinite(losses).all():
                raise RuntimeError("Incomplete or nonfinite calibration pass")
            if expected_usable is None:
                expected_usable = counts["pairs"]
            elif counts["pairs"] != expected_usable:
                raise RuntimeError("Usable calibration cohort changed between repeats")
            if trainer.train_step-start_steps != len(fixed)//args.batch:
                raise RuntimeError("Unexpected optimizer update count")
            if repeat:
                timings.append(dict(seconds=elapsed, pairs_per_second=len(fixed)/elapsed,
                                    optimizer_steps=trainer.train_step-start_steps,
                                    peak_gib=torch.cuda.max_memory_allocated()/2**30,
                                    mean_micro_loss=float(np.mean(losses))))
            print(f"PASS micro={args.micro} batch={args.batch} repeat={repeat} seconds={elapsed:.2f}", flush=True)
        hook.remove()
        result.update(status="passed", timings=timings, usable_pairs=expected_usable,
                      sampled_pairs=len(fixed),
                      median_pairs_per_second=float(np.median([x["pairs_per_second"] for x in timings])))
        trainer.logger.finish()
    except torch.OutOfMemoryError as error:
        result.update(status="out_of_memory", stage=stage, eligible=False, error=str(error))
    except Exception as error:
        result.update(status="failed", stage=stage, eligible=False, error=f"{type(error).__name__}: {error}")
        write_json(path, result)
        raise
    write_json(path, result)
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--config", default="train_nuclr_allen_ibl_parcc")
    parser.add_argument("--override", action="append", default=[])
    parser.add_argument("--samples", type=int, default=384)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--micro-sizes", nargs="+", type=int, default=[3, 6, 8, 12, 16, 24])
    parser.add_argument("--batch", type=int, default=96)
    parser.add_argument("--effective-batches", nargs="+", type=int, default=[48, 96, 192])
    parser.add_argument("--micro", type=int)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID") or torch.cuda.device_count() != 1:
        raise RuntimeError("Requires one GPU inside an existing Slurm allocation")
    if args.samples <= 0 or args.repeats < 1:
        parser.error("Samples and repeats must be positive")
    if any(b <= 0 or args.samples % b for b in [args.batch, *args.effective_batches]):
        parser.error("Samples must be divisible by every effective batch")
    if any(m <= 0 or any(b % m for b in [args.batch, *args.effective_batches])
           for m in ([args.micro] if args.micro else args.micro_sizes)):
        parser.error("Every effective batch must be divisible by every micro-batch")
    torch.cuda.set_device(0)
    output = Path(args.output).resolve()
    if args.micro:
        return candidate(args, output)
    output.mkdir(parents=True, exist_ok=False)
    prepare(args, output)
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    results = []
    def run(micro, batch):
        command = [sys.executable, "-u", __file__, "--output", str(output),
                   "--config", args.config, "--micro", str(micro), "--batch", str(batch),
                   "--samples", str(args.samples), "--repeats", str(args.repeats),
                   "--effective-batches", *map(str, args.effective_batches)]
        for override in args.override:
            command += ["--override", override]
        print(f"CANDIDATE micro={micro} effective_batch={batch}", flush=True)
        with (output / f"micro{micro}_batch{batch}.log").open("w") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        result = json.loads((output / f"micro{micro}_batch{batch}.json").read_text())
        if result["status"] == "passed":
            previous = [x["usable_pairs"] for x in results if x["status"] == "passed"]
            if previous and result["usable_pairs"] != previous[0]:
                raise RuntimeError("Usable calibration cohort changed between candidates")
        results.append(result)
        write_json(output / "results.json", results)
        print(json.dumps(result), flush=True)
        return result
    for micro in sorted(set(args.micro_sizes)):
        result = run(micro, args.batch)
        if result["status"] == "out_of_memory":
            break
    eligible = [x for x in results if x.get("eligible") and x["status"] == "passed"]
    if not eligible:
        raise RuntimeError("No tested micro-batch retained 15% memory headroom")
    fastest = max(x["median_pairs_per_second"] for x in eligible)
    best = min((x for x in eligible if x["median_pairs_per_second"] >= fastest*0.95),
               key=lambda x: x["micro_batch_size"])
    for batch in sorted(set(args.effective_batches) - {args.batch}):
        run(best["micro_batch_size"], batch)
    write_json(output / "summary.json", dict(
        results=results, selected_micro_batch_size=best["micro_batch_size"],
        selection="Smallest within 5% of fastest mixed-data rate, with >=15% stress headroom",
        caveat="Bounded warm-cache throughput; effective batch learning quality needs controlled pretraining comparisons. Stress is conservative repeated maximum-population data, not a typical batch."))


if __name__ == "__main__":
    main()
