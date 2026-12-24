"""Bounded validation/timing only; all updated weights are discarded."""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import time


def check_sampler():
    """Check exposure, temporal gaps, tail retention and epoch reproducibility."""
    from types import SimpleNamespace
    import numpy as np
    from src.samplers.probe_window import ProbeWindowSampler

    domains = {
        "a/session/p1": SimpleNamespace(start=np.array([0., 200.]), end=np.array([100., 240.])),
        "a/session/p2": SimpleNamespace(start=np.array([0.]), end=np.array([60.])),
        "b/session/p1": SimpleNamespace(start=np.array([0.]), end=np.array([80.])),
        "c/session/p1": SimpleNamespace(start=np.array([10.]), end=np.array([30.])),
    }
    def make(**kwargs):
        return ProbeWindowSampler(sampling_intervals=domains, window_length=20., batch_size=7, seed=42, **kwargs)
    sampler = make()
    def signature(s):
        return [(x.recording_id, x.start, x.end) for x in s]
    first = signature(sampler)
    assert first == signature(make()) and first == signature(sampler)
    assert len(first) == 15 and len(first) % sampler.batch_size == 1
    assert Counter(p for p, _, _ in first) == sampler.probe_capacities
    assert sampler.dataset_capacities == {"a": 10, "b": 4, "c": 1}
    for probe, start, end in first:
        intervals = domains[probe]
        assert math.isclose(end - start, 20.) and any(a <= start and end <= b for a, b in zip(intervals.start, intervals.end))
    sampler.set_epoch(1)
    second = signature(sampler)
    assert second != first and Counter(p for p, _, _ in second) == sampler.probe_capacities
    resumed = make()
    resumed.set_epoch(1)
    assert second == signature(resumed)
    # Tiny and highly unequal datasets must not disappear or overrun quotas.
    for batch_size in (1, 2, 7, 84):
        unequal = {f"d{i}/s/p": SimpleNamespace(start=np.array([0.]), end=np.array([20. * n]))
                   for i, n in enumerate((1, 2, 97))}
        s = ProbeWindowSampler(sampling_intervals=unequal, window_length=20., batch_size=batch_size, seed=7)
        assert Counter(x.recording_id for x in s) == s.probe_capacities
    for start, end in (([0., 10.], [30., 40.]), ([0.], [19.]), ([float("nan")], [40.])):
        try:
            ProbeWindowSampler(sampling_intervals={"a/s/p": SimpleNamespace(start=np.array(start), end=np.array(end))},
                               window_length=20., batch_size=7, seed=42)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid sampling domain accepted")


def check_grouped_loss(trainer, batch):
    """Compare the exact same embedding inputs, weights and gradients in BF16."""
    import torch
    from src.losses.nuclr_loss import NuCLRLoss
    from src.utils import move_to_device

    data = move_to_device(batch, trainer.device)
    fused = trainer.ssl_loss
    reference = NuCLRLoss(dim_in=trainer.model.emb_dim, tau=fused.tau, dcl=fused.dcl,
                          full_denom=fused.full_denom, weighting="equal_probe").to(trainer.device)
    reference.load_state_dict(fused.state_dict(), strict=True)
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        z = trainer.model(**data["model_inputs"])
    z = z.detach().requires_grad_()

    def evaluate(objective):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss, info = objective(x=z, seqlen=data["unit_seqlen"], unit_ids=data["unit_ids"],
                                   probe_ids=data["probe_ids"], prefix="train/")
        grads = torch.autograd.grad(loss, (z, *objective.parameters()))
        return info, torch.cat([g.flatten().float() for g in grads])

    expected, ref = evaluate(reference)
    actual, grad = evaluate(fused)
    errors = {k: abs(expected[k] - actual[k]) for k in expected}
    relative = float((grad - ref).norm() / ref.norm().clamp_min(1e-12))
    if not (errors["train/loss_weight"] == 0 and relative < .03
            and all(v < .01 for v in errors.values())):
        raise ValueError(f"Grouped probe loss failed BF16 comparison: {errors}, {relative}")
    return dict(absolute_errors=errors, gradient_relative_l2=relative)


def check_kernels(trainer, batch):
    """Compare the installed kernels with compiled PyTorch on the same real inputs."""
    from statistics import median
    import torch
    from src.utils import instantiate, move_to_device

    x = move_to_device(batch, trainer.device)
    model, objective = trainer.model, trainer.ssl_loss
    reference = instantiate(trainer.cfg.model).to(trainer.device).train()
    reference.load_state_dict(model.state_dict(), strict=True)
    reference.enable_compiled_kernels()
    rng = torch.cuda.get_rng_state()

    def run(encoder):
        encoder.zero_grad(set_to_none=True)
        objective.zero_grad(set_to_none=True)
        torch.cuda.set_rng_state(rng)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            z = encoder(**x["model_inputs"])
            loss, logs = objective(x=z, seqlen=x["unit_seqlen"], unit_ids=x["unit_ids"],
                                   probe_ids=x["probe_ids"], prefix="train/")
        if logs["train/loss_weight"] != len(x["unit_seqlen"]) // 2:
            raise ValueError("Wrong probe count in kernel check")
        loss.backward()
        return z.detach().float(), float(loss.detach())

    def measure(encoder):
        # Warm compilation and compare with dropout active and the RNG reset.
        z, loss = run(encoder)
        gradients = torch.cat([p.grad.detach().flatten().float() for module in (encoder, objective)
                               for p in module.parameters() if p.requires_grad])
        if not (math.isfinite(loss) and torch.isfinite(z).all() and torch.isfinite(gradients).all()):
            raise ValueError("Nonfinite output, gradient or loss in kernel check")
        torch.cuda.synchronize()
        times = []
        for _ in range(3):
            start = time.perf_counter()
            run(encoder)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
        encoder.zero_grad(set_to_none=True)
        objective.zero_grad(set_to_none=True)
        return z, loss, gradients, median(times)

    def relative(a, b):
        return float((a - b).norm() / b.norm().clamp_min(1e-12))

    expected, baseline, grad, seconds = measure(reference)
    actual, fused, candidate, fused_seconds = measure(model)
    torch.cuda.set_rng_state(rng)
    checks = dict(mode=trainer.cfg.triton_kernels, reference_loss=baseline, fused_loss=fused,
                  output_relative_l2=relative(actual, expected), gradient_relative_l2=relative(candidate, grad),
                  reference_seconds=seconds, fused_seconds=fused_seconds,
                  fixed_microbatch_speedup=seconds/fused_seconds)
    if not (abs(fused - baseline) < .02 and checks["output_relative_l2"] < .03
            and checks["gradient_relative_l2"] < .05):
        raise ValueError(f"Fixed-input BF16 kernel comparison failed: {checks}")
    return checks


def main():
    from src.nuclr_runtime import configure_nuclr_allocator
    configure_nuclr_allocator()
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "TORCHINDUCTOR_COMPILE_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"

    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--artifact-root", required=True)
    parser.add_argument("--config", default="train_nuclr_joint_inductive_probe_window_150k")
    parser.add_argument("--triton-kernels", choices=["stock", "temporal", "temporal_ffn"])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--grouped-loss", action="store_true")
    parser.add_argument("--indexed-windows", action="store_true")
    parser.add_argument("--ram-windows", action="store_true")
    parser.add_argument("--warmup-updates", type=int, default=20)
    parser.add_argument("--timed-updates", type=int, default=100)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID") or not os.environ.get("SLURM_STEP_ID"):
        raise RuntimeError("Validation requires a step in an existing GPU allocation")
    if args.warmup_updates < 1 or not 1 <= args.timed_updates <= 500:
        parser.error("Use positive warmup and 1–500 timed updates")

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
        raise RuntimeError("Select exactly one GPU")
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    result = dict(state="running", purpose="validation", job_id=os.environ["SLURM_JOB_ID"],
                  tracking_status="disabled", updates=[],
                  step_id=os.environ["SLURM_STEP_ID"], training_started=False, weights_discarded=True)
    def save():
        (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    save()
    try:
        check_sampler()
        result["synthetic_sampler_checks"] = "passed"
        with initialize_config_dir(config_dir=str(Path("configs").resolve()), version_base="1.2"):
            cfg = compose(config_name=args.config)
        if args.triton_kernels:
            OmegaConf.update(cfg, "triton_kernels", args.triton_kernels, force_add=True)
        if args.seed is not None:
            cfg.seed = args.seed
        if args.workers is not None:
            cfg.num_workers = args.workers
        if args.ram_windows:
            if args.indexed_windows:
                parser.error("Choose one window source")
            OmegaConf.update(cfg, "ram_windows", True, force_add=True)
        if args.indexed_windows:
            os.environ["NUCLR_INDEXED_WINDOWS"] = "1"
            OmegaConf.update(cfg, "indexed_windows", True, force_add=True)
        if args.grouped_loss:
            if cfg.get("triton_kernels") != "temporal" or cfg.loss.weighting != "equal_probe":
                raise ValueError("Grouped comparison requires temporal Triton and equal-probe weights")
            cfg.loss._target_ = "src.losses.nuclr_probe_grouped.GroupedProbeLoss"
        result.update(seed=cfg.seed, workers=cfg.num_workers,
                      loss=cfg.loss._target_,
                      kernels=cfg.get("triton_kernels", "stock"),
                      stimulus_matched=bool(cfg.views.get("same_stimulus_datasets")))
        if cfg.get("triton_kernels", "stock") != "stock":
            gpu = torch.cuda.get_device_properties(0)
            if "B200" not in gpu.name or gpu.total_memory < 160 * 2**30:
                raise ValueError("Joint Triton validation expects a full B200")
        assert cfg.model.dim == 256 and not cfg.model.get("rate_separation", False)
        assert cfg.batch_size > 0 and cfg.batch_size % cfg.micro_batch_size == 0
        assert cfg.num_epochs > 0
        assert cfg.precision == "bf16" and cfg.compile_kernels
        assert not cfg.ckpt.resume and cfg.ckpt.load_from is None
        OmegaConf.update(cfg, "output_dir", str(output), force_add=True)
        OmegaConf.update(cfg, "artifact_root", str(Path(args.artifact_root).resolve()), force_add=True)
        OmegaConf.update(cfg, "disable_pbar", True, force_add=True)
        cfg.ckpt.enable = False
        cfg.save_embs.enable = False
        cfg.wandb.mode = "disabled"
        cfg.wandb.job_type = "validation"
        # The artifact store lives outside the frozen checkout. Select the
        # checkout's manifests explicitly before the runner resolves paths.
        for key in ("registry", "split_manifest"):
            cfg.dataset[key] = str(Path(cfg.dataset[key]).resolve())
        freeze_data_inputs(cfg, output, args.artifact_root)
        trainer = instantiate(cfg.trainer, cfg=cfg)
        OmegaConf.save(trainer.cfg, output / "resolved_config.yaml", resolve=True)
        base = trainer.train_dataset.dataset
        sampler = trainer.train_loader.sampler.sampler
        sessions = dict(Counter(r.split("/")[0] for r in base.recording_ids))
        assert sessions == {"allen_visual_behavior": 88, "allen_visual_coding": 42, "ibl_brain_wide_bench_2026": 391}
        assert len(sampler) == 460829
        assert trainer.optimizer_steps_per_epoch == math.ceil(len(sampler) / cfg.batch_size)
        if cfg.views.get("same_stimulus_datasets"):
            from scripts.validate_stimulus_pairs import check_epoch
            result["stimulus_check"] = check_epoch(trainer)
            save()
        indices = list(sampler)
        assert Counter(x.recording_id for x in indices) == sampler.probe_capacities
        if args.indexed_windows or args.ram_windows:
            # Exercise both lookups on real windows before timing or worker creation.
            checked = set()
            os.environ["NUCLR_VERIFY_INDEXED_WINDOWS"] = "1"
            try:
                for sample in indices:
                    rid = base.probe_sources[sample.recording_id]
                    if rid not in checked:
                        base.get_raw_window(sample)
                        checked.add(rid)
                        if len(checked) == len(base.recording_ids):
                            break
            finally:
                os.environ.pop("NUCLR_VERIFY_INDEXED_WINDOWS", None)
            validated = (base.registry.verified_ram_windows if args.ram_windows
                         else base.registry.verified_indexed_windows)
            if len(checked) != 521 or not validated:
                raise ValueError("Incomplete indexed window validation")
            result.update(window_checks=len(checked))
            if args.ram_windows:
                if validated != len(checked):
                    raise ValueError("Not all training sessions used verified RAM windows")
                result.update(ram_table=trainer.ram_table, verified_ram_windows=validated)
            else:
                result.update(indexed_sessions=sum("_window_index" in desc for _, _, desc
                                                   in base._recordings.values()),
                              verified_indexed_windows=validated)
            print("WINDOW_CHECK", len(checked), "verified", validated, flush=True)
        batch_ranges = {d: [cfg.batch_size, 0] for d in sampler.dataset_shares}
        for offset in range(0, len(indices), cfg.batch_size):
            batch = indices[offset:offset + cfg.batch_size]
            counts = Counter(x.recording_id.split("/")[0] for x in batch)
            for d, share in sampler.dataset_shares.items():
                assert abs(counts[d] - len(batch) * share) <= 1.000001, {
                    "offset": offset, "dataset": d, "count": counts[d],
                    "target": len(batch) * share, "batch_pairs": len(batch)}
                if len(batch) == cfg.batch_size:
                    batch_ranges[d][0] = min(batch_ranges[d][0], counts[d])
                    batch_ranges[d][1] = max(batch_ranges[d][1], counts[d])
        result.update(sessions=sessions, probes=base.provenance["probes_by_dataset"],
                      capacities=sampler.dataset_capacities, shares=sampler.dataset_shares,
                      full_batch_count_ranges=batch_ranges, samples_per_epoch=len(sampler),
                      steps_per_epoch=trainer.optimizer_steps_per_epoch,
                      total_steps=trainer.optimizer_steps_per_epoch * cfg.num_epochs,
                      batch_size=cfg.batch_size, micro_batch_size=cfg.micro_batch_size,
                      epochs=cfg.num_epochs)
        save()
        accumulator = GradientAccumulator(trainer.optimizer, weighted=True)

        def backward(batch):
            assert batch is not None
            batch = move_to_device(batch, "cuda")
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                z = trainer.model(**batch["model_inputs"])
                assert torch.isfinite(z).all()
                loss, logs = trainer.ssl_loss(x=z, seqlen=batch["unit_seqlen"],
                    unit_ids=batch["unit_ids"], probe_ids=batch["probe_ids"], prefix="train/")
            assert torch.isfinite(loss)
            assert logs["train/loss_weight"] == len(batch["unit_seqlen"]) // 2
            accumulator.backward(loss, logs)

        def check_gradients():
            assert all(torch.isfinite(p.grad).all() for group in trainer.optimizer.param_groups
                       for p in group["params"] if p.grad is not None)

        iterator = iter(trainer.train_loader)
        if cfg.get("triton_kernels", "stock") != "stock":
            from itertools import chain
            first = next(iterator)
            result["kernel_check"] = check_kernels(trainer, first)
            print("KERNEL_CHECK", json.dumps(result["kernel_check"]), flush=True)
            if args.grouped_loss:
                result["loss_check"] = check_grouped_loss(trainer, first)
                print("LOSS_CHECK", json.dumps(result["loss_check"]), flush=True)
            save()
            iterator = chain([first], iterator)
        torch.cuda.reset_peak_memory_stats()
        measured_start = None
        block_start = None
        blocks = []
        loader_seconds = 0.
        for update in range(args.warmup_updates + args.timed_updates):
            if update == args.warmup_updates:
                torch.cuda.synchronize()
                block_start = measured_start = time.monotonic()
                print("WARMUP_COMPLETE", args.warmup_updates, flush=True)
            for _ in range(trainer.accumulation_steps):
                before = time.monotonic()
                batch = next(iterator)
                if measured_start is not None:
                    loader_seconds += time.monotonic() - before
                backward(batch)
            assert accumulator.weight == cfg.batch_size
            if update == 0:
                check_gradients()
            logs = accumulator.step()
            trainer.lr_scheduler.step()
            result["updates"].append({**logs, "train/step": update + 1,
                                      "phase": "warmup" if update < args.warmup_updates else "timed"})
            n = update + 1 - args.warmup_updates
            if n > 0 and (n % 40 == 0 or n == args.timed_updates):
                torch.cuda.synchronize()
                now = time.monotonic()
                blocks.append((now - block_start) / ((n - 1) % 40 + 1))
                block_start = now
                print("BLOCK", n, "seconds/update", blocks[-1], flush=True)
        torch.cuda.synchronize()
        elapsed = time.monotonic() - measured_start
        result.update(timed_updates=args.timed_updates, timed_seconds=elapsed,
                      timed_loader_seconds=loader_seconds,
                      seconds_per_update_by_block=blocks,
                      mixed_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                      seconds_per_update=elapsed / args.timed_updates,
                      projected_training_hours=elapsed / args.timed_updates * result["total_steps"] / 3600,
                      mixed_peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                      timing_excludes="startup, sampler setup, warmup, tail and stress checks, report writes")
        save()
        # Exercise the actual partial optimizer batch and its normalization.
        ds = trainer.train_dataset
        tail_size = len(indices) % cfg.batch_size
        if tail_size:
            tail = indices[-tail_size:]
            for offset in range(0, tail_size, cfg.micro_batch_size):
                backward(ds.collate([ds[x] for x in tail[offset:offset + cfg.micro_batch_size]], two_view=True))
            assert accumulator.weight == tail_size
            check_gradients()
            accumulator.step()
        result["tail_pairs"] = tail_size
        # Conservative stress case: a full micro-batch of the largest probe.
        neuron_counts = Counter(row["probe_uid"] for _, _, desc in base._recordings.values()
                                for row in desc["rows"] if row["probe_uid"] in base.probe_sources)
        largest = max(neuron_counts, key=neuron_counts.get)
        lower, _ = sampler.domains[largest]
        index = DatasetIndex(largest, float(lower[0]), float(lower[0] + cfg.views.duration))
        base.transform = None
        torch.cuda.reset_peak_memory_stats()
        backward(ds.collate([ds[index] for _ in range(cfg.micro_batch_size)], two_view=True))
        check_gradients()
        trainer.optimizer.zero_grad()
        result.update(state="passed", largest_probe=largest, largest_probe_neurons=neuron_counts[largest],
                      stress_peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                      gpu=torch.cuda.get_device_name(0))
        save()
        print(json.dumps(result, indent=2), flush=True)
    except Exception as error:
        result.update(state="failed", error=f"{type(error).__name__}: {error}")
        save()
        raise


if __name__ == "__main__":
    main()
