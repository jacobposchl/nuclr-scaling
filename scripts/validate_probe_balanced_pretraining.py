"""Validate the real cohort and GPU updates before the queued balanced run."""

import argparse
from collections import Counter
from functools import partial
from itertools import islice
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--config", default="train_nuclr_allen_ibl_parcc_probe_balanced_30epochs")
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID") or not os.environ.get("SLURM_STEP_ID"):
        raise RuntimeError("Validation must run inside an existing allocation step")
    import numpy as np
    import torch
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from torch_brain.datasets import DatasetIndex
    from src.datasets.probe_balanced import ProbeContrastiveDatasetWrapper
    from src.samplers.probe_balanced import ProbeBalancedWindowSampler
    from src.trainers.gradient_accumulation import GradientAccumulator
    from src.utils import move_to_device
    from src.utils.run_resources import require_idle_gpu

    torch.set_num_threads(1)
    torch.manual_seed(42)
    np.random.seed(42)
    require_idle_gpu(os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one GPU")
    torch.cuda.set_device(0)
    with initialize_config_dir(config_dir=str(Path("configs").resolve()), version_base="1.2"):
        cfg = compose(config_name=args.config)
    assert cfg.model.dim == 256 and not cfg.model.get("rate_separation", False)
    assert cfg.num_epochs == 30 and cfg.samples_per_epoch == 179306
    assert cfg.loss.weighting == "equal_probe" and cfg.samples_per_recording is None
    assert cfg.batch_size == 84 and cfg.micro_batch_size == 21
    assert not cfg.ckpt.resume and cfg.ckpt.load_from is None
    base = instantiate(cfg.dataset, root=cfg.data_root, regime="pretrain", split="train+val",
                       transform=instantiate(cfg.train_transform))
    expected = {"allen_visual_behavior": 103, "allen_visual_coding": 58, "ibl_brain_wide_bench_2026": 452}
    assert dict(Counter(rid.split("/")[0] for rid in base.recording_ids)) == expected
    sampler = ProbeBalancedWindowSampler(sampling_intervals=base.get_sampling_intervals(),
        window_length=cfg.views.duration, samples_per_epoch=cfg.samples_per_epoch, seed=cfg.seed)
    counts = Counter(index.recording_id for index in sampler)
    assert sum(counts.values()) == cfg.samples_per_epoch
    assert len(counts) == len(base.probe_sources)
    assert max(counts.values()) - min(counts.values()) <= 1
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(cfg, output / "config.yaml", resolve=True)
    model = instantiate(cfg.model).cuda().train()
    loss_cfg = OmegaConf.to_container(cfg.loss, resolve=True)
    loss_cfg["dim_in"] = model.emb_dim
    objective = instantiate(loss_cfg).cuda().train()
    if cfg.compile_kernels:
        model.enable_compiled_kernels()
    optimizer = torch.optim.AdamW(list(model.parameters()) + list(objective.parameters()), lr=cfg.lr.peak)
    accumulator = GradientAccumulator(optimizer, weighted=True)
    ds = ProbeContrastiveDatasetWrapper(base, model.tokenize)
    ds.enable_two_views(cfg.views.max_distance, cfg.seed)
    # Exercise real multiworker loading and the production accumulation weights.
    indices = list(islice(iter(sampler), cfg.batch_size))
    loader = torch.utils.data.DataLoader(ds, sampler=indices, batch_size=cfg.micro_batch_size,
        num_workers=cfg.num_workers, pin_memory=cfg.pin_memory,
        collate_fn=partial(ds.collate, two_view=True), multiprocessing_context="fork")
    torch.cuda.reset_peak_memory_stats()
    for batch in loader:
        batch = move_to_device(batch, "cuda")
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss, logs = objective(model(**batch["model_inputs"]), batch["unit_seqlen"],
                batch["unit_ids"], batch["probe_ids"], prefix="train/")
        assert torch.isfinite(loss) and logs["train/loss_weight"] == cfg.micro_batch_size
        accumulator.backward(loss, logs)
    assert accumulator.weight == cfg.batch_size
    assert all(torch.isfinite(p.grad).all() for group in optimizer.param_groups
               for p in group["params"] if p.grad is not None)
    mixed_logs = accumulator.step()
    mixed_peak = torch.cuda.max_memory_allocated() / 1024 ** 3
    del loader, batch, loss
    torch.cuda.empty_cache()
    # Conservative memory check: all 21 pairs contain the largest full probe.
    neuron_counts = Counter(row["probe_uid"] for _, _, desc in base._recordings.values()
                            for row in desc["rows"] if row["probe_uid"] in base.probe_sources)
    largest = max(neuron_counts, key=neuron_counts.get)
    lower, _ = sampler.domains[largest]
    index = DatasetIndex(largest, float(lower[0]), float(lower[0] + cfg.views.duration))
    base.transform = None
    batch = ds.collate([ds[index] for _ in range(cfg.micro_batch_size)], two_view=True)
    batch = move_to_device(batch, "cuda")
    torch.cuda.reset_peak_memory_stats()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        loss, logs = objective(model(**batch["model_inputs"]), batch["unit_seqlen"],
                              batch["unit_ids"], batch["probe_ids"], prefix="train/")
    assert torch.isfinite(loss) and logs["train/loss_weight"] == cfg.micro_batch_size
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    stress_peak = torch.cuda.max_memory_allocated() / 1024 ** 3
    result = dict(state="passed", job_id=os.environ["SLURM_JOB_ID"], sessions=expected,
        probes_by_dataset=base.provenance["probes_by_dataset"], excluded_probes=base.provenance["excluded_probes"],
        samples_per_epoch=sum(counts.values()), quota_min=min(counts.values()), quota_max=max(counts.values()),
        mixed_update=mixed_logs, mixed_peak_gib=mixed_peak, stress_peak_gib=stress_peak,
        largest_probe=largest, largest_probe_neurons=neuron_counts[largest],
        note="Validation optimizer updates are discarded; training starts fresh.")
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
