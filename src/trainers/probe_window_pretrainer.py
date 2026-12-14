"""Joint pretraining with duration-proportional, single-probe view pairs."""

from collections import Counter
from functools import partial
import multiprocessing as mp

from hydra.utils import instantiate
from omegaconf import OmegaConf
import torch

from .nuclr_pretrainer import NuCLRPreTrainer
from .gradient_accumulation import pretraining_batch_settings
from src.datasets.probe_balanced import ProbeContrastiveDatasetWrapper
from src.samplers import DistributedSamplerWrapper
from src.samplers.probe_window import ProbeWindowSampler


class ProbeWindowPreTrainer(NuCLRPreTrainer):
    def setup_train_loader(self):
        if self.world_size != 1:
            raise ValueError("Probe-window stratification currently requires one GPU")
        if self.cfg.loss.get("weighting") != "equal_probe" or self.cfg.samples_per_recording is not None:
            raise ValueError("Probe-window sampling requires equal_probe loss and no recording quota")
        self.micro_batch_size, self.accumulation_steps = pretraining_batch_settings(self.cfg, self.world_size)
        base = instantiate(self.cfg.dataset, root=self.cfg.data_root, regime="pretrain", split="train+val",
                           transform=instantiate(self.cfg.train_transform))
        ds = ProbeContrastiveDatasetWrapper(base, self.model.tokenize)
        ds.enable_two_views(max_distance=self.cfg.views.max_distance, seed=self.cfg.seed)
        windows = ProbeWindowSampler(sampling_intervals=ds.get_sampling_intervals(),
            window_length=self.model.ctx_duration, batch_size=self.cfg.batch_size, seed=self.cfg.seed)
        expected = self.cfg.get("expected_probe_window_capacity")
        if expected is not None and dict(expected) != windows.dataset_capacities:
            raise ValueError(f"Probe-window capacity changed: {windows.dataset_capacities}; expected {dict(expected)}")
        base.provenance.update(
            sampling="probe_window_capacity_proportional_stratified_optimizer_batches",
            samples_per_epoch=len(windows), dataset_window_capacities=windows.dataset_capacities,
            dataset_target_shares=windows.dataset_shares, probe_window_capacities=windows.probe_capacities,
            sessions_by_dataset=dict(Counter(r.split("/")[0] for r in base.recording_ids)),
            stratification_batch_size=self.cfg.batch_size,
            temporal_draws="fresh_uniform_valid_continuous_starts",
            epoch_definition="sum_per_probe_sum_per_interval_floor_duration_over_window",
        )
        OmegaConf.update(self.cfg, "data_provenance", base.provenance, force_add=True)
        sampler = DistributedSamplerWrapper(windows, drop_last=False)
        has_workers = self.cfg.num_workers > 0
        self.train_loader = torch.utils.data.DataLoader(
            ds, sampler=sampler, collate_fn=partial(ds.collate, two_view=True),
            batch_size=self.micro_batch_size, num_workers=self.cfg.num_workers, drop_last=False,
            pin_memory=self.cfg.pin_memory,
            persistent_workers=self.cfg.persistent_workers if has_workers else False,
            multiprocessing_context=mp.get_context("fork") if has_workers else None,
        )
        self.train_dataset = ds
        self.logger.info(
            f"Probe-window pretraining: {len(base.recording_ids)} sessions, {len(base.probe_sources)} probes, "
            f"{len(windows)} pairs per epoch; dataset shares {windows.dataset_shares}; "
            f"batch {self.cfg.batch_size}, micro-batch {self.micro_batch_size}. "
            "Partial batches retained; equal valid probe-pair loss weights."
        )
