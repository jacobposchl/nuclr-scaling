"""Standard NuCLR with explicit equal-probe sampling and update normalization."""

from functools import partial
import multiprocessing as mp

from hydra.utils import instantiate
from omegaconf import OmegaConf
import torch

from .nuclr_pretrainer import NuCLRPreTrainer
from .gradient_accumulation import pretraining_batch_settings
from src.datasets.probe_balanced import ProbeContrastiveDatasetWrapper
from src.samplers import DistributedSamplerWrapper
from src.samplers.probe_balanced import ProbeBalancedWindowSampler


class ProbeBalancedPreTrainer(NuCLRPreTrainer):
    def setup_train_loader(self):
        if self.world_size != 1:
            raise ValueError("Probe-balanced training currently supports one GPU")
        if self.cfg.loss.get("weighting") != "equal_probe" or self.cfg.samples_per_recording is not None:
            raise ValueError("Probe sampling requires equal_probe loss and no recording quota")
        self.micro_batch_size, self.accumulation_steps = pretraining_batch_settings(self.cfg, self.world_size)
        base = instantiate(self.cfg.dataset, root=self.cfg.data_root, regime="pretrain", split="train+val",
                           transform=instantiate(self.cfg.train_transform))
        ds = ProbeContrastiveDatasetWrapper(base, self.model.tokenize)
        ds.enable_two_views(max_distance=self.cfg.views.max_distance, seed=self.cfg.seed)
        windows = ProbeBalancedWindowSampler(
            sampling_intervals=ds.get_sampling_intervals(), window_length=self.model.ctx_duration,
            samples_per_epoch=self.cfg.samples_per_epoch, seed=self.cfg.seed,
        )
        base.provenance.update(samples_per_epoch=len(windows),
                               probe_quota_floor=len(windows) // len(base.probe_sources),
                               probe_quota_remainder=len(windows) % len(base.probe_sources))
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
            f"Probe-balanced pretraining: {len(base.recording_ids)} sessions, {len(base.probe_sources)} probes, "
            f"{len(windows)} equally weighted probe pairs per epoch; "
            f"batch {self.cfg.batch_size}, micro-batch {self.micro_batch_size}. "
            "Partial batches are retained and normalized by valid probe count."
        )
