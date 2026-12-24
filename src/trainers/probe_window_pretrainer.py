"""Joint pretraining with duration-proportional, single-probe view pairs."""

from collections import Counter
from hydra.utils import instantiate
from omegaconf import OmegaConf

from .nuclr_batching import NuCLRTrainLoader
from .nuclr_pretrainer import NuCLRPreTrainer
from .gradient_accumulation import pretraining_batch_settings
from src.datasets.probe_balanced import ProbeContrastiveDatasetWrapper
from src.datasets.stimulus_pairs import stimulus_domains
from src.samplers import DistributedSamplerWrapper
from src.samplers.probe_window import ProbeWindowSampler


class ProbeWindowPreTrainer(NuCLRPreTrainer):
    def setup_model(self, ckpt):
        super().setup_model(ckpt)
        mode = self.cfg.get("triton_kernels")
        if mode and mode != "stock":
            from src.nn.nuclr_kernels import install_kernels
            install_kernels(self.model, mode, self.cfg.precision)
            self.logger.info(f"NuCLR Triton kernels enabled: {mode}")

    def setup_train_loader(self):
        if self.world_size != 1:
            raise ValueError("Probe-window stratification currently requires one GPU")
        if self.cfg.loss.get("weighting") != "equal_probe" or self.cfg.samples_per_recording is not None:
            raise ValueError("Probe-window sampling requires equal_probe loss and no recording quota")
        self.micro_batch_size, self.accumulation_steps = pretraining_batch_settings(self.cfg, self.world_size)
        base = instantiate(self.cfg.dataset, root=self.cfg.data_root, regime="pretrain", split="train+val",
                           transform=instantiate(self.cfg.train_transform))
        if self.cfg.get("ram_windows", False):
            if self.cfg.get("indexed_windows", False):
                raise ValueError("Choose one window source")
            self.logger.info(f"Preloading spikes from {len(base._recordings)} training recordings")
            self.ram_table = base.registry.preload_windows(base._recordings)
            self.logger.info(f"Training spikes in host memory: {self.ram_table}")
        ds = ProbeContrastiveDatasetWrapper(base, self.model.tokenize)
        selected = self.cfg.views.get("same_stimulus_datasets")
        domains = None
        if selected is not None:
            domains = stimulus_domains(base, selected, self.model.ctx_duration)
            base.provenance["positive_pair_policy"] = {
                "same_stimulus_datasets": list(selected), "matched_max_distance": None,
                "other_max_distance": self.cfg.views.max_distance,
                "match": "full_windows_same_label_across_repeats_post_gabor_separate",
                "matched_probes": len(domains), "capacity": "original_valid_recording_time",
            }
        ds.enable_two_views(max_distance=self.cfg.views.max_distance, seed=self.cfg.seed,
                            stimulus_domains=domains)
        windows = ProbeWindowSampler(sampling_intervals=ds.get_sampling_intervals(),
            window_length=self.model.ctx_duration, batch_size=self.cfg.batch_size, seed=self.cfg.seed,
            stimulus_domains=domains)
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
        self.train_loader = NuCLRTrainLoader(
            ds, sampler, self.micro_batch_size, self.accumulation_steps, self.cfg, drop_last=False,
        )
        self.train_dataset = ds
        self.logger.info(
            f"Probe-window pretraining: {len(base.recording_ids)} sessions, {len(base.probe_sources)} probes, "
            f"{len(windows)} pairs per epoch; dataset shares {windows.dataset_shares}; "
            f"batch {self.cfg.batch_size}, micro-batch {self.micro_batch_size}. "
            "Partial batches retained; equal valid probe-pair loss weights."
        )
