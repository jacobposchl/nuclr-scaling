"""Single-GPU NuCLR baseline on the seven training mice in Steinmetz 2019."""

from types import MethodType

import torch

from src.datasets.steinmetz_training import preload
from src.nn.nuclr_temporal import temporal_forward
from src.trainers.nuclr_pretrainer import NuCLRPreTrainer


class SteinmetzPreTrainer(NuCLRPreTrainer):
    def setup_model(self, ckpt):
        super().setup_model(ckpt)
        model = self.model
        layers = [b[0] for b in model.t_blocks] + [b[2] for b in model.st_blocks]
        if (self.world_size != 1 or not next(model.parameters()).is_cuda
                or self.cfg.precision != "bf16" or self.cfg.triton_kernels != "temporal"
                or model.rate_separation or model.ctx_duration != 20 or model.num_latents != 20
                or model.dim != 256 or (len(model.t_blocks), len(model.st_blocks)) != (2, 4)
                or any((layer.heads, layer.dim_head, layer.rotate_value) != (4, 64, True)
                       for layer in layers)):
            raise ValueError("Expected one GPU and the standard 10M BF16 temporal Triton recipe")
        for layer in layers:
            layer.forward = MethodType(temporal_forward, layer)
        self.logger.info("Enabled temporal Triton on six attention layers")

    def setup_train_loader(self):
        super().setup_train_loader()
        base = self.train_dataset.dataset
        if (len(base.recording_ids) != 63 or self.cfg.samples_per_recording is not None
                or self.cfg.batch_size != 84 or self.ssl_loss.weighting != "positive_matches"
                or len(self.train_loader.sampler) != self.cfg.pairs_per_epoch):
            raise ValueError("Unexpected Steinmetz training population, sampling or loss")
        if self.cfg.ram_windows:
            self.ram_table = preload(base)
            self.logger.info(f"Steinmetz RAM cache checked against disk: {self.ram_table}")

    def setup_optimizer(self, ckpt):
        super().setup_optimizer(ckpt)
        if self.optimizer_steps_per_epoch != self.cfg.expected_steps_per_epoch:
            raise ValueError("Actual optimizer schedule differs from the frozen plan")
        if ckpt is not None and self.cfg.ckpt.resume:
            # Continue the anchor and model RNG streams. Worker augmentation
            # streams restart with the new worker processes.
            state = ckpt["training_rng"]
            self.train_loader.sampler.sampler.generator.set_state(state["windows"].cpu())
            torch.set_rng_state(state["cpu"].cpu())
            torch.cuda.set_rng_state(state["cuda"].cpu())

    def _save_checkpoint(self):
        completed = self.epoch + 1
        if self.train_step != completed * self.optimizer_steps_per_epoch:
            raise RuntimeError("Incomplete Steinmetz epoch")
        self.add_checkpoint_items(training_rng={
            "windows": self.train_loader.sampler.sampler.generator.get_state(),
            "cpu": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(),
        })
        # The base trainer also refreshes last.pt atomically after every epoch.
        if completed in self.cfg.keep_epochs:
            super()._save_checkpoint()
