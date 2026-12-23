# Ported from the lab ZEN implementation; see docs/ZEN_DECODING.md.
from typing import Literal
from omegaconf import DictConfig
import torchfoo as tfoo

from hydra.utils import instantiate
import torch

from src.utils.ema import ema_update, get_model_copy, switch_ema
from src.trainers.zeroshot_base import ZeroshotBehaviorTrainer
from src.metrics.metrics import LOSS_DICT
from src.utils.util import move_to_device


class NuCLRBehaviorTrainer(ZeroshotBehaviorTrainer):
    def setup(self, ckpt: dict | None):
        super().setup(ckpt)
        self._setup_unit_encoder(ckpt)
        self._setup_decoder(ckpt)
        self._setup_optimizer(ckpt)

        if self.cfg.model_ema.enable:
            self.ema_decoder = get_model_copy(self.decoder)
            self.add_checkpoint_items(ema_decoder=self.ema_decoder)
            if ckpt is not None and self.cfg.ckpt.resume:
                self.ema_decoder.load_state_dict(ckpt["ema_decoder_state_dict"])
            else:
                self.logger.info("EMA model not loaded from ckpt (ckpt.resume=false)")

        self.decoder = tfoo.module.make_ddp(self.decoder)
        if self.cfg.unit_encoder_train.enable:
            self.unit_encoder = tfoo.module.make_ddp(self.unit_encoder)

    def set_model_mode(self, mode: Literal["train", "eval"]):
        self.mode = mode
        match mode:
            case "train":
                if self.cfg.model_ema.enable and self.cfg.model_ema.elastic:
                    switch_ema(self.ema_decoder, self.decoder)

                if self.cfg.unit_encoder_train.enable:
                    self.unit_encoder.train()
                else:
                    self.unit_encoder.eval()

                if self.cfg.gradual_unfreeze.epoch is not None:
                    if self.epoch < self.cfg.gradual_unfreeze.epoch:
                        self.decoder.freeze_backbone(True)
                    else:
                        self.decoder.freeze_backbone(False)

                self.decoder.train()
            case "eval":
                self.unit_encoder.eval()
                self.decoder.eval()
                if self.cfg.model_ema.enable:
                    # ZEN leaves its EMA copy in training mode, including for standalone evaluation.
                    self.ema_decoder.train(self.cfg.get("zen_reference_behavior", False))
            case _:
                raise ValueError(f"Unknown mode {mode}")

    def forward(self, X, Y):
        X_enc = X["encoder_input"]
        X_dec = X["decoder_input"]

        if self.cfg.unit_encoder_train.enable:
            uembs = self.unit_encoder(**X_enc)
        else:
            with torch.no_grad():
                uembs = self.unit_encoder(**X_enc).detach()

        decoder = self.decoder
        if self.mode == "eval" and self.cfg.model_ema.enable:
            decoder = self.ema_decoder

        ans = decoder(
            uembs,
            **X_dec,
            query_ts=Y["ts"],
            query_seqlen=Y["seqlen"],
        )
        return ans

    def train_batch(self, batches):
        """One optimizer update over CPU micro-batches, weighted by target count."""
        batches = [batch for batch in batches if batch is not None]
        weight = sum(batch[1]["values"].numel() for batch in batches)
        if not weight:
            return None
        self.optimizer.zero_grad(set_to_none=True)
        if self.cfg.model_ema.enable:
            # Preserve ZEN's pre-update EMA ordering, once per optimizer update.
            ema_update(self.ema_decoder, self.decoder, self.cfg.model_ema.beta)
        mean_loss = 0.0
        for batch in batches:
            X, Y = move_to_device(batch, self.device)
            fraction = Y["values"].numel() / weight
            with torch.autocast(device_type=self.device.type, dtype=self.precision.dtype):
                result = self.forward(X, Y)
                prediction, extra_loss = (result, None) if isinstance(result, torch.Tensor) else result
                loss = LOSS_DICT[self.train_dataset.loss_name](prediction, Y["values"])
                if extra_loss is not None:
                    loss = loss + extra_loss
                if not torch.isfinite(loss).all():
                    raise ValueError("Nonfinite decoder training loss")
            (loss * fraction).backward()
            mean_loss += loss.detach().item() * fraction
        self.grad_clip()
        self.optimizer.step()
        self.lr_scheduler.step()
        return mean_loss

    def grad_clip(self):
        if self.cfg.grad_clip.enable:
            max_norm = self.cfg.grad_clip.max_norm
            torch.nn.utils.clip_grad_norm_(self.decoder.parameters(), max_norm, error_if_nonfinite=True)
            if self.cfg.unit_encoder_train.enable:
                params = self.unit_encoder.parameters()
                torch.nn.utils.clip_grad_norm_(params, max_norm)

    def _setup_unit_encoder(self, ckpt: dict | None):
        self.unit_encoder = instantiate(self.cfg.unit_encoder)
        if ckpt is not None and self.cfg.ckpt.resume:
            previous = ckpt.get("embedding_provenance")
            current = self.unit_encoder.provenance
            if previous is None or any(previous.get(key) != value for key, value in current.items()):
                raise ValueError("Embedding source changed or is unverified; cannot resume decoder")

        gap = self.cfg.unit_encoder_window_gap
        self.train_dataset.connect_unit_encoder(self.unit_encoder, gap)
        self.val_dataset.connect_unit_encoder(self.unit_encoder, gap)
        self.test_dataset.connect_unit_encoder(self.unit_encoder, gap)
        if hasattr(self.unit_encoder, "connect_datasets"):
            # for encoders that need to see every split (e.g. to cache per-unit
            # data for the eval recordings too, which train_dataset never covers)
            self.logger.info("Calling unit_encoder.connect_datasets()")
            self.unit_encoder.connect_datasets(
                self.train_dataset, self.val_dataset, self.test_dataset
            )
        elif hasattr(self.unit_encoder, "connect_dataset"):
            self.logger.info("Calling unit_encoder.connnect_dataset()")
            self.unit_encoder.connect_dataset(self.train_dataset)

        # Workers only need IDs, never a bound method holding a CUDA module.
        for dataset in (self.train_dataset, self.val_dataset, self.test_dataset):
            dataset.unit_enc_tokenizer = self.unit_encoder.tokenizer
        for split, coverage in self.unit_encoder.provenance.get("coverage", {}).items():
            if coverage["missing_units"]:
                self.logger.warn(f"{split}: using ZEN zero padding for {coverage['missing_units']} "
                                 f"of {coverage['required_units']} QC-retained units")
        self.add_checkpoint_items(embedding_provenance=self.unit_encoder.provenance,
                                  decoder_protocol=self.protocol)
        self.unit_encoder = self.unit_encoder.to(self.device)

        if self.cfg.unit_encoder_train.enable:
            # only worth saving when it is actually being trained; a frozen
            # pretrained encoder is already reproducible from its ckpt_path
            self.add_checkpoint_items(unit_encoder=self.unit_encoder)
            if ckpt is not None and "unit_encoder_state_dict" in ckpt:
                self.unit_encoder.load_state_dict(ckpt["unit_encoder_state_dict"])
                self.logger.info("Unit encoder: loaded state from checkpoint")

    def _setup_decoder(self, ckpt: dict | None):
        extra_cfg = dict(
            ctx_duration=self.train_dataset.CONTEXT_WINDOW,
            encoder=self.unit_encoder,
            dim_out=1,  # TODO: program
        )

        if ckpt is None:
            self.decoder = instantiate(self.cfg.decoder, **extra_cfg)
        else:
            ckpt_cfg = DictConfig(ckpt["cfg"]["decoder"])
            self.decoder = instantiate(ckpt_cfg, **extra_cfg)

        self.train_dataset.connect_decoder(self.decoder)
        self.val_dataset.connect_decoder(self.decoder)
        self.test_dataset.connect_decoder(self.decoder)
        if hasattr(self.decoder, "connect_dataset"):
            self.logger.info("Calling decoder.connnect_dataset()")
            self.decoder.connect_dataset(self.train_dataset)

        ccf_cfg = self.cfg.get("ccf")
        if bool(ccf_cfg is not None) != bool(getattr(self.decoder, "requires_ccf", False)):
            raise ValueError("CCF decoder and coordinate configuration must be enabled together")
        self.ccf_provenance = None
        if ccf_cfg is not None:
            from src.decoding.ccf import connect_ccf
            self.ccf_provenance = connect_ccf(
                self.decoder, (self.train_dataset, self.val_dataset, self.test_dataset),
                ccf_cfg, self.cfg.artifact_root)
        if ckpt is not None and ckpt.get("ccf_provenance") != self.ccf_provenance:
            raise ValueError("CCF source or policy changed; cannot load decoder checkpoint")
        self.add_checkpoint_items(ccf_provenance=self.ccf_provenance)

        self.decoder = self.decoder.to(self.device)

        if ckpt is not None:
            key = "decoder_state_dict"
            if self.cfg.ckpt.load_ema_in_decoder:
                key = "ema_decoder_state_dict"
            self.decoder.load_state_dict(ckpt[key])
            self.logger.info(f"Decoder: loaded state '{key}' from checkpoint")

        self.add_checkpoint_items(decoder=self.decoder)
        self.logger.info(f"Decoder {self.decoder.__class__}")

    def _setup_optimizer(self, ckpt: dict | None):
        from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR

        decay = []
        no_decay = []

        def update_params(module: torch.nn.Module):
            for name, p in module.named_parameters():
                skip_wd = "norm" in name or "bias" in name or len(p.shape) == 1
                if skip_wd:
                    no_decay.append(p)
                else:
                    decay.append(p)

        update_params(self.decoder)
        if self.cfg.unit_encoder_train.enable:
            update_params(self.unit_encoder)

        params = [
            {"params": decay, "weight_decay": self.cfg.wd},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        self.optimizer = torch.optim.AdamW(params, lr=self.cfg.lr.peak)

        steps_per_epoch = self.optimizer_steps_per_epoch
        warmup_steps = self.cfg.lr.rise * steps_per_epoch
        total_steps = steps_per_epoch * self.cfg.num_epochs
        if warmup_steps:
            s1 = LinearLR(self.optimizer, start_factor=self.cfg.lr.min_factor,
                          total_iters=warmup_steps)
        s2 = CosineAnnealingLR(
            self.optimizer, T_max=total_steps - warmup_steps,
            eta_min=self.cfg.lr.peak * self.cfg.lr.min_factor,
        )
        if warmup_steps:
            self.lr_scheduler = SequentialLR(self.optimizer, schedulers=[s1, s2],
                                             milestones=[warmup_steps])
        else:
            self.lr_scheduler = s2

        if ckpt is not None:
            if self.cfg.ckpt.resume:
                self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                self.lr_scheduler.load_state_dict(ckpt["lr_scheduler_state_dict"])
                self.logger.info("Optimizer & Scheduler: loaded state from checkpoint")
            else:
                self.logger.info(
                    "Optim & Scheduler: ckpt not loaded due to ckpt.resume=false"
                )

        # both optim and scheduler states needed for resuming
        self.add_checkpoint_items(
            optimizer=self.optimizer,
            lr_scheduler=self.lr_scheduler,
        )

        self.logger.info(f"Optimizer: {self.optimizer.__class__}")
        self.logger.info(f"Num params: {tfoo.module.count_parameters(self.decoder):,}")
        self.logger.info(
            f"Num trainable params: "
            f"{tfoo.module.count_parameters(self.decoder, 'trainable'):,}"
        )
        self.logger.info(f"LR Scheduler: {self.lr_scheduler}")
