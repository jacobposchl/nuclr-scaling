import os
import subprocess
from abc import ABC, abstractmethod
from copy import deepcopy
from pathlib import Path

import torch
import torch.distributed as dist
from omegaconf import DictConfig, OmegaConf
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm

from src.utils.checkpoint import save_ckpt
from src.utils.logger import EPOCH_PBAR_FMT, Logger
from src.utils.util import Precision, expand_path, rank_zero_only, seed_everything
from src.artifacts.store import ArtifactStore, file_digest
from src.artifacts.lifecycle import atomic_json

import torchfoo as tfoo


class Trainer(ABC):
    def __init__(self, cfg: DictConfig):
        seed_everything(cfg.seed)

        self.cfg = cfg
        self.precision = Precision(cfg.precision)
        self.rank = tfoo.dist.get_rank()
        self.world_size = tfoo.dist.get_world_size()
        self.is_distributed = dist.is_initialized()
        self.device = torch.device(self.rank)
        self.train_step = 0
        self.epoch = 0
        self.to_ckpt = {}

        if self.cfg.debug is not None:
            self.cfg.ckpt.enable = False

        if self.cfg.debug == "tokenizer":
            self.cfg.num_workers = 0

        self._setup_logger()
        self.logger.save_config(self.cfg)

        self.logger.info(f"data_root = {self.cfg.data_root}")
        self.logger.info(f"ckpt.dir = {self.cfg.ckpt.dir}")

        ckpt = self._load_ckpt()
        self.setup(ckpt)
        self._setup_ckpt()
        # Dataset setup adds the actual cohort and QC provenance to the config.
        self.logger.save_config(self.cfg)

    def train(self):
        if self.cfg.val.first:
            self.val_epoch()

        epoch_pbar = tqdm(
            range(self.epoch, self.cfg.num_epochs),
            initial=self.epoch,
            total=self.cfg.num_epochs,
            bar_format=EPOCH_PBAR_FMT,
            dynamic_ncols=True,
            disable=(self.rank != 0) or self.cfg.get("disable_pbar", False),
        )
        self.logger.set_epoch_pbar(epoch_pbar)

        for epoch in epoch_pbar:
            self.epoch = epoch
            self.barrier()
            self.train_epoch()
            self._save_checkpoint()
            self._save_last_checkpoint()

            user_asked_for_val = self.epoch % self.cfg.val.every_n_epochs == 0
            last_epoch = self.epoch == self.cfg.num_epochs - 1
            if user_asked_for_val or last_epoch:
                early_stop = self.val_epoch()

                if early_stop:
                    self.logger.info(f"Early stopping at the end of epoch {self.epoch}")
                    break

        return self.__dict__.get("return_value", None)

    @abstractmethod
    def train_epoch(self):
        """
        Perform a training epoch.
        """
        ...

    @abstractmethod
    def val_epoch(self):
        """
        Perform a validation epoch. This method is called every `val.every_n_epochs` epochs or at the end of training.

        Returns:
            early_stop : bool, True if early stopping should be triggered, False (or falsey) otherwise.
        """
        ...

    @abstractmethod
    def setup(self, ckpt: dict | None):
        """Set up the trainer.

        This method is called after setting up distributed, loading the checkpoint, and setting up logging.

        Args:
            ckpt: The checkpoint dictionary, if any.
        """
        ...

    def _setup_logger(self):
        self.logger = Logger(
            self.rank, disable_pbar=self.cfg.get("disable_pbar", False)
        )
        self.logger.init_wandb(self.cfg)
        self.logger.info(f"Run ID: {self.logger.run_id}")
        if self.cfg.wandb.mode != "online":
            self.logger.warn(f"W&B mode: {self.cfg.wandb.mode}")

    @rank_zero_only
    def add_checkpoint_items(self, **kwargs):
        """
        Add items to the checkpoint dictionary.

        Args:
            kwargs: The items to add to the checkpoint dictionary.
        """
        self.to_ckpt.update(kwargs)

    @rank_zero_only
    def _setup_ckpt(self):
        if not self.cfg.ckpt.enable:
            self.logger.warn("Checkpointing disabled")
            self.ckpt_dir = None
            return

        # Create checkpoint directory
        self.ckpt_dir = (expand_path(self.cfg.ckpt.dir) / self.logger.run_id).resolve()
        self.ckpt_dir.mkdir(exist_ok=True, parents=True)
        self.logger.info(f"Checkpoint directory: {self.ckpt_dir}")

        # A copied source tree need not have a Git checkout to save checkpoints.
        try:
            diff = subprocess.check_output(["git", "diff", "HEAD"], stderr=subprocess.DEVNULL)
            commit_id = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
            ).decode("utf-8").strip()
        except (OSError, subprocess.CalledProcessError):
            self.logger.warn("Git metadata unavailable; checkpoints will still be saved")
        else:
            diff_path = self.ckpt_dir / "diff.patch"
            diff_path.write_bytes(diff)
            (self.ckpt_dir / "commit_id.txt").write_text(commit_id)

        # Tell user what will be checkpointed
        if len(self.to_ckpt) > 0:
            self.logger.info(f"Checkpoints will track: {list(self.to_ckpt.keys())}")
        else:
            self.logger.warn(f"No items specified for checkpointing")

    @rank_zero_only
    def _save_checkpoint(self):
        if self.ckpt_dir is None:
            return

        every_n_epochs = self.cfg.ckpt.every_n_epochs
        if every_n_epochs is None:
            return
        if not isinstance(every_n_epochs, int) or every_n_epochs < 1:
            raise ValueError("ckpt.every_n_epochs must be a positive integer or null")
        if (self.epoch + 1) % every_n_epochs != 0:
            return

        checkpoint_path = self.ckpt_dir / f"epoch_{self.epoch + 1}.pt"
        self.last_ckpt_path = save_ckpt(
            filepath=checkpoint_path,
            train_step=self.train_step,
            epoch=self.epoch,
            run_id=self.logger.run_id,
            cfg=self.cfg,
            **self.to_ckpt,
        )
        # Publication requires an actual completed payload, not just a save
        # request (for example when a caller substitutes a dry-run writer).
        if checkpoint_path.is_file():
            self.last_ckpt_path = self._publish_retained_checkpoint(
                checkpoint_path, role="epoch", remove_source=True)

    @rank_zero_only
    def _save_last_checkpoint(self):
        if self.ckpt_dir is None:
            return
        if not self.cfg.ckpt.get("save_last", True):
            return

        self.last_ckpt_path = save_ckpt(
            filepath=self.ckpt_dir / "last.pt",
            train_step=self.train_step,
            epoch=self.epoch,
            run_id=self.logger.run_id,
            cfg=self.cfg,
            **self.to_ckpt,
        )

    @rank_zero_only
    def _save_best_checkpoint(self):
        if self.ckpt_dir is None:
            return

        self.best_ckpt_path = save_ckpt(
            filepath=self.ckpt_dir / f"best.pt",
            train_step=self.train_step,
            epoch=self.epoch,
            run_id=self.logger.run_id,
            cfg=self.cfg,
            **self.to_ckpt,
        )
        # best.pt is a mutable selection used by the decoder's local evaluation
        # workflow. Publish an immutable copy each time that selection improves.
        if self.cfg.ckpt.get("publish_best", True):
            self._publish_retained_checkpoint(self.best_ckpt_path, role="best", remove_source=False)

    def _publish_retained_checkpoint(self, path, role, remove_source):
        store = ArtifactStore(self.cfg.get("artifact_root", "artifacts"))
        config = OmegaConf.to_container(self.cfg, resolve=True)
        run = self.logger.wandb_run
        is_decoder = "unit_encoder" in self.cfg and "decoder" in self.cfg
        model = "zen" if is_decoder else "nuclr"
        family = ("ZEN" if is_decoder else "NuCLR-RD"
                  if config.get("model", {}).get("rate_separation") else "NuCLR")
        provenance = {
            "run_id": self.logger.run_id, "model": model,
            "family": config.get("artifact_family") or family,
            "run_directory": str(Path(self.cfg.get("output_dir", self.ckpt_dir.parent)).resolve()),
            "completed_epochs": self.epoch + 1, "train_step": self.train_step,
            "checkpoint_role": role, "dataset": config.get("dataset"),
            "config": config,
            "wandb": {"entity": getattr(run, "entity", None),
                      "project": getattr(run, "project", None),
                      "run_id": getattr(run, "id", None), "url": getattr(run, "url", None)},
        }
        embedding = getattr(getattr(self, "unit_encoder", None), "provenance", None)
        parents = []
        input_checkpoint = getattr(self, "input_checkpoint", None)
        if input_checkpoint:
            provenance["input_checkpoint"] = input_checkpoint
            parents.append({"kind": "checkpoints", "id": input_checkpoint["artifact_id"]})
        if embedding:
            provenance["embedding"] = embedding
            if embedding.get("collection_id"):
                parents.append({"kind": "collections", "id": embedding["collection_id"]})
        if parents:
            provenance["parents"] = parents
        files = [self.ckpt_dir / name for name in ("commit_id.txt", "diff.patch")]
        provenance["code"] = {path.name: file_digest(path) for path in files if path.is_file()}

        def record_publication(artifact_id, payload):
            records_path = self.ckpt_dir / "checkpoint_artifacts.json"
            import json
            records = (json.loads(records_path.read_text()) if records_path.exists()
                       else {"schema_version": 1, "run_id": self.logger.run_id, "checkpoints": {}})
            if (records.get("schema_version") != 1 or records.get("run_id") != self.logger.run_id
                    or not isinstance(records.get("checkpoints"), dict)):
                raise ValueError("Checkpoint receipt belongs to a different training run")
            record = {
                "artifact_id": artifact_id, "path": str(payload), "epoch": self.epoch + 1,
                "train_step": self.train_step, "role": role,
            }
            records["checkpoints"][f"{role}:{self.epoch + 1}"] = record
            atomic_json(records_path, records)
            self.last_published_checkpoint = record

        # If the receipt fails, preserve the working name so a retry is safe.
        artifact_id = store.publish_checkpoint(
            path, provenance, label=f"{model} {self.logger.run_id} epoch {self.epoch + 1} ({role})",
            remove_source=remove_source, provenance_files=files,
            before_retire=record_publication)
        payload = store.checkpoint_path(artifact_id, verify=False)
        if not remove_source:
            record_publication(artifact_id, payload)
        self.logger.info(f"Published checkpoint {artifact_id}: {payload}")
        return payload

    def _load_ckpt(self) -> dict | None:
        self.input_checkpoint = None
        if self.cfg.ckpt.load_from is None:
            return

        if self.cfg.ckpt.get("model_only", False) and self.cfg.ckpt.resume:
            raise ValueError("Use ckpt.resume=false when ckpt.model_only=true")

        store = ArtifactStore(self.cfg.get("artifact_root", "artifacts"))
        requested_path = str(self.cfg.ckpt.load_from)
        source_request = expand_path(self.cfg.ckpt.load_from)
        ckpt_path = store.resolve_path(source_request)
        if not ckpt_path.exists():
            # try this other path
            source_request = expand_path(self.cfg.ckpt.dir) / self.cfg.ckpt.load_from
            ckpt_path = store.resolve_path(source_request)
            if not ckpt_path.exists():
                raise ValueError(
                    f"Checkpoint not found at {self.cfg.ckpt.load_from} or {ckpt_path}"
                )
        # Select immutable input bytes before training can overwrite a rolling
        # checkpoint. Only rank zero publishes; every rank loads the same product.
        selection = [None]
        if self.rank == 0:
            try:
                artifact_id = store.checkpoint_id_for_path(source_request)
                if artifact_id is None:
                    artifact_id = store.publish_checkpoint(
                        ckpt_path,
                        {"checkpoint_role": "input_snapshot", "source_path": str(ckpt_path),
                         "provenance_status": "unregistered_training_input"},
                        label=f"Input checkpoint snapshot: {ckpt_path.name}",
                    )
                else:
                    # Legacy registrations may still reference mutable external
                    # storage. Preserve their ID with an independent owned copy.
                    store.materialize_checkpoint(artifact_id, copy_source=True)
                selection[0] = {
                    "artifact_id": artifact_id, "requested_path": requested_path,
                    "resolved_source_path": str(ckpt_path),
                    "path": str(store.checkpoint_path(artifact_id)),
                    "mode": "model_only" if self.cfg.ckpt.get("model_only", False)
                            else "resume" if self.cfg.ckpt.resume else "initialize",
                }
            except Exception as error:
                if not self.is_distributed:
                    raise
                selection[0] = {"error": f"{type(error).__name__}: {error}"}
        if self.is_distributed:
            dist.broadcast_object_list(selection, src=0, device=self.device)
        if "error" in selection[0]:
            raise RuntimeError(f"Could not preserve input checkpoint: {selection[0]['error']}")
        self.input_checkpoint = selection[0]
        ckpt_path = Path(self.input_checkpoint["path"])
        self.cfg.ckpt.load_from = str(ckpt_path)

        self.logger.info(f"Loading checkpoint {ckpt_path}")
        ckpt = torch.load(
            ckpt_path,
            map_location=self.device,
            weights_only=False,
        )

        if self.cfg.ckpt.resume:
            self.epoch = ckpt["epoch"] + 1
            self.train_step = ckpt["train_step"]
            self.logger.info(
                f"Resuming from: epoch = {self.epoch}, train_step = {self.train_step}"
            )

        return ckpt

    def make_ddp(self, module: torch.nn.Module, find_unused_parameters: bool = False):
        if self.is_distributed:
            ret = torch.nn.SyncBatchNorm.convert_sync_batchnorm(module.to(self.rank))
            ret = DDP(
                ret,
                device_ids=[self.rank],
                find_unused_parameters=find_unused_parameters,
            )
            return ret
        else:
            return module

    def barrier(self):
        if self.is_distributed:
            dist.barrier()

    def log_lr(self):
        assert hasattr(self, "optimizer")
        assert isinstance(self.optimizer, torch.optim.Optimizer)
        optim = self.optimizer

        for i, param_group in enumerate(optim.param_groups):
            name = param_group["name"] if "name" in param_group else f"group_{i}"
            self.logger.log(f"lr/{name}", param_group["lr"])

    def log_weight_stats(self):
        if not self.cfg.log_weights:
            return

        for name, module in self.__dict__.items():
            if isinstance(module, torch.nn.Module):
                self.logger.log_dict(
                    {
                        f"{name}_weight_norm/{k}": v.norm()
                        for k, v in module.named_parameters()
                    }
                )
                self.logger.log_dict(
                    {
                        f"{name}_weight_max/{k}": v.max()
                        for k, v in module.named_parameters()
                    }
                )
                self.logger.log_dict(
                    {
                        f"{name}_weight_min/{k}": v.min()
                        for k, v in module.named_parameters()
                    }
                )

    def log_grad_stats(self):
        if not self.cfg.log_grads:
            return

        for name, module in self.__dict__.items():
            if isinstance(module, torch.nn.Module):
                # Individual norms
                param_grad_norms = {
                    f"{name}_grad_norm/{k}": v.grad.norm()
                    for k, v in module.named_parameters()
                    if v.grad is not None
                }
                self.logger.log_dict(param_grad_norms)
                # Total norms
                if param_grad_norms:
                    total_grad_norm = torch.norm(
                        torch.stack(list(param_grad_norms.values()))
                    )
                    self.logger.log(f"{name}_grad_norm/total", total_grad_norm)
                # Max
                self.logger.log_dict(
                    {
                        f"{name}_grad_max/{k}": v.grad.max()
                        for k, v in module.named_parameters()
                        if v.grad is not None
                    }
                )
                # Min
                self.logger.log_dict(
                    {
                        f"{name}_grad_min/{k}": v.grad.min()
                        for k, v in module.named_parameters()
                        if v.grad is not None
                    }
                )

    def push_logs(self):
        self.logger.log("train/epoch", self.epoch)
        self.logger.log("train/step", self.train_step)
        self.logger.push()
