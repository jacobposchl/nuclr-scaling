# Ported from the lab ZEN implementation; see docs/ZEN_DECODING.md.
from typing import Literal
from pathlib import Path
from itertools import batched, islice
import json
import math
import shutil
import time

from omegaconf import OmegaConf
from src.decoding.protocol import decoder_protocol

from hydra.utils import instantiate
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.multiprocessing as mp
from torch.utils.data import DataLoader
from torch import Tensor

from src.metrics.metrics import METRIC_DICT
from src.utils.stitcher import BehaviorStitcher
from src.samplers import DistributedSamplerWrapper
from src.samplers.trial_sampler import TrialSampler
from src.utils.util import (
    Precision,
    move_to_device,
)
from src.trainers.base import Trainer
from src.trainers.gradient_accumulation import pretraining_batch_settings
from src.datasets.behavior_wrapper import BehaviorDatasetWrapper
from src.decoding.behavior_wrapper import ZenBehaviorDatasetWrapper

# using hydra's instantiate as it allows instantiation from classmethods
# from src.utils.util import instantiate
from src.metrics import affine_match


class ZeroshotBehaviorTrainer(Trainer):
    optimizer: torch.optim.Optimizer
    lr_scheduler: torch.optim.lr_scheduler.LRScheduler
    # wraps the train/val/test datasets; subclasses can swap it (e.g. SPINT)
    dataset_wrapper_cls: type[BehaviorDatasetWrapper] = ZenBehaviorDatasetWrapper

    def setup(self, ckpt: dict | None):
        # The first port deliberately supports one GPU. Do not silently use the
        # reference evaluator's distributed concatenation with empty local shards.
        if self.world_size != 1:
            raise ValueError("ZEN currently requires one visible GPU")
        self.micro_batch_size, self.accumulation_steps = pretraining_batch_settings(self.cfg, self.world_size)
        if self.cfg.get("zen_reference_behavior", False):
            if self.accumulation_steps != 1:
                raise ValueError("Reference ZEN behavior requires direct batches, without accumulation")
            if (self.cfg.dataset.get("reward_protocol") != "change_aligned"
                    or float(self.cfg.dataset.get("context_window", 0)) != .8):
                raise ValueError("Reference ZEN behavior requires the 0.8s change-aligned reward protocol")
        if self.cfg.finetune_rid is not None:
            raise ValueError("Use the fixed ZEN split; finetuning is a separate protocol")
        if self.cfg.unit_encoder_train.enable:
            raise ValueError("This comparison requires frozen unit embeddings")
        if self.cfg.dataset.get("split_pretrain_across_trials", False):
            raise ValueError("ZEN uses disjoint recording splits, not pretrain trial splits")
        if "zen_runtime" in self.cfg:
            from src.decoding.zen_runtime import resolve_runtime
            self.cfg.zen_runtime = resolve_runtime(self.cfg, ckpt)
            self.logger.info(f"ZEN runtime: {self.cfg.zen_runtime}")
        if not 0 <= self.cfg.lr.rise < self.cfg.num_epochs:
            raise ValueError("lr.rise must be >= 0 and less than num_epochs")
        self.protocol = decoder_protocol(self.cfg)
        if ckpt is not None and self.cfg.ckpt.resume:
            if ckpt.get("decoder_protocol") != self.protocol:
                raise ValueError("Decoder data root or split protocol changed on resume")
            previous_cfg = OmegaConf.to_container(OmegaConf.create(ckpt["cfg"]), resolve=True)
            current_cfg = OmegaConf.to_container(self.cfg, resolve=True)
            for key in ("dataset", "unit_encoder", "decoder", "data_root", "seed", "batch_size", "lr", "num_epochs"):
                old = previous_cfg[key]
                new = current_cfg[key]
                if old != new:
                    raise ValueError(f"Cannot change {key} while resuming a decoder run")
            if previous_cfg.get("ccf") != current_cfg.get("ccf"):
                raise ValueError("Cannot change CCF configuration while resuming a decoder run")
            if previous_cfg.get("micro_batch_size") != current_cfg.get("micro_batch_size"):
                raise ValueError("Cannot change micro_batch_size while resuming a decoder run")
            for key in ("zen_reference_behavior", "num_workers", "persistent_workers"):
                if previous_cfg.get(key, False) != current_cfg.get(key, False):
                    raise ValueError(f"Cannot change {key} while resuming a decoder run")
        self._early_stopping_dict = dict(ckpt.get("early_stopping", {})) if ckpt is not None and self.cfg.ckpt.resume else {}
        if not self._early_stopping_dict:
            self._early_stopping_dict.update(best_val_metric=float("-inf"), best_test_metric=float("nan"), best_epoch=-1)
        self.add_checkpoint_items(early_stopping=self._early_stopping_dict)
        self.precision = Precision(self.cfg.precision)
        self.setup_train_loader()
        self.setup_val_loader()
        self.setup_test_loader()

    def train(self):
        # Save after evaluation so resumption restores the selected epoch and
        # patience counter. The pretraining trainer's lifecycle is untouched.
        if self.cfg.get("eval_only", False):
            if self.cfg.ckpt.load_from is None or not self.cfg.ckpt.resume:
                raise ValueError("eval_only requires a checkpoint and ckpt.resume=true")
            self.epoch -= 1  # _load_ckpt advances to the next training epoch.
            self.set_model_mode("eval")
            result = {"checkpoint": self.cfg.ckpt.load_from, "epoch": self.epoch + 1,
                      "uses_ema": self.cfg.model_ema.enable,
                      "dropout_enabled": bool(self.cfg.model_ema.enable
                                              and self.cfg.get("zen_reference_behavior", False))}
            for split in ("val", "test"):
                if split == "test" and not self.cfg.test.enable:
                    continue
                primary, metrics = self.inference_epoch(getattr(self, f"{split}_loader"), split)
                result[split] = {"primary": primary, "metrics": metrics}
            (self.result_dir / "evaluation.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
            self.push_logs()
            if self.cfg.get("artifact_root") is not None:
                self._publish_results(evaluation_only=True)
            self.logger.finish()
            return result
        if self.cfg.get("zen_runtime") == "optimized" and self.epoch < self.cfg.num_epochs:
            from src.decoding.zen_runtime import optimized_fit
            with optimized_fit(self):
                return self._fit()
        return self._fit()

    def _fit(self):
        if self.cfg.val.first:
            self.val_epoch()
        end_epoch = self.cfg.num_epochs
        limit = self.cfg.get("stop_after_epochs")
        if limit is not None:
            if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
                raise ValueError("stop_after_epochs must be a positive integer or null")
            end_epoch = min(end_epoch, self.epoch + limit)
        start_epoch = self.epoch
        for epoch in range(start_epoch, end_epoch):
            self.epoch = epoch
            self.logger.info(f"Decoder epoch {epoch + 1}/{self.cfg.num_epochs}")
            started = time.perf_counter()
            self.train_epoch()
            if self.cfg.get("zen_runtime") == "optimized" and epoch + 1 < end_epoch:
                # Start the next shuffled epoch during validation. Early stopping
                # can discard the pending iterator without applying any updates.
                self.train_loader.prefetch(epoch + 1)
            trained = time.perf_counter()
            stop = False
            if epoch % self.cfg.val.every_n_epochs == 0 or epoch == end_epoch - 1:
                stop = self.val_epoch()
            evaluated = time.perf_counter()
            self._save_checkpoint()
            self._save_last_checkpoint()
            if self.rank == 0:
                timing = {"epoch": epoch + 1, "train_seconds": trained - started,
                          "evaluation_seconds": evaluated - trained,
                          "checkpoint_seconds": time.perf_counter() - evaluated,
                          "total_seconds": time.perf_counter() - started}
                (self.result_dir / f"timing_epoch_{epoch + 1:03d}.json").write_text(json.dumps(timing, indent=2) + "\n")
                self.logger.info(f"Epoch timing: {timing}")
            if stop:
                self.logger.info(f"Early stopping after epoch {epoch + 1}")
                break
        if self.cfg.get("zen_runtime") == "optimized" and start_epoch < end_epoch:
            self.val_loader.verify_cache()
            self.test_loader.verify_cache()
        if self.cfg.get("artifact_root") is not None:
            self._publish_results()
        self.logger.finish()
        return dict(self._early_stopping_dict)

    def _publish_results(self, evaluation_only=False):
        """Retain completed decoder scores with their exact embedding input."""
        if self.rank != 0:
            return
        from src.artifacts.store import ArtifactStore, file_digest, write_json

        store = ArtifactStore(self.cfg.get("artifact_root", "artifacts"))
        files = {str(path.relative_to(self.result_dir)): file_digest(path)
                 for path in sorted(self.result_dir.rglob("*")) if path.is_file()}
        embedding = self.unit_encoder.provenance
        parents = ([{"kind": "collections", "id": embedding["collection_id"]}]
                   if embedding.get("collection_id") else [])
        recipe = {"operation": "zen_decoder_evaluation" if evaluation_only else "zen_decoder_training",
                  "run_id": self.logger.run_id, "completed_epochs": self.epoch + 1,
                  "task": self.cfg.task, "embedding": embedding, "files": files}
        with store.build("analyses", recipe, label=f"ZEN {self.cfg.task} decoder results",
                         parents=parents) as (stage, artifact_id):
            if stage is not None:
                for relative in files:
                    target = stage / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(self.result_dir / relative, target)
        write_json(Path(self.cfg.output_dir) / "published_results.json",
                   {"kind": "analyses", "id": artifact_id,
                    "path": str(store.path("analyses", artifact_id)),
                    "run_id": self.logger.run_id})

    def _setup_ckpt(self):
        super()._setup_ckpt()
        if self.rank == 0:
            self.result_dir = Path(self.cfg.results_dir) / self.logger.run_id
            self.result_dir.mkdir(parents=True, exist_ok=True)
            OmegaConf.save(self.cfg, self.result_dir / "config.yaml", resolve=True)
            (self.result_dir / "protocol.json").write_text(json.dumps(self.protocol, indent=2) + "\n")
            (self.result_dir / "embeddings.json").write_text(json.dumps(self.unit_encoder.provenance, indent=2) + "\n")
            if getattr(self, "ccf_provenance", None) is not None:
                (self.result_dir / "ccf.json").write_text(json.dumps(self.ccf_provenance, indent=2) + "\n")
            (self.result_dir / "checkpoints.json").write_text(json.dumps({
                "directory": str(self.ckpt_dir) if self.ckpt_dir is not None else None,
                "catalog": str(Path(self.cfg.get("artifact_root", "artifacts")) / "catalog/checkpoints.json"),
                "selection": "best.pt is selected by mean validation metric; use ema_decoder_state_dict when EMA is enabled",
            }, indent=2) + "\n")

    def forward(self, X, Y) -> Tensor | tuple[Tensor, Tensor]:
        """
        Return:
            A single tensor if it's just the predictions
            A tuple of 2 tensors: (prediction, extra_loss) if you want to include an extra loss term
        """
        raise NotImplementedError()

    def set_model_mode(self, mode: Literal["train", "eval"]):
        raise NotImplementedError()

    def grad_clip(self):
        return

    def train_epoch(self):
        self.set_model_mode("train")
        self.train_loader.sampler.set_epoch(self.epoch)  # type: ignore

        completed_batches = 0
        started = time.perf_counter()
        cadence = self.cfg.get("progress_every_n_batches", 10)
        if not isinstance(cadence, int) or cadence <= 0:
            raise ValueError("progress_every_n_batches must be a positive integer")
        # Drop the same incomplete effective batch as a direct large-batch loader.
        micro_batches = islice(self.logger.get_pbar(self.train_loader, "Train"),
                               self.optimizer_steps_per_epoch * self.accumulation_steps)
        for group_index, batches in enumerate(batched(micro_batches, self.accumulation_steps), 1):
            loss = self.train_batch(batches)
            if loss is None:
                continue
            self.logger.log("train/loss", loss, pbar=True)
            self.log_lr()
            self.log_grad_stats()
            self.push_logs()

            self.train_step += 1
            completed_batches += 1
            if self.rank == 0 and (completed_batches == 1 or completed_batches % cadence == 0):
                progress = {"phase": "train", "epoch": self.epoch + 1,
                            "completed_batches": completed_batches,
                            "total_batches": self.optimizer_steps_per_epoch,
                            "micro_batches": group_index * self.accumulation_steps,
                            "effective_batch_size": self.cfg.batch_size,
                            "elapsed_seconds": time.perf_counter() - started,
                            "loss": loss}
                temporary = self.result_dir / "progress.tmp"
                temporary.write_text(json.dumps(progress, indent=2) + "\n")
                temporary.replace(self.result_dir / "progress.json")
                self.logger.info(f"Train progress: {progress}")
        if not completed_batches:
            raise ValueError("No valid training samples survived the context/QC filters")

    @torch.no_grad()
    def val_epoch(self):
        if self.cfg.debug == "train":
            return

        self.set_model_mode("eval")
        prim_val_metric, val_metrics = self.inference_epoch(self.val_loader, "val")
        if self.cfg.test.enable:
            prim_test_metric, test_metrics = self.inference_epoch(
                self.test_loader, "test"
            )
        else:
            prim_test_metric = float("nan")
            test_metrics = {}
        self.push_logs()

        metrics = val_metrics | test_metrics
        early_stop = self.should_early_stop(prim_val_metric, prim_test_metric, metrics)
        return early_stop

    def should_early_stop(self, val_metric: float, test_metric: float, others=None) -> bool:
        if not math.isfinite(val_metric):
            raise ValueError("Nonfinite mean validation metric; refusing checkpoint selection")
        if val_metric >= self._early_stopping_dict["best_val_metric"]:
            self._early_stopping_dict.update(
                best_val_metric=val_metric, best_test_metric=test_metric,
                best_epoch=self.epoch, **(others or {}),
            )
            self._save_best_checkpoint()
            if self.rank == 0:
                # Epoch labels in local artifacts are one-based, matching files.
                result = {**self._early_stopping_dict, "best_epoch_1based": self.epoch + 1}
                result = {key: value if not isinstance(value, float) or math.isfinite(value) else None
                          for key, value in result.items()}
                (self.result_dir / "best.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        self.logger.log_dict({f"early_stop/{k}": v for k, v in self._early_stopping_dict.items()})
        self.push_logs()
        if not self.cfg.early_stopping.enable or self.cfg.early_stopping.patience is None:
            return False
        minimum = self.cfg.early_stopping.min_epochs
        if minimum is not None and self.epoch < minimum:
            return False
        return self.epoch >= self._early_stopping_dict["best_epoch"] + self.cfg.early_stopping.patience

    @torch.no_grad()
    def inference_epoch(
        self, loader, name: str, plot_every: int | None = 1
    ) -> tuple[float, dict]:
        """
        Args:
            loader: the dataloader
            name: name used as a prefix for logging
            plot_every: save every n-th recording's predictions locally
        Returns:
            the main metric
        """

        plot_every = self.cfg.get("plot_every", None)
        started = time.perf_counter()
        intervals = loader.dataset.get_sampling_intervals()
        stitchers = {rid: BehaviorStitcher() for rid, domain in intervals.items() if len(domain)}
        if not stitchers:
            raise ValueError(f"No eligible behavior intervals for {name}")

        for batch in self.logger.get_pbar(loader, name):
            if batch is None:
                continue
            X, Y = batch
            X: dict = move_to_device(X, self.device)
            Y: dict = move_to_device(Y, self.device)

            with torch.autocast(device_type="cuda", dtype=self.precision.dtype):
                res = self.forward(X, Y)
                pred, _extra_loss = (res, None) if isinstance(res, Tensor) else res

                start_ptr = 0
                for i, rid in enumerate(Y["session_id"]):
                    end_ptr = start_ptr + Y["seqlen"][i]
                    stitchers[rid].update(
                        preds=pred[start_ptr:end_ptr],
                        targets=Y["values"][start_ptr:end_ptr],
                        timestamps=Y["ts"][start_ptr:end_ptr] + Y["absolute_time"][i],
                    )
                    start_ptr = end_ptr

        plt.close()

        self.barrier()

        metric_names = loader.dataset.metric_names
        primary_metric_name = metric_names[0]

        # Aggregate and log
        dicts = {x: {} for x in metric_names}
        rids = sorted(list(stitchers.keys()))
        for i, rid in enumerate(rids):
            stitcher = stitchers[rid]
            if not stitcher.pred_cache:
                raise ValueError(f"No valid predictions for {name} recording {rid}")
            pred, target = stitcher.compute()
            if not self.cfg.get("zen_reference_behavior", False):
                pred, target = pred.float(), target.float()
            pred_matched = affine_match(pred, target)

            for metric_name in metric_names:
                metric_fn = METRIC_DICT[metric_name]
                value = metric_fn(pred, target).item()
                if not math.isfinite(value):
                    raise ValueError(f"Nonfinite {metric_name} for {name} recording {rid}")
                dicts[metric_name][rid] = value

            if self.rank == 0 and plot_every is not None:
                if i % plot_every == 0:
                    fig, ax = plt.subplots(figsize=(5, 4))
                    ax.plot(target[50 * 0 : 50 * 5].cpu().float())
                    ax.plot(pred[50 * 0 : 50 * 5].cpu().float())
                    self.logger.save_figure(f"{name}_plots/{rid}", fig, self.train_step)
                    plt.close()

                    fig, ax = plt.subplots(figsize=(5, 4))
                    ax.plot(target[50 * 0 : 50 * 5].cpu().float())
                    ax.plot(pred_matched[50 * 0 : 50 * 5].cpu().float())
                    self.logger.save_figure(f"{name}_matched_plots/{rid}", fig, self.train_step)
                    plt.close()

        means = {
            f"{name}/avg_{metric}": np.array(list(dicts[metric].values())).mean()
            for metric in dicts.keys()
        }
        medians = {
            f"{name}/median_{metric}": np.median(np.array(list(dicts[metric].values())))
            for metric in dicts.keys()
        }
        full = {
            f"{name}_all_sess/{mname}/{rid}": v
            for mname in dicts.keys()
            for rid, v in dicts[mname].items()
        }
        self.logger.log_dict(means)
        self.logger.log_dict(medians)
        self.logger.log_dict(full)

        if self.rank == 0:
            result = {"epoch": self.epoch + 1, "split": name, "per_recording": dicts,
                      "means": means, "medians": medians,
                      "elapsed_seconds": time.perf_counter() - started,
                      "excluded_recordings_without_behavior_intervals": sorted(
                          set(loader.dataset.recording_ids) - stitchers.keys())}
            (self.result_dir / f"{name}_epoch_{self.epoch + 1:03d}.json").write_text(
                json.dumps(result, indent=2, allow_nan=False) + "\n")

        all_metrics = means | medians
        return all_metrics[f"{name}/avg_{primary_metric_name}"], all_metrics

    def setup_train_loader(self):
        regime = "pretrain"
        recording_ids = None
        if self.cfg.finetune_rid is not None:
            regime = "eval"
            recording_ids = [self.cfg.finetune_rid]

        base_ds = instantiate(
            self.cfg.dataset,
            root=self.cfg.data_root,
            regime=regime,
            recording_ids=recording_ids,
            split="train",
            transform=instantiate(self.cfg.train_transform),
        )
        ds = self.dataset_wrapper_cls(base_ds, allow_none_sample=True)

        sampler = DistributedSamplerWrapper(
            sampler=TrialSampler(
                sampling_intervals=ds.get_sampling_intervals(),
                seed=self.cfg.seed,
                shuffle=True,
            ),
            drop_last=True,
        )
        sampler.set_epoch(self.epoch)

        multi_wrkrs = self.cfg.num_workers > 0
        loader = DataLoader(
            dataset=ds,
            sampler=sampler,
            collate_fn=ds.collate_fn,
            batch_size=self.micro_batch_size,
            num_workers=self.cfg.num_workers,
            multiprocessing_context=mp.get_context("fork") if multi_wrkrs else None,
            persistent_workers=multi_wrkrs and self.cfg.persistent_workers,
            pin_memory=self.cfg.pin_memory,
            drop_last=True,
        )

        self.optimizer_steps_per_epoch = len(loader) // self.accumulation_steps
        self.logger.info(
            f"Train: {len(ds.recording_ids)} sessions"
            f", {len(ds.get_unit_ids())} units"
            f", {self.optimizer_steps_per_epoch} optimizer steps/epoch"
            f", effective batch {self.cfg.batch_size} = {self.micro_batch_size} x {self.accumulation_steps}"
        )

        if not self.optimizer_steps_per_epoch:
            raise ValueError("No full training batches; reduce batch_size or inspect behavior intervals")
        self.train_dataset = ds
        self.train_loader = loader

    def setup_val_loader(self):
        regime = "pretrain"
        recording_ids = None
        if self.cfg.finetune_rid is not None:
            regime = "eval"
            recording_ids = [self.cfg.finetune_rid]

        base_ds = instantiate(
            self.cfg.dataset,
            root=self.cfg.data_root,
            regime=regime,
            recording_ids=recording_ids,
            split="val",
            transform=instantiate(self.cfg.eval_transform),
        )
        ds = self.dataset_wrapper_cls(base_ds, allow_none_sample=True)

        sampler = DistributedSamplerWrapper(TrialSampler(ds.get_sampling_intervals()))

        multi_wrkrs = self.cfg.num_workers > 0
        loader = DataLoader(
            dataset=ds,
            sampler=sampler,
            collate_fn=ds.collate_fn,
            batch_size=self.micro_batch_size,
            num_workers=self.cfg.num_workers,
            multiprocessing_context=mp.get_context("fork") if multi_wrkrs else None,
            persistent_workers=multi_wrkrs and self.cfg.persistent_workers,
            pin_memory=self.cfg.pin_memory,
            drop_last=False,
        )

        self.logger.info(
            f"Val: {len(ds.recording_ids)} sessions"
            f", {len(ds.get_unit_ids())} units"
            f", {len(loader)} batches/epoch"
        )

        self.val_dataset = ds
        self.val_loader = loader

    def setup_test_loader(self):
        recording_ids = None
        if self.cfg.finetune_rid is not None:
            recording_ids = [self.cfg.finetune_rid]

        base_ds = instantiate(
            self.cfg.dataset,
            root=self.cfg.data_root,
            regime="eval",
            recording_ids=recording_ids,
            split="test",
            transform=instantiate(self.cfg.eval_transform),
        )
        ds = self.dataset_wrapper_cls(base_ds)
        sampler = DistributedSamplerWrapper(TrialSampler(ds.get_sampling_intervals()))

        multi_wrkrs = self.cfg.num_workers > 0
        loader = DataLoader(
            dataset=ds,
            sampler=sampler,
            collate_fn=ds.collate_fn,
            batch_size=self.micro_batch_size,
            num_workers=self.cfg.num_workers,
            multiprocessing_context=mp.get_context("fork") if multi_wrkrs else None,
            persistent_workers=multi_wrkrs and self.cfg.persistent_workers,
            pin_memory=self.cfg.pin_memory,
            drop_last=False,
        )

        self.logger.info(
            f"Test: {len(ds.recording_ids)} sessions"
            f", {len(ds.get_unit_ids())} units"
            f", {len(loader)} batches/epoch"
        )

        self.test_dataset = ds
        self.test_loader = loader
