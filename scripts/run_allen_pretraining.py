"""Run or resume a recorded experiment in an allocation or on an authorized local GPU."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import time
from types import MethodType
from uuid import uuid4

from src.nuclr_runtime import configure_nuclr_allocator

if __name__ == "__main__":
    configure_nuclr_allocator()

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from src.artifacts.store import ArtifactStore, implementation_stamp, write_json
from src.artifacts.lifecycle import atomic_json, record_locations, resolve_path
from src.artifacts.checkpoint_discovery import checkpoint_records
from src.utils import instantiate
from src.utils.run_resources import check_free_storage, require_idle_gpu


class EpochDeadline(Exception):
    """Stop between epochs with the just-written rolling checkpoint."""


def preserve_completed_checkpoints(checkpoint, destination, completed_epochs,
                                   artifact_root="artifacts", source_directory=None, run_id=None):
    """Preserve epoch references when resume starts a new working execution."""
    from src.artifacts.store import file_digest
    source = Path(source_directory) if source_directory else Path(checkpoint).parent
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    inherited = []
    pointer_path = destination / 'checkpoint_artifacts.json'
    pointer = (json.loads(pointer_path.read_text()) if pointer_path.exists() else
               {"schema_version": 1, "run_id": run_id, "checkpoints": {}})
    aliases = {}
    for record in checkpoint_records(source, artifact_root, epochs_only=True):
        epoch = record['epoch']
        if epoch > completed_epochs:
            continue
        path = Path(record['path'])
        if not record['artifact_id'] and path.is_relative_to(Path(artifact_root).resolve() / 'checkpoints'):
            record['artifact_id'] = ArtifactStore(artifact_root).checkpoint_id_for_path(
                record['logical_path'], verify=False)
        target = destination / f'epoch_{epoch}.pt'
        existing = resolve_path(target, artifact_root)
        if existing.is_file():
            if not os.path.samefile(path, existing) and file_digest(path) != file_digest(existing):
                raise ValueError(f'Conflicting completed checkpoint: {target}')
        elif record['artifact_id'] or path.is_relative_to(Path(artifact_root).resolve() / 'checkpoints'):
            aliases[str(target.resolve())] = str(path)
        else:
            # Compatibility for unregistered legacy checkpoints outside the store.
            os.link(path, target)
        if record['artifact_id']:
            pointer['checkpoints'][f'epoch:{epoch}'] = dict(
                artifact_id=record['artifact_id'], path=str(path), epoch=epoch, role='epoch')
        inherited.append(str(target))
    if aliases:
        record_locations(aliases, artifact_root)
    if pointer['checkpoints']:
        atomic_json(pointer_path, pointer)
    return inherited


def freeze_data_inputs(cfg, output, artifact_root="artifacts"):
    """Snapshot selections and small sidecars; never copy or edit source HDF5."""
    for key in ("split_manifest", "registry"):
        source = resolve_path(cfg.dataset[key], root=artifact_root)
        destination = output / (key + ".json")
        destination.write_bytes(source.read_bytes())
        cfg.dataset[key] = str(destination)
    registry_path = Path(cfg.dataset.registry)
    registry = json.loads(registry_path.read_text())
    manifest = json.loads(Path(cfg.dataset.split_manifest).read_text())
    source_caches = {key: resolve_path(spec["stimulus_epochs_cache"], root=artifact_root)
                     for key, spec in registry["datasets"].items()
                     if "stimulus_epochs_cache" in spec}
    for entries in manifest["partitions"].values():
        for entry in entries:
            dataset = entry["dataset_id"]
            if dataset not in source_caches:
                continue
            cache = output / "metadata" / dataset
            cache.mkdir(parents=True, exist_ok=True)
            for session in entry["sessions"]:
                name = f"{session}.json"
                (cache / name).write_bytes((source_caches[dataset] / name).read_bytes())
            registry["datasets"][dataset]["stimulus_epochs_cache"] = str(cache)
    write_json(registry_path, registry)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", help="Working directory; defaults to a unique artifacts/.working/pretraining execution")
    parser.add_argument("--artifact-root", default="artifacts", help="Durable artifact store shared by executions")
    parser.add_argument("--config", default="train_nuclr_allen_full")
    parser.add_argument("--publish-epochs", action="store_true",
                        help="Report every retained epoch in the Eden Job artifact manifest")
    parser.add_argument("--resume", help="Path to last.pt; uses the run's saved configuration")
    parser.add_argument("--override", action="append", default=[], help="Hydra config override for a new run; repeat as needed")
    parser.add_argument("--local", action="store_true", help="Use an explicitly authorized local GPU without Slurm")
    parser.add_argument("--require-idle-gpu", action="store_true", help="Refuse to start if the selected GPU is busy")
    parser.add_argument("--min-free-gib", type=float, default=0.,
                        help="Require this much free storage before launch and during training")
    parser.add_argument("--deadline-unix", type=int,
                        help="After saving each epoch, check time for one more plus a cleanup margin")
    args = parser.parse_args()
    if args.publish_epochs and not os.environ.get("EDEN_OUTPUT_DIR"):
        parser.error("--publish-epochs requires EDEN_OUTPUT_DIR")
    if not args.local and not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Requires an existing allocation or explicit --local execution")
    artifact_root = Path(args.artifact_root).expanduser().resolve()
    if args.resume and not args.output:
        parser.error("--resume requires the original --output directory")
    output = (resolve_path(args.output, root=artifact_root) if args.output else
              artifact_root / ".working" / "pretraining" /
              f"{args.config}-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{uuid4().hex[:8]}")
    output = output.resolve()
    saved_output = output
    if (output.is_relative_to(artifact_root.parent)
            and not output.is_relative_to(artifact_root / ".working")):
        if args.resume:
            output = (artifact_root / ".working" / "pretraining" /
                      f"resume-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{uuid4().hex[:8]}")
            print(f"Archived source remains unchanged; resuming in {output}", flush=True)
        else:
            parser.error("--output must be inside <artifact-root>/.working; omit it for an automatic path")
    # Explicit external workspaces remain supported for isolated validation.
    # Repository executions still use .working, and archive resumes get a new one.
    free_gib = check_free_storage(output, args.min_free_gib)
    gpu_check = require_idle_gpu(os.environ.get("CUDA_VISIBLE_DEVICES", "0")) if args.require_idle_gpu else None
    if args.min_free_gib or args.require_idle_gpu:
        print(f"RESOURCE_CHECK free_gib={free_gib:.1f} minimum_gib={args.min_free_gib:g} gpu={gpu_check}", flush=True)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Select exactly one GPU with CUDA_VISIBLE_DEVICES")
    if args.resume and args.override:
        parser.error("Resume uses the saved configuration; overrides are only allowed for a new run")
    torch.cuda.set_device(0)
    output.mkdir(parents=True, exist_ok=bool(args.resume))
    status_path = output / "status.json"
    if args.resume:
        cfg = OmegaConf.load(saved_output / "resolved_config.yaml")
        previous_path = saved_output / "status.json"
        previous_status = json.loads(previous_path.read_text()) if previous_path.exists() else {}
        OmegaConf.update(cfg, "resume_provenance", {
            "entity": cfg.wandb.get("entity"), "project": cfg.wandb.get("project"),
            "run_id": previous_status.get("run_id"), "checkpoint": args.resume,
            "execution_directory": str(saved_output),
        }, force_add=True)
        resolve_path(args.resume, root=artifact_root).resolve(strict=True)
        requested_checkpoint = Path(args.resume).expanduser()
        if not requested_checkpoint.is_absolute():
            requested_checkpoint = artifact_root.parent / requested_checkpoint
        cfg.ckpt.load_from = str(requested_checkpoint.absolute())
        cfg.ckpt.resume = True
        # Keep the run's saved periodic checkpoint cadence when resuming.
        cfg.ckpt.enable = True
        if saved_output != output:
            freeze_data_inputs(cfg, output, artifact_root)
    else:
        with initialize_config_dir(config_dir=str(Path.cwd() / "configs"), version_base="1.2"):
            cfg = compose(config_name=args.config, overrides=args.override)
        if cfg.get("views", {}).get("same_stimulus_datasets"):
            # Use the selected revision's split and repaired VC registry, even
            # when the shared artifact root belongs to another checkout.
            for key in ("registry", "split_manifest"):
                cfg.dataset[key] = str(Path(cfg.dataset[key]).resolve())
        freeze_data_inputs(cfg, output, artifact_root)
    # Legacy frozen configs may not have the shared run-directory field.
    OmegaConf.update(cfg, "output_dir", str(output), force_add=True)
    OmegaConf.update(cfg, "artifact_root", str(artifact_root), force_add=True)
    cfg.wandb.entity = "nuclr-scaling"
    cfg.wandb.project = "pretraining"
    cfg.ckpt.dir = str(output / "checkpoints")
    if args.publish_epochs and (not cfg.ckpt.enable or cfg.ckpt.every_n_epochs != 1
                                or cfg.get("debug") is not None or cfg.get("ot_check_steps")):
        parser.error("--publish-epochs requires a training run retaining every epoch")
    cfg.wandb.dir = str(output / "wandb")
    if cfg.get("save_embs") is not None:
        cfg.save_embs.path = str(output / "embeddings")
    OmegaConf.update(cfg, "disable_pbar", True, force_add=True)
    status = {"state": "starting", "job_id": os.environ.get("SLURM_JOB_ID"),
              "execution": "local" if args.local else "slurm", "gpu": torch.cuda.get_device_name(0),
              "target_epochs": cfg.num_epochs, "batch_size": cfg.batch_size,
              "micro_batch_size": cfg.get("micro_batch_size"),
              "pytorch_allocator": os.environ.get("PYTORCH_ALLOC_CONF"),
              "samples_per_recording": cfg.get("samples_per_recording"),
              "resource_checks": {"minimum_free_gib": args.min_free_gib, "initial_free_gib": free_gib,
                                  "idle_gpu_check": gpu_check},
              "implementation": implementation_stamp(),
              "resume_from": cfg.ckpt.load_from if cfg.ckpt.resume else None}
    def publish(**updates):
        status.update(updates, updated_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
        temporary = output / ".status.tmp"
        write_json(temporary, status)
        os.replace(temporary, status_path)
    def interrupted(signum, frame):
        publish(state="interrupted", signal=signum,
                resume_note="Resume from last_completed_checkpoint; the partial epoch is not checkpointed")
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    publish()
    try:
        if cfg.get("indexed_windows", False):
            os.environ["NUCLR_INDEXED_WINDOWS"] = "1"
        if cfg.get("ot_teacher"):
            from src.artifacts.store import file_digest
            if file_digest(cfg.ot_teacher) != cfg.ot_sha256:
                raise ValueError("OT teacher checksum mismatch")
        trainer = instantiate(cfg.trainer, cfg=cfg)
        if cfg.get("ram_windows", False):
            if trainer.ram_table["sessions"] != 521:
                raise RuntimeError("Unexpected training population for RAM windows")
            publish(ram_table=trainer.ram_table)
        if cfg.get("indexed_windows", False):
            indexed = sum("_window_index" in desc for _, _, desc
                          in trainer.train_dataset.dataset._recordings.values())
            if not indexed:
                raise RuntimeError("No indexed sessions available")
            publish(indexed_sessions=indexed)
        temporal_hooks = []
        tracked = trainer.logger.wandb_run
        receipt = None
        if args.deadline_unix and tracked is not None and os.getenv("EDEN_OUTPUT_DIR"):
            tracked.config.update({"eden_job_id": os.getenv("EDEN_JOB_ID"), "seed": cfg.seed,
                                   "triton_kernels": cfg.get("triton_kernels", "stock")})
            receipt = dict(wandbRunId=tracked.id, wandbSync="pending")
            if tracked.url:
                receipt["wandbUrl"] = tracked.url
            else:
                receipt["wandbSync"] = "offline"
            publish(**receipt)
            atomic_json(Path(os.environ["EDEN_OUTPUT_DIR"]) / "eden-result.json", receipt)
        if cfg.get("triton_kernels") in ("temporal", "temporal_ffn"):
            from src.nn.nuclr_temporal import temporal_forward
            layers = [b[0] for b in trainer.model.t_blocks] + [b[2] for b in trainer.model.st_blocks]
            if len(layers) != 6 or any(layer.forward.__func__ is not temporal_forward for layer in layers):
                raise RuntimeError("Expected six temporal Triton layers")
            calls = Counter()
            def count_forward(layer, inputs, result):
                calls[layer] += 1
            temporal_hooks = [layer.register_forward_hook(count_forward) for layer in layers]
        if cfg.get("views", {}).get("same_stimulus_datasets"):
            publish(triton_kernels=cfg.get("triton_kernels", "stock"),
                    positive_pair_policy=OmegaConf.to_container(trainer.cfg.data_provenance.positive_pair_policy))
        if args.resume:
            status['inherited_epoch_checkpoints'] = preserve_completed_checkpoints(
                cfg.ckpt.load_from, trainer.ckpt_dir, trainer.epoch, artifact_root,
                source_directory=previous_status.get("checkpoint_dir"), run_id=trainer.logger.run_id)
        torch.cuda.reset_peak_memory_stats()
        # Include the actual source/session provenance populated by setup.
        OmegaConf.save(trainer.cfg, output / "resolved_config.yaml", resolve=True)
        steps = trainer.optimizer_steps_per_epoch
        epochs = None
        if args.publish_epochs:
            from src.artifacts.epoch_receipts import EpochReceipts
            if not all((trainer.ckpt_dir / name).is_file() for name in ("commit_id.txt", "diff.patch")):
                raise RuntimeError("Publishing epochs requires the training checkout's Git provenance")
            inputs = []
            if cfg.get("ot_teacher"):
                from scripts.run_joint_ot import teacher_inputs
                inputs = teacher_inputs(cfg.ot_sha256)
            epochs = EpochReceipts(os.environ["EDEN_OUTPUT_DIR"], ArtifactStore(artifact_root),
                                   cfg.seed, trainer.logger.run_id, steps, inputs)
            epochs.restore(trainer.ckpt_dir, trainer.epoch)
        micro_batches = len(trainer.train_loader)
        registry_sessions = Counter(rid.split("/")[0] for rid in trainer.train_dataset.recording_ids)
        publish(state="running", run_id=trainer.logger.run_id, steps_per_epoch=steps,
                micro_batches_per_epoch=micro_batches, accumulation_steps=trainer.accumulation_steps,
                samples_per_epoch=len(trainer.train_loader.sampler),
                sessions=dict(registry_sessions), completed_epochs=trainer.epoch,
                last_completed_checkpoint=status["resume_from"], checkpoint_dir=str(trainer.ckpt_dir))
        original_epoch = trainer.train_epoch
        original_last = trainer._save_last_checkpoint
        epoch_losses = []
        pending_losses = []
        pending_metrics = Counter()
        epoch_metrics = Counter()
        micro_batches_seen = 0
        epoch_samples = Counter()
        epoch_start = time.monotonic()
        last_progress = None
        overall_start = time.monotonic()
        start_epoch = trainer.epoch
        def train_epoch(self):
            nonlocal epoch_start, micro_batches_seen
            check_free_storage(output, args.min_free_gib)
            epoch_losses.clear()
            pending_losses.clear()
            pending_metrics.clear()
            epoch_metrics.clear()
            micro_batches_seen = 0
            epoch_samples.clear()
            epoch_start = time.monotonic()
            publish(current_epoch=self.epoch+1, epoch_step=0)
            original_epoch()
            # The base trainer saves epoch_N.pt immediately after this method.
            check_free_storage(output, args.min_free_gib)
        trainer.train_epoch = MethodType(train_epoch, trainer)
        def checkpoint_complete(self):
            free_gib = check_free_storage(output, args.min_free_gib)
            original_last()
            elapsed = time.monotonic() - epoch_start
            completed = self.epoch+1
            if epochs is not None:
                epochs.publish(getattr(self, "last_published_checkpoint", None), completed, self.train_step)
            record = {"epoch": completed, "steps": len(epoch_losses),
                      "micro_batches": micro_batches_seen,
                      "usable_window_pairs_by_dataset": dict(epoch_samples),
                      "mean_loss": float(np.mean(epoch_losses)), "seconds": elapsed,
                      "mean_loss_components": {key: value / len(epoch_losses) for key, value in epoch_metrics.items()},
                      "free_storage_gib": free_gib,
                      "peak_allocated_gpu_gib": torch.cuda.max_memory_allocated()/2**30,
                      "peak_reserved_gpu_gib": torch.cuda.max_memory_reserved()/2**30,
                      "train_step": self.train_step, "checkpoint": str(self.last_ckpt_path)}
            if cfg.get("ot_teacher"):
                record["ot"] = trainer.ot.summary()
            with (output / "epochs.jsonl").open("a") as stream:
                stream.write(json.dumps(record)+"\n")
            publish(completed_epochs=completed, epoch_step=len(epoch_losses),
                    last_completed_checkpoint=str(self.last_ckpt_path),
                    retained_checkpoint=getattr(self, "last_published_checkpoint", None),
                    checkpoint_inventory=str(self.ckpt_dir / "checkpoint_artifacts.json"),
                    last_epoch=record, estimated_remaining_hours=(cfg.num_epochs-completed)*
                    (time.monotonic()-overall_start)/(completed-start_epoch)/3600)
            print("EPOCH_COMPLETE " + json.dumps(record), flush=True)
            if (args.deadline_unix and completed < cfg.num_epochs
                    and args.deadline_unix - time.time() < 1.05 * elapsed + 90):
                if not self.cfg.ckpt.save_last or not Path(self.last_ckpt_path).is_file():
                    raise RuntimeError("Missing rolling checkpoint at epoch boundary")
                raise EpochDeadline
        trainer._save_last_checkpoint = MethodType(checkpoint_complete, trainer)
        def loss_record(module, positional, kwargs, result):
            nonlocal micro_batches_seen
            if kwargs.get("prefix") != "train/":
                return
            value = float(result[0].detach())
            if not np.isfinite(value):
                raise RuntimeError("Nonfinite training loss")
            micro_batches_seen += 1
            weight = result[1]["train/loss_weight"] if cfg.get("micro_batch_size") is not None else 1.0
            if weight > 0:
                pending_losses.append((value, weight))
                for key, metric in result[1].items():
                    if key.startswith("train/") and key not in {"train/loss", "train/loss_weight"}:
                        pending_metrics[key.removeprefix("train/")] += float(metric) * weight
            pair_lengths = kwargs["seqlen"].detach().cpu().numpy().reshape(-1, 2).sum(1)
            offsets = np.r_[0, pair_lengths.cumsum()[:-1]]
            epoch_samples.update(str(kwargs["unit_ids"][int(offset)]).split("/")[0]
                                 for offset in offsets)
        def optimizer_record(optimizer, optimizer_args, optimizer_kwargs):
            nonlocal last_progress
            if temporal_hooks:
                counts = [calls[layer] for layer in layers]
                for handle in temporal_hooks:
                    handle.remove()
                temporal_hooks.clear()
                extra = int(bool(cfg.get("ot_teacher")) and (trainer.train_step + 1) % 4 == 0)
                if counts != [trainer.accumulation_steps + extra] * 6:
                    raise RuntimeError(f"Unexpected first update Triton counts: {counts}")
                publish(triton_kernels=cfg.triton_kernels, first_update_triton_calls=counts)
                print(f"TRITON {cfg.triton_kernels} first update calls={counts}", flush=True)
            weight = sum(weight for _, weight in pending_losses)
            value = sum(loss * weight for loss, weight in pending_losses) / weight
            pending_losses.clear()
            components = {key: value / weight for key, value in pending_metrics.items()}
            pending_metrics.clear()
            epoch_metrics.update(components)
            epoch_losses.append(value)
            record = {"epoch": trainer.epoch+1, "epoch_step": len(epoch_losses),
                      "micro_batches": micro_batches_seen,
                      "train_step": trainer.train_step+1, "loss": value,
                      "loss_components": components,
                      "lr": trainer.optimizer.param_groups[0]["lr"]}
            if cfg.get("ot_teacher"):
                record.update(trainer.ot.last)
            with (output / "steps.jsonl").open("a") as stream:
                stream.write(json.dumps(record)+"\n")
            if cfg.get("ot_teacher") and (len(epoch_losses) == 12 or len(epoch_losses) % 100 == 0):
                summary = trainer.ot.summary()
                if summary["start_step"] == 0 and summary["updates"] == 12:
                    from scripts.run_joint_ot import check_updates
                    check_updates(summary, 12, True)
                publish(ot=summary)
                if len(epoch_losses) == 12:
                    print("OT_STARTUP " + json.dumps(summary), flush=True)
            if len(epoch_losses) == 1 or len(epoch_losses) % 100 == 0:
                free_gib = check_free_storage(output, args.min_free_gib)
                elapsed = time.monotonic()-epoch_start
                eta = (micro_batches-micro_batches_seen)*elapsed/micro_batches_seen
                now = time.monotonic()
                window = None if len(epoch_losses) == 1 or last_progress is None else (
                    (now - last_progress) / (99 if len(epoch_losses) == 100 else 100))
                last_progress = now
                publish(epoch_step=len(epoch_losses), micro_batches=micro_batches_seen,
                        recent_seconds_per_step=window,
                        peak_allocated_gpu_gib=torch.cuda.max_memory_allocated() / 2**30,
                        peak_reserved_gpu_gib=torch.cuda.max_memory_reserved() / 2**30,
                        loss=value, epoch_remaining_minutes=eta/60,
                        loss_components=components, free_storage_gib=free_gib,
                        usable_window_pairs_by_dataset=dict(epoch_samples))
                rate_note = (f" rate_mae_hz={components['rate_mae_hz']:.3f} "
                             f"rate_corr2={components['rate_correlation_penalty']:.4f}"
                             if "rate_mae_hz" in components else "")
                print(f"TRAIN epoch={trainer.epoch+1}/{cfg.num_epochs} step={len(epoch_losses)}/{steps} "
                      f"loss={value:.5f}{rate_note} epoch_eta_minutes={eta/60:.1f}", flush=True)
        hook = trainer.ssl_loss.register_forward_hook(loss_record, with_kwargs=True)
        optimizer_hook = trainer.optimizer.register_step_post_hook(optimizer_record)
        check_stop = ()
        if cfg.get("ot_teacher") and cfg.get("ot_check_steps", 0):
            from src.trainers.joint_ot import OTCheckComplete
            check_stop = (OTCheckComplete,)
        try:
            trainer.train()
        except check_stop:
            torch.cuda.synchronize()
            publish(state="validated", ot=trainer.ot.summary(),
                    peak_allocated_gpu_gib=torch.cuda.max_memory_allocated() / 2**30,
                    peak_reserved_gpu_gib=torch.cuda.max_memory_reserved() / 2**30)
        except EpochDeadline:
            publish(state="time_limit", deadline_unix=args.deadline_unix,
                    resume_note="Use --output and --resume last_completed_checkpoint without overrides")
        else:
            if cfg.get("ot_teacher"):
                publish(ot=trainer.ot.summary())
            publish(state="complete", completed_epochs=cfg.num_epochs,
                    last_completed_checkpoint=str(trainer.last_ckpt_path))
        finally:
            hook.remove()
            optimizer_hook.remove()
        trainer.logger.finish()
        if receipt and "wandbUrl" in receipt:
            receipt["wandbSync"] = "synced"
            publish(**receipt)
            atomic_json(Path(os.environ["EDEN_OUTPUT_DIR"]) / "eden-result.json", receipt)
    except Exception as error:
        publish(state="failed", error=f"{type(error).__name__}: {error}")
        raise


if __name__ == "__main__":
    main()
