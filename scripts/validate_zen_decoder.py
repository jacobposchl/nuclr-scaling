#!/usr/bin/env python
"""One optimizer step plus held-out forward passes on an authorized GPU.

This script never requests an allocation. It is intentionally not a login-node
check: it opens recordings, loads the embedding means, and runs the decoder.
"""

import argparse
import json
import os
from pathlib import Path
import sys


def require_completed_extraction(path, artifact_root=None):
    """Read a terminal supervisor status before importing/starting GPU work."""
    if path is None:
        return
    project = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project))
    from src.artifacts.lifecycle import resolve_path
    status = json.loads(resolve_path(path, root=artifact_root or project / "artifacts").read_text())
    if status.get("state") != "completed":
        raise RuntimeError(f"Embedding extraction is not completed: {status.get('state')}")


def wavelength_override(wavelengths):
    """Hydra override for an explicit CCF wavelength grid (micrometers, in order)."""
    values = [float(w) for w in wavelengths]
    if not values or any(not w > 0 for w in values) or len(set(values)) != len(values):
        raise ValueError("CCF wavelengths must be distinct positive values")
    return "decoder.ccf_wavelengths_um=[" + ",".join(repr(w) for w in values) + "]"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["ibl", "vb"], default="ibl")
    parser.add_argument("--task", choices=["whisker", "wheel_speed", "reward", "running_speed"])
    parser.add_argument("--embeddings", choices=["zen_nuclr_ibl_e10", "zen_nuclr_scaled_e10", "zen_nuclr_42m_e10",
                                               "zen_nuclr_42m_deep_e5", "zen_nuclr_42m_deep_e10", "zen_reference",
                                               "zen_vb_collection", "zen_vb_paper"])
    parser.add_argument("--collection-id", help="Override the frozen embedding collection")
    parser.add_argument("--embedding-cache", help="Paper VB embedding cache path")
    parser.add_argument("--data-root")
    parser.add_argument("--artifact-root")
    parser.add_argument("--after-extraction", help="Require this supervisor JSON to say completed")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--ccf-artifact", help="Enable the CCF decoder with this coordinate artifact ID")
    parser.add_argument("--ccf-wavelengths", nargs="+", type=float,
                        help="CCF wavelengths in micrometers; omit to keep the configured default")
    parser.add_argument("--local", action="store_true", help="Use an explicitly authorized local GPU")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if not args.local and (not os.environ.get("SLURM_JOB_ID") or not os.environ.get("SLURM_STEP_ID")):
        parser.error("Run only inside an existing, authorized compute step; not on the login node")
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error("batch-size must be positive and num-workers nonnegative")
    args.task = args.task or ("reward" if args.dataset == "vb" else "whisker")
    args.embeddings = args.embeddings or ("zen_vb_collection" if args.dataset == "vb" else "zen_nuclr_ibl_e10")
    if args.dataset == "vb":
        collection = args.embeddings == "zen_vb_collection" and args.collection_id and not args.embedding_cache
        paper = args.embeddings == "zen_vb_paper" and args.embedding_cache and not args.collection_id
        if args.task not in {"reward", "running_speed"} or not (collection or paper):
            parser.error("VB requires reward or running_speed and either zen_vb_collection/--collection-id "
                         "or zen_vb_paper/--embedding-cache")
    elif args.task == "running_speed":
        parser.error("running_speed requires --dataset vb")
    elif args.embeddings in {"zen_vb_collection", "zen_vb_paper"} or args.embedding_cache:
        parser.error("VB embedding sources require --dataset vb")
    if args.collection_id and args.embeddings == "zen_reference":
        parser.error("Cannot combine a collection with the legacy ZEN cache")
    require_completed_extraction(args.after_extraction, args.artifact_root)

    project = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project))
    os.chdir(project)
    import torch
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    from src.metrics.metrics import LOSS_DICT, METRIC_DICT
    from src.utils.util import move_to_device

    if torch.cuda.device_count() != 1:
        parser.error("Expose exactly one GPU for this validation")
    torch.cuda.set_device(0)
    overrides = [f"task={args.task}", f"unit_encoder={args.embeddings}",
                 f"batch_size={args.batch_size}", f"num_workers={args.num_workers}", "wandb.mode=disabled",
                 "ckpt.enable=false", "disable_pbar=true"]
    if args.ccf_artifact:
        overrides.append(f"ccf.artifact_id={args.ccf_artifact}")
    if args.ccf_wavelengths:
        if not args.ccf_artifact:
            parser.error("--ccf-wavelengths requires --ccf-artifact")
        overrides.append(wavelength_override(args.ccf_wavelengths))
    if args.collection_id:
        overrides.append(f"unit_encoder.collection_id={args.collection_id}")
    if args.embedding_cache:
        overrides.append(f"unit_encoder.embs_path={Path(args.embedding_cache).expanduser().resolve()}")
    with initialize_config_dir(version_base="1.2", config_dir=str(project / "configs")):
        config_name = f"train_zen_{args.dataset}" + ("_ccf" if args.ccf_artifact else "")
        cfg = compose(config_name=config_name, overrides=overrides)
    cfg.output_dir = str(Path(args.output).expanduser().resolve())
    if args.data_root:
        cfg.data_root = str(Path(args.data_root).expanduser().resolve())
    if args.artifact_root:
        cfg.artifact_root = str(Path(args.artifact_root).expanduser().resolve())
    trainer = instantiate(cfg.trainer, cfg=cfg, _recursive_=False)
    report = {"dataset": args.dataset, "task": args.task, "embedding_source": trainer.unit_encoder.provenance,
              "split_counts": trainer.protocol["recording_counts"], "batches": {},
              "ccf": trainer.ccf_provenance, "num_workers": args.num_workers, "batch_size": args.batch_size,
              "persistent_workers": bool(cfg.persistent_workers),
              "zen_reference_behavior": bool(cfg.get("zen_reference_behavior", False)),
              "reward_protocol": cfg.dataset.get("reward_protocol"),
              "context_window": trainer.train_dataset.CONTEXT_WINDOW,
              "scope": "one optimizer step plus held-out forwards; not a performance estimate"}
    if args.ccf_artifact:
        report["ccf_wavelengths_um"] = [float(w) for w in cfg.decoder.ccf_wavelengths_um]
        if args.ccf_wavelengths and report["ccf_wavelengths_um"] != list(args.ccf_wavelengths):
            raise ValueError("Resolved CCF wavelengths differ from the requested grid")
    try:
        if args.dataset == "vb":
            from src.decoding.vb_protocol import audit_dataset_targets, audit_speed_targets
            audit = audit_speed_targets if args.task == "running_speed" else audit_dataset_targets
            report[f"{args.task}_audit"] = {
                phase: audit(getattr(trainer, f"{phase}_dataset"), cfg.data_root, cfg.dataset.dirname)
                for phase in ("train", "val", "test")}
        for phase in ("train", "val", "test"):
            trainer.set_model_mode("train" if phase == "train" else "eval")
            batch = next((batch for batch in getattr(trainer, f"{phase}_loader") if batch is not None), None)
            if batch is None:
                raise RuntimeError(f"No valid {phase} batch")
            X, Y = move_to_device(batch, trainer.device)
            trainer.optimizer.zero_grad(set_to_none=True)
            rng_before_forward = torch.cuda.get_rng_state(trainer.device)
            with torch.set_grad_enabled(phase == "train"):
                with torch.autocast("cuda", dtype=trainer.precision.dtype):
                    predictions = trainer.forward(X, Y)
                    loss = LOSS_DICT[trainer.train_dataset.loss_name](predictions, Y["values"])
                if predictions.shape != Y["values"].shape or not torch.isfinite(loss):
                    raise RuntimeError(f"Invalid {phase} predictions/loss")
                if phase == "train":
                    loss.backward()
                    gradients = [p.grad for p in trainer.decoder.parameters() if p.grad is not None]
                    if not gradients or not all(torch.isfinite(g).all() for g in gradients):
                        raise RuntimeError("Missing or nonfinite decoder gradients")
                    if trainer.unit_encoder.embs.grad is not None:
                        raise RuntimeError("Frozen embeddings received gradients")
                    if trainer.unit_encoder.provenance.get("recipe", {}).get("operation") == "zen_rate_feature_table_v1":
                        readin = trainer.decoder.uemb_readin.embedding_readin if args.ccf_artifact else trainer.decoder.uemb_readin
                        if (readin[0].in_features != 7 or readin[0].weight.grad is None
                                or not torch.isfinite(readin[0].weight.grad).all() or not readin[0].weight.grad.any()):
                            raise RuntimeError("Rate-statistic readin did not receive finite nonzero gradients")
                        report["rate_readin_gradients_verified"] = True
                    if args.ccf_artifact:
                        projection = trainer.decoder.uemb_readin.ccf_projection.weight
                        if projection.grad is None or not torch.isfinite(projection.grad).all() or not projection.grad.any():
                            raise RuntimeError("CCF projection did not receive finite nonzero gradients")
                        previous_projection = projection.detach().clone()
                    trainer.grad_clip()
                    trainer.optimizer.step()
                    trainer.lr_scheduler.step()
                    if args.ccf_artifact and torch.equal(previous_projection, projection):
                        raise RuntimeError("CCF projection did not update")
            if phase != "train":
                reference_dropout = cfg.model_ema.enable and cfg.get("zen_reference_behavior", False)
                if cfg.model_ema.enable and trainer.ema_decoder.training != bool(reference_dropout):
                    raise RuntimeError("EMA evaluation mode differs from the requested ZEN behavior")
                # Reference ZEN intentionally leaves EMA dropout active. Replay the
                # same mask to check numerical reproducibility without disabling it.
                with torch.random.fork_rng(devices=[trainer.device.index]), torch.no_grad(), \
                     torch.autocast("cuda", dtype=trainer.precision.dtype):
                    if reference_dropout:
                        torch.cuda.set_rng_state(rng_before_forward, trainer.device)
                    repeated = trainer.forward(X, Y)
                torch.testing.assert_close(predictions, repeated, rtol=0, atol=0)
            report["batches"][phase] = {
                "loss": loss.item(), "queries": len(predictions),
                "samples": len(Y["seqlen"]), "units": len(X["encoder_input"]["unit_idx"]),
            }
            if args.ccf_artifact:
                valid = X["decoder_input"]["ccf_valid"]
                report["batches"][phase].update(ccf_usable=int(valid.sum()),
                                                ccf_masked=int((~valid).sum()))
                if phase != "train":
                    # Changing only invalid coordinate placeholders cannot affect predictions.
                    altered = dict(X, decoder_input=dict(X["decoder_input"]))
                    altered["decoder_input"]["ccf_apdvml_um"] = torch.where(
                        valid[:, None], X["decoder_input"]["ccf_apdvml_um"], float("nan"))
                    with torch.random.fork_rng(devices=[trainer.device.index]), torch.no_grad(), \
                         torch.autocast("cuda", dtype=trainer.precision.dtype):
                        if reference_dropout:
                            torch.cuda.set_rng_state(rng_before_forward, trainer.device)
                        masked = trainer.forward(altered, Y)
                    torch.testing.assert_close(predictions, masked, rtol=0, atol=0)
        # Both classes are present, unlike a potentially one-class small reward batch.
        logits = torch.tensor([[-2.], [-1.], [1.], [2.]], device=trainer.device)
        labels = torch.tensor([[0.], [0.], [1.], [1.]], device=trainer.device)
        checks = (("r2", "pearson", "pearson_sq") if args.task == "running_speed"
                  else ("binary_bacc", "binary_macro_aurpc", "auroc", "binary_macrof1"))
        for name in checks:
            if not torch.isfinite(METRIC_DICT[name](logits, labels)):
                raise RuntimeError(f"Invalid decoder metric: {name}")
        report["status"] = "passed"
        report["peak_gpu_bytes"] = torch.cuda.max_memory_allocated()
        output = Path(args.output).expanduser().resolve()
        output.mkdir(parents=True, exist_ok=True)
        (output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"status": "passed", "report": str(output / "validation.json")}, indent=2))
    finally:
        trainer.logger.finish()


if __name__ == "__main__":
    main()
