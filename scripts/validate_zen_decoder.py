#!/usr/bin/env python
"""One optimizer step plus held-out forward passes, inside an existing GPU step.

This script never requests an allocation. It is intentionally not a login-node
check: it opens recordings, loads the embedding means, and runs the decoder.
"""

import argparse
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["whisker", "wheel_speed", "reward"], default="whisker")
    parser.add_argument("--embeddings", choices=["zen_nuclr_ibl_e10", "zen_nuclr_scaled_e10", "zen_nuclr_42m_e10", "zen_reference"],
                        default="zen_nuclr_ibl_e10")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID") or not os.environ.get("SLURM_STEP_ID"):
        parser.error("Run only inside an existing, authorized compute step; not on the login node")
    if args.batch_size < 1:
        parser.error("batch-size must be positive")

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
    with initialize_config_dir(version_base="1.2", config_dir=str(project / "configs")):
        cfg = compose(config_name="train_zen_ibl", overrides=[
            f"task={args.task}", f"unit_encoder={args.embeddings}",
            f"batch_size={args.batch_size}", "num_workers=0", "wandb.mode=disabled",
            "ckpt.enable=false", "disable_pbar=true",
        ])
    cfg.output_dir = str(Path(args.output).expanduser().resolve())
    trainer = instantiate(cfg.trainer, cfg=cfg, _recursive_=False)
    report = {"task": args.task, "embedding_source": trainer.unit_encoder.provenance,
              "split_counts": trainer.protocol["recording_counts"], "batches": {}}
    try:
        for phase in ("train", "val", "test"):
            trainer.set_model_mode("train" if phase == "train" else "eval")
            batch = next((batch for batch in getattr(trainer, f"{phase}_loader") if batch is not None), None)
            if batch is None:
                raise RuntimeError(f"No valid {phase} batch")
            X, Y = move_to_device(batch, trainer.device)
            trainer.optimizer.zero_grad(set_to_none=True)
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
                    trainer.grad_clip()
                    trainer.optimizer.step()
                    trainer.lr_scheduler.step()
            report["batches"][phase] = {
                "loss": loss.item(), "queries": len(predictions),
                "samples": len(Y["seqlen"]), "units": len(X["encoder_input"]["unit_idx"]),
            }
        # Both classes are present, unlike a potentially one-class small reward batch.
        logits = torch.tensor([[-2.], [-1.], [1.], [2.]], device=trainer.device)
        labels = torch.tensor([[0.], [0.], [1.], [1.]], device=trainer.device)
        for name in ("binary_bacc", "binary_macro_aurpc", "auroc", "binary_macrof1"):
            if not torch.isfinite(METRIC_DICT[name](logits, labels)):
                raise RuntimeError(f"Invalid reward metric: {name}")
        report["status"] = "passed"
        report["peak_gpu_bytes"] = torch.cuda.max_memory_allocated()
        output = Path(args.output).expanduser().resolve()
        output.mkdir(parents=True, exist_ok=True)
        (output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"status": "passed", "report": str(output / "validation.json")}, indent=2))
    finally:
        trainer.logger.wandb_run.finish()


if __name__ == "__main__":
    main()
