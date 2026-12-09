"""Validate the standard-sampling architecture controls inside a compute job."""

import argparse
import json
import os
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from src.utils import instantiate


BASELINE = "train_nuclr_allen_ibl_parcc_42m_30epochs_compiled"
ARCHITECTURES = {
    "train_nuclr_allen_ibl_parcc_95m_30epochs_compiled":
        (768, 12, 2, 4, 94518528, 1182720),
    "train_nuclr_allen_ibl_parcc_42m_depth_30epochs_compiled":
        (256, 4, 8, 16, 42099456, 132096),
    "train_nuclr_allen_ibl_parcc_95m_width_depth_30epochs_compiled":
        (384, 6, 8, 16, 94606464, 296448),
}


def scientific_settings(cfg):
    result = OmegaConf.to_container(cfg, resolve=True)
    for key in ("dim", "self_heads", "t_layers", "st_layers"):
        result["model"].pop(key)
    result["model"].setdefault("rate_separation", False)
    result.pop("micro_batch_size")
    result["wandb"].pop("name")
    # Each execution has a unique timestamped workspace. Its location is not
    # an experimental setting; keep checkpoint cadence and export options.
    result.pop("output_dir", None)
    result.pop("artifact_root", None)
    result["wandb"].pop("dir", None)
    result["ckpt"].pop("dir", None)
    result.get("save_embs", {}).pop("path", None)
    return result


def validate(cfg, baseline, config_name):
    dim, heads, temporal, spatiotemporal, encoder_count, projector_count = ARCHITECTURES[config_name]
    assert (cfg.model.dim, cfg.model.self_heads, cfg.model.t_layers, cfg.model.st_layers) == (
        dim, heads, temporal, spatiotemporal)
    assert cfg.model.dim_head == 64 and not cfg.model.get("rate_separation", False)
    assert cfg.trainer._target_ == "src.trainers.nuclr_pretrainer.NuCLRPreTrainer"
    assert cfg.loss._target_ == "src.losses.nuclr_loss.NuCLRLoss"
    assert cfg.loss.get("weighting", "positive_matches") == "positive_matches"
    assert cfg.samples_per_recording is None and cfg.get("samples_per_epoch") is None
    assert cfg.num_epochs == 30 and cfg.batch_size == 84 and cfg.num_workers == 28
    assert cfg.views.duration == 20 and cfg.model.ctx_duration == 20
    assert cfg.precision == "bf16" and cfg.compile_kernels
    assert cfg.ckpt.every_n_epochs == 5 and cfg.ckpt.save_last
    assert cfg.ckpt.load_from is None and not cfg.ckpt.resume
    assert scientific_settings(cfg) == scientific_settings(baseline), "Scientific settings differ from original 42M control"
    model = instantiate(cfg.model)
    loss_config = OmegaConf.create(OmegaConf.to_container(cfg.loss, resolve=True))
    loss_config.dim_in = model.emb_dim
    objective = instantiate(loss_config)
    counts = dict(encoder=sum(p.numel() for p in model.parameters()),
                  projector=sum(p.numel() for p in objective.parameters()))
    assert counts == dict(encoder=encoder_count, projector=projector_count), counts
    assert objective.weighting == "positive_matches"
    return dict(**counts, total=sum(counts.values()), dim=dim, heads=heads,
                temporal_layers=temporal, spatiotemporal_stages=spatiotemporal,
                blocks=temporal + 2 * spatiotemporal, sampling="original",
                loss_weighting=objective.weighting, epochs=30, batch_size=84,
                context_seconds=20, baseline=BASELINE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", choices=ARCHITECTURES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run validation inside a compute allocation")
    with initialize_config_dir(config_dir=str(Path("configs").resolve()), version_base="1.2"):
        cfg = compose(config_name=args.config)
        baseline = compose(config_name=BASELINE)
    result = validate(cfg, baseline, args.config)
    result["job_id"] = os.environ["SLURM_JOB_ID"]
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("PREFLIGHT_PASSED", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
