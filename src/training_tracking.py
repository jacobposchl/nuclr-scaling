"""The only W&B entry point for new NuCLR and ZEN work."""

from numbers import Real
import os
from pathlib import Path


def training_mode(cfg):
    """Default to no run outside the two training workflows, even on resume."""
    settings = cfg["wandb"]
    non_training = {"validation", "validation_only", "synthetic_validation", "benchmark",
                    "test", "smoke", "smoke_test", "analysis", "embedding_extraction"}
    if (settings.get("job_type") not in {"pretraining", "decoding"}
            or cfg.get("debug") is not None or cfg.get("eval_only")
            or cfg.get("purpose") in non_training
            or not non_training.isdisjoint(settings.get("tags") or [])):
        return "disabled"
    # A saved config can have a resolved mode that predates Eden's launch.
    requested = settings.get("mode", "disabled")
    environment = os.environ.get("WANDB_MODE", "online").lower()
    if requested not in {"online", "offline"} or environment not in {"online", "offline"}:
        return "disabled"
    return "offline" if "offline" in (requested, environment) else "online"


def start_training_run(cfg):
    mode = training_mode(cfg)
    # Keep the local resolved configuration consistent with the effective mode.
    cfg["wandb"]["mode"] = mode
    if mode == "disabled":
        return None

    import wandb

    settings = cfg["wandb"]
    Path(settings["dir"]).mkdir(exist_ok=True, parents=True)
    # Allow run identity and display options only. Never inherit code or file
    # capture settings from a previous run's configuration.
    options = {key: settings[key] for key in (
        "entity", "project", "job_type", "dir", "name", "group", "id", "resume", "tags"
    ) if key in settings}
    if options.get("tags") is not None:
        options["tags"] = list(options["tags"])
    run = wandb.init(
        **options, mode=mode, save_code=False,
        settings=wandb.Settings(
            disable_code=True, disable_git=True, disable_job_creation=True,
            x_save_requirements=False, x_disable_meta=True, console="off",
        ),
    )
    run.define_metric("train/step")
    run.define_metric("*", step_metric="train/step")
    return run


def scalar_metrics(values):
    """Exclude tables, arrays, images and other rich media from run history."""
    metrics = {}
    for name, value in values.items():
        if isinstance(value, Real):
            metrics[name] = value
        elif getattr(value, "ndim", None) == 0 and callable(getattr(value, "item", None)):
            scalar = value.item()
            if isinstance(scalar, Real):
                metrics[name] = scalar
    return metrics
