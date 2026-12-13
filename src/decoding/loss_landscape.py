"""Fixed-data decoder/EMA interpolation and unclipped endpoint gradients."""

from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch_brain.datasets import DatasetIndex

from src.artifacts.store import file_digest
from src.metrics.metrics import binary_bacc, auroc
from src.utils.util import move_to_device


def selected_trials(intervals, per_recording, seed):
    """Uniform sampling within each recording, independent of labels and features."""
    indices = []
    for rid, domain in sorted(intervals.items()):
        selected = np.arange(len(domain))
        if per_recording is not None and len(selected) > per_recording:
            recording_seed = int.from_bytes(hashlib.sha256(f"{seed}/{rid}".encode()).digest()[:8], "little")
            selected = np.sort(np.random.default_rng(recording_seed).choice(selected, per_recording, replace=False))
        indices.extend(DatasetIndex(rid, float(domain.start[i]), float(domain.end[i])) for i in selected)
    return indices


def private_cpu_copy(value):
    """Release DataLoader shared-memory handles when retaining many batches."""
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, dict):
        return {key: private_cpu_copy(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(private_cpu_copy(item) for item in value)
    return value


def cache_batches(dataset, indices, batch_size, workers):
    loader = DataLoader(dataset, sampler=indices, batch_size=batch_size, num_workers=workers,
        collate_fn=dataset.collate_fn, multiprocessing_context="fork" if workers else None)
    batches, rows = [], []
    checksum = hashlib.sha256()

    def fingerprint(value):
        if isinstance(value, torch.Tensor):
            checksum.update(str((value.dtype, tuple(value.shape))).encode())
            checksum.update(value.contiguous().numpy().tobytes())
        elif isinstance(value, dict):
            for key in sorted(value):
                checksum.update(key.encode())
                fingerprint(value[key])
        elif isinstance(value, (tuple, list)):
            for item in value:
                fingerprint(item)
        else:
            checksum.update(str(value).encode())

    for batch in loader:
        if batch is None:
            raise ValueError("A diagnostic batch was rejected; inspect the fixed trial panel")
        batch = private_cpu_copy(batch)
        X, Y = batch
        if not torch.all(Y["seqlen"] == 1):
            raise ValueError("Expected exactly one reward query per trial")
        for rid, relative, absolute, label in zip(Y["session_id"], Y["ts"], Y["absolute_time"], Y["values"]):
            rows.append(dict(recording_id=str(rid), timestamp=float(relative + absolute), label=float(label.item())))
        fingerprint(batch)
        batches.append(batch)
    if len(rows) != len(indices) or len({(row["recording_id"], row["timestamp"]) for row in rows}) != len(rows):
        raise ValueError("Fixed panel lost trials or contains duplicate reward queries")
    return batches, rows, checksum.hexdigest()


def interpolation_state(model, ordinary, ema, alpha):
    """Interpolate parameters only; require unchanged buffers and exact endpoints."""
    current = model.state_dict()
    if current.keys() != ordinary.keys() or current.keys() != ema.keys():
        raise ValueError("Checkpoint parameter names differ from the decoder")
    parameters = dict(model.named_parameters())
    state = {}
    for name, value in current.items():
        a, b = ordinary[name], ema[name]
        if a.shape != value.shape or b.shape != value.shape or a.dtype != b.dtype:
            raise ValueError(f"Incompatible endpoint tensor: {name}")
        if not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise ValueError(f"Nonfinite endpoint tensor: {name}")
        if name not in parameters:
            if not torch.equal(a, b):
                raise ValueError(f"EMA buffer differs: {name}")
            state[name] = a
        else:
            state[name] = a if alpha == 0 else b if alpha == 1 else torch.lerp(a, b, alpha)
    return state


def gradient_summary(model, direction):
    """Measure the gradient of the panel mean, before any clipping or optimizer step."""
    groups = defaultdict(lambda: dict(gradient_squared=0., direction_squared=0., weight_squared=0., dot=0.))
    vectors = []
    for name, parameter in model.named_parameters():
        if parameter.grad is None or not torch.isfinite(parameter.grad).all():
            raise ValueError(f"Missing or nonfinite endpoint gradient: {name}")
        grad = parameter.grad.detach().cpu().double()
        delta = direction[name].double()
        weight = parameter.detach().cpu().double()
        vectors.append(grad.float().flatten())
        for group in ("all", name.split(".")[0]):
            row = groups[group]
            row["gradient_squared"] += grad.square().sum().item()
            row["direction_squared"] += delta.square().sum().item()
            row["weight_squared"] += weight.square().sum().item()
            row["dot"] += (grad * delta).sum().item()
    rows = []
    for group, row in groups.items():
        grad_norm, delta_norm = np.sqrt(row["gradient_squared"]), np.sqrt(row["direction_squared"])
        rows.append(dict(group=group, gradient_norm=float(grad_norm), parameter_norm=float(np.sqrt(row["weight_squared"])),
            endpoint_distance=float(delta_norm), loss_derivative_alpha=row["dot"],
            gradient_direction_cosine=float(row["dot"] / (grad_norm * delta_norm)) if grad_norm * delta_norm else 0.))
    return rows, torch.cat(vectors)


def forward_logits(model, encoder, batch, dtype):
    X, Y = move_to_device(batch, next(model.parameters()).device)
    with torch.no_grad():
        features = encoder(**X["encoder_input"]).detach()
    with torch.autocast("cuda", dtype=dtype):
        logits = model(features, **X["decoder_input"], query_ts=Y["ts"], query_seqlen=Y["seqlen"])
    return logits.float(), Y["values"].float()


def evaluate_panel(model, encoder, batches, dtype, gradients=False):
    if any(module.training for module in model.modules()):
        raise ValueError("All decoder modules must have dropout disabled")
    total = sum(Y["values"].numel() for _, Y in batches)
    model.zero_grad(set_to_none=True)
    loss_sum = 0.
    logits_all, targets_all = [], []
    for batch in batches:
        with torch.set_grad_enabled(gradients):
            logits, targets = forward_logits(model, encoder, batch, dtype)
            summed = F.binary_cross_entropy_with_logits(logits, targets, reduction="sum")
            if not torch.isfinite(summed):
                raise ValueError("Nonfinite diagnostic loss")
            if gradients:
                (summed / total).backward()
        loss_sum += summed.item()
        logits_all.append(logits.detach().cpu())
        targets_all.append(targets.detach().cpu())
    return loss_sum / total, torch.cat(logits_all), torch.cat(targets_all)


def recording_scores(logits, targets, rows):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["recording_id"]].append(i)
    scores = []
    for rid, indices in groups.items():
        prediction, target = logits[indices], targets[indices]
        if set(target.flatten().tolist()) != {0., 1.}:
            raise ValueError(f"Full evaluation recording lacks a reward class: {rid}")
        scores.append(dict(recording_id=rid, trials=len(indices),
            loss=F.binary_cross_entropy_with_logits(prediction, target).item(),
            balanced_accuracy=binary_bacc(prediction, target).item(), auroc=auroc(prediction, target).item()))
    return scores


def write_csv(path, rows):
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_case(case, config, output):
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from src.decoding.behavior_wrapper import ZenBehaviorDatasetWrapper
    from src.decoding.protocol import decoder_protocol
    from src.utils.util import seed_everything

    seed_everything(config["seed"])
    source = Path(case["results"])
    cfg = OmegaConf.load(source / "config.yaml")
    if cfg.get("ccf") is not None:
        raise ValueError("This diagnostic is scoped to the no-CCF controls")
    protocol = decoder_protocol(cfg)
    if protocol != json.loads((source / "protocol.json").read_text()):
        raise ValueError("Current data protocol differs from the saved run")
    checkpoint_path = Path(json.loads((source / "checkpoints.json").read_text())["directory"]) / f"{case['checkpoint']}.pt"
    before = file_digest(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint["decoder_protocol"] != protocol or checkpoint["embedding_provenance"]["collection_id"] != cfg.unit_encoder.collection_id:
        raise ValueError("Checkpoint cohort or embedding lineage differs")
    encoder = instantiate(cfg.unit_encoder)
    model = instantiate(cfg.decoder, encoder=encoder, ctx_duration=cfg.dataset.context_window, dim_out=1).float().eval()
    ordinary, ema = checkpoint["decoder_state_dict"], checkpoint["ema_decoder_state_dict"]
    meta = dict(label=case["label"], checkpoint=str(checkpoint_path), checkpoint_sha256=before,
        epoch=int(checkpoint["epoch"]) + 1, optimizer_updates=int(checkpoint["train_step"]),
        collection_id=cfg.unit_encoder.collection_id, panels={}, full_evaluation={})
    del checkpoint
    panels, full, panel_rows, full_rows = {}, {}, {}, {}
    for split, regime in (("train", "pretrain"), ("val", "pretrain"), ("test", "eval")):
        dataset = ZenBehaviorDatasetWrapper(instantiate(cfg.dataset, root=cfg.data_root, regime=regime,
            recording_ids=None, split=split, transform=instantiate(cfg.eval_transform)), allow_none_sample=True)
        dataset.connect_unit_encoder(encoder, cfg.unit_encoder_window_gap)
        dataset.unit_enc_tokenizer = encoder.tokenizer
        dataset.connect_decoder(model)
        intervals = dataset.get_sampling_intervals()
        indices = selected_trials(intervals, config["trials_per_recording"], config["seed"])
        batches, rows, checksum = cache_batches(dataset, indices, config["batch_size"], config["workers"])
        panels[split], panel_rows[split] = batches, rows
        meta["panels"][split] = dict(trials=len(rows), recordings=len(intervals), tensor_sha256=checksum)
        write_csv(output / f"{split}_panel.csv", rows)
        if split != "train":
            indices = selected_trials(intervals, None, config["seed"])
            full[split], full_rows[split], checksum = cache_batches(dataset, indices, config["batch_size"], config["workers"])
            meta["full_evaluation"][split] = dict(trials=len(full_rows[split]), tensor_sha256=checksum)
        print(f"{case['label']}: cached {split} panel ({len(rows)} trials)", flush=True)
    encoder = encoder.cuda().eval()
    model = model.cuda().eval()
    direction = {name: ema[name] - ordinary[name] for name, _ in model.named_parameters()}
    curves, gradients, endpoint_metrics, per_recording = [], [], [], []
    ordinary_gradients = {}
    dtype = torch.bfloat16
    for alpha in config["alphas"]:
        model.load_state_dict(interpolation_state(model, ordinary, ema, alpha), strict=True)
        for split, batches in panels.items():
            endpoint = alpha in (0., 1.)
            loss, logits, targets = evaluate_panel(model, encoder, batches, dtype, gradients=endpoint)
            curves.append(dict(case=case["label"], epoch=meta["epoch"], alpha=alpha, split=split, loss=loss,
                               trials=len(targets)))
            if endpoint:
                stats, vector = gradient_summary(model, direction)
                if alpha == 0:
                    ordinary_gradients[split] = vector
                cosine = (F.cosine_similarity(ordinary_gradients[split], vector, dim=0).item() if alpha == 1 else None)
                gradients.extend(dict(case=case["label"], endpoint="ordinary" if alpha == 0 else "ema", split=split,
                    ordinary_ema_gradient_cosine=cosine, **row) for row in stats)
                repeat_loss, repeated, _ = evaluate_panel(model, encoder, batches[:1], dtype)
                torch.testing.assert_close(logits[:len(repeated)], repeated, rtol=0, atol=0)
                # A higher-mantissa forward checks whether bf16 obscures the broad interpolation result.
                precision_loss, _, _ = evaluate_panel(model, encoder, batches, torch.float16)
                curves[-1]["fp16_check_loss"] = precision_loss
        if alpha in (0., 1.):
            for split, batches in full.items():
                loss, logits, targets = evaluate_panel(model, encoder, batches, dtype)
                scores = recording_scores(logits, targets, full_rows[split])
                endpoint_metrics.append(dict(case=case["label"], epoch=meta["epoch"],
                    endpoint="ordinary" if alpha == 0 else "ema", split=split, trials=len(targets), loss=loss,
                    balanced_accuracy=float(np.mean([row["balanced_accuracy"] for row in scores])),
                    auroc=float(np.mean([row["auroc"] for row in scores]))))
                per_recording.extend(dict(case=case["label"], endpoint="ordinary" if alpha == 0 else "ema", split=split, **row)
                                     for row in scores)
        print(f"{case['label']}: alpha={alpha:g}, " + ", ".join(f"{r['split']} BCE={r['loss']:.4f}" for r in curves[-3:]), flush=True)
        for row in curves:
            row.setdefault("fp16_check_loss", None)
        write_csv(output / "interpolation.csv", curves)
        if gradients:
            write_csv(output / "endpoint_gradients.csv", gradients)
            write_csv(output / "endpoint_performance.csv", endpoint_metrics)
            write_csv(output / "endpoint_recordings.csv", per_recording)
    if file_digest(checkpoint_path) != before:
        raise ValueError("Source checkpoint changed during evaluation")
    del model, encoder, panels, full
    torch.cuda.empty_cache()
    return meta, curves, gradients, endpoint_metrics, per_recording


def plot_results(curves, gradients, endpoints, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = list(dict.fromkeys(row["case"] for row in curves))
    colors = dict(train="#0072B2", val="#E69F00", test="#009E73")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for ax, label in zip(axes.flat, labels):
        for split, color in colors.items():
            rows = [r for r in curves if r["case"] == label and r["split"] == split]
            ax.plot([r["alpha"] for r in rows], [r["loss"] for r in rows], "o-", ms=4, color=color,
                    label={"train": "Training panel", "val": "Validation panel", "test": "Held-out panel"}[split])
        for alpha in (0, 1):
            ax.axvline(alpha, color="#6b7280", ls="--", lw=.8, alpha=.6)
        ax.set(title=label, xlabel="Weight interpolation α (0 = ordinary; 1 = EMA)", ylabel="Mean binary cross-entropy")
        ax.grid(alpha=.15)
    axes.flat[0].legend(frameon=False)
    fig.suptitle("Decoder loss along the ordinary–EMA direction", fontsize=17, weight="bold")
    fig.savefig(output / "loss_interpolation.png", dpi=180)
    plt.close(fig)
    for name, rows, column, ylabel, title in (
            ("endpoint_performance", endpoints, "balanced_accuracy", "Mean balanced accuracy (%)", "Ordinary versus EMA: dropout disabled"),
            ("endpoint_gradients", [r for r in gradients if r["group"] == "all"], "gradient_norm", "Unclipped gradient L2 norm", "Gradient of the fixed-panel mean loss")):
        splits = ("val", "test") if name == "endpoint_performance" else ("train", "val")
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
        for ax, split in zip(axes, splits):
            for offset, endpoint, color in ((-.18, "ordinary", "#6b7280"), (.18, "ema", "#0072B2")):
                values = [next(r[column] for r in rows if r["case"] == label and r["split"] == split
                               and r["endpoint"] == endpoint) for label in labels]
                if name == "endpoint_performance":
                    values = [100 * value for value in values]
                bars = ax.bar(np.arange(len(labels)) + offset, values, .34, color=color,
                              label="Ordinary" if endpoint == "ordinary" else "EMA")
                ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=3)
            ax.set(xticks=np.arange(len(labels)), xticklabels=[label.replace(" / ", "\n") for label in labels],
                ylabel=ylabel, title={"train": "Training panel", "val": "Validation", "test": "Held-out"}[split])
            if name == "endpoint_performance":
                ax.set_ylim(50, 95)
            ax.grid(axis="y", alpha=.15)
            ax.set_axisbelow(True)
        axes[0].legend(frameon=False)
        fig.suptitle(title, fontsize=16, weight="bold")
        fig.savefig(output / f"{name}.png", dpi=180)
        plt.close(fig)
