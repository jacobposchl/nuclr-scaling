"""Audit and plot VB reward scores from validation-selected decoder checkpoints."""

import csv
import json
import math
from pathlib import Path
from statistics import mean, pstdev

from omegaconf import OmegaConf

from src.artifacts.lifecycle import archived_record

METRICS = {"binary_bacc": "Balanced accuracy", "auroc": "AUROC",
           "binary_macrof1": "Macro F1", "binary_macro_aurpc": "Macro average precision"}
COLORS = ("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#343A46")
SCIENCE_KEYS = ("task", "trainer", "dataset", "decoder", "seed", "batch_size", "micro_batch_size",
    "num_epochs", "lr", "wd", "grad_clip", "model_ema", "train_transform", "eval_transform",
    "early_stopping", "precision", "unit_encoder_window_gap", "unit_encoder_train", "val", "test",
    "num_workers", "persistent_workers", "pin_memory", "unit_dropout_min_units", "zen_reference_behavior")


def load_comparison(config):
    runs, selected_rows, curve_rows, recording_rows, sources = [], [], [], [], []
    reference = None

    def read(path):
        sources.append(path)
        return json.loads(path.read_text())

    cases = list(config["runs"])
    if "baseline" in config:
        cases.append(config["baseline"])
    for case in cases:
        label = case.get("label", f"NuCLR E{case['epoch']}")
        folder = Path(case["output"])
        root = config.get("artifact_root", "artifacts")
        exit_code = archived_record(root, folder.absolute() / "exit_code")
        if exit_code.read_text().strip() != "0":
            raise ValueError(f"Decoder did not finish successfully: {folder}")
        published = read(archived_record(root, folder.absolute() / "published_results.json"))
        results = Path(published["path"])
        cfg = OmegaConf.to_container(OmegaConf.load(results / "config.yaml"), resolve=True)
        sources.append(results / "config.yaml")
        protocol = read(results / "protocol.json")
        embeddings = read(results / "embeddings.json")
        if embeddings["collection_id"] != case["collection_id"]:
            raise ValueError("Decoder consumed a different collection")
        if any(c["missing_units"] for c in embeddings["coverage"].values()):
            raise ValueError("Missing neuron embeddings")
        sampling = dict(embeddings["recipe"]["sampling"]["protocol"])
        sampling.pop("checkpoint_id")
        steps = sampling.pop("encoder_train_step")
        science = {k: cfg.get(k, False) if k == "zen_reference_behavior" else cfg[k] for k in SCIENCE_KEYS}
        encoder = {k: v for k, v in cfg["unit_encoder"].items() if k != "collection_id"}
        current = (science, encoder, protocol, sampling)
        if reference is None:
            reference = current
        elif current != reference:
            raise ValueError("Scientific configuration, data, or extraction domain differs across runs")
        micro_batch = None if cfg.get("zen_reference_behavior") else 64
        if cfg["seed"] != 42 or cfg["batch_size"] != 128 or cfg["micro_batch_size"] != micro_batch:
            raise ValueError("Expected seed 42 and batch 128 with protocol-matched accumulation")
        best = read(results / "best.json")
        selected_epoch = best["best_epoch_1based"]
        if selected_epoch != best["best_epoch"] + 1:
            raise ValueError("Selected decoder epoch numbering differs")
        curves, selected = {}, {}
        for split in ("val", "test"):
            paths = sorted(results.glob(f"{split}_epoch_*.json"))
            if not paths or len(paths) > cfg["num_epochs"]:
                raise ValueError("Missing or excess decoder epochs")
            curves[split] = []
            for epoch, path in enumerate(paths, 1):
                scores = read(path)
                if scores["epoch"] != epoch or scores["split"] != split:
                    raise ValueError("Missing or misordered epoch metrics")
                for metric in METRICS:
                    values = scores["per_recording"][metric]
                    if set(values) != set(protocol["recording_ids"][split]):
                        raise ValueError("Recording cohorts differ")
                    if not all(math.isfinite(v) and 0 <= v <= 1 for v in values.values()):
                        raise ValueError("Invalid per-recording metric")
                    score = scores["means"][f"{split}/avg_{metric}"]
                    if not math.isclose(mean(values.values()), score, abs_tol=1e-10):
                        raise ValueError("Saved mean does not match per-recording scores")
                    curve_rows.append(dict(label=label, encoder_epoch=case["epoch"], decoder_epoch=epoch,
                        split=split, metric=metric, score=score, run_id=published["run_id"]))
                    if epoch == selected_epoch:
                        if not math.isclose(score, best[f"{split}/avg_{metric}"], abs_tol=1e-10):
                            raise ValueError("Selected metrics disagree with saved best checkpoint")
                        selected_rows.append(dict(label=label, encoder_epoch=case["epoch"], optimizer_steps=steps,
                            selected_decoder_epoch=selected_epoch, split=split, metric=metric,
                            score=score, recordings=len(values), run_id=published["run_id"]))
                        recording_rows.extend(dict(label=label, encoder_epoch=case["epoch"],
                            selected_decoder_epoch=selected_epoch, split=split, metric=metric,
                            recording_id=rid, score=value) for rid, value in sorted(values.items()))
                curves[split].append(scores["means"][f"{split}/avg_binary_bacc"])
                if epoch == selected_epoch:
                    selected[split] = scores
        if len(curves["val"]) != len(curves["test"]):
            raise ValueError("Unequal validation and test history lengths")
        # The trainer selects the latest epoch on a validation tie.
        expected = max(range(len(curves["val"])), key=lambda i: (curves["val"][i], i)) + 1
        if selected_epoch != expected:
            raise ValueError("Checkpoint was not selected by maximum validation balanced accuracy")
        runs.append(dict(label=label, epoch=case["epoch"], steps=steps, selected_epoch=selected_epoch,
            curves=curves, selected=selected, run_id=published["run_id"], results=str(results)))
    return runs, selected_rows, curve_rows, recording_rows, sources


def render_comparison(runs, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": "#263244", "text.color": "#172233",
        "axes.edgecolor": "#A6ADB7", "xtick.color": "#455163", "ytick.color": "#455163"})

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), layout="constrained")
    fig.suptitle("VB reward decoding by neuron features", fontsize=17, weight="bold")
    for ax, metric in zip(axes, ("binary_bacc", "auroc")):
        all_values = []
        for index, (run, color) in enumerate(zip(runs, COLORS)):
            values = run["selected"]["test"]["per_recording"][metric]
            values = np.array([values[rid] for rid in sorted(values)]) * 100
            score = run["selected"]["test"]["means"][f"test/avg_{metric}"] * 100
            all_values.extend(values)
            ax.scatter(index + np.linspace(-.16, .16, len(values)), values,
                       color="#9CA6B3", s=23, alpha=.55, linewidth=0, zorder=2)
            ax.scatter(index, score, color=color, s=110, edgecolor="white", linewidth=1.2, zorder=4)
            ax.annotate(f"{score:.2f}", (index, score), xytext=(0, 10), textcoords="offset points",
                        ha="center", color=color, fontsize=11, weight="bold", zorder=5)
        ax.axhline(50, color="#7B8694", linestyle="--", linewidth=1, zorder=1)
        ax.set(xticks=range(len(runs)), xticklabels=[r.get("label", f"E{r['epoch']}") for r in runs],
               xlim=(-.5, len(runs)-.5), ylim=(max(0, min(45, min(all_values)-5)), 104),
               xlabel="Embedding input", ylabel=f"Test {METRICS[metric].lower()} (%)",
               title=METRICS[metric])
        ax.grid(axis="y", alpha=.15)
        ax.set_axisbelow(True)
    axes[0].legend(handles=[
        Line2D([], [], marker="o", ls="", color="#9CA6B3", markersize=5, label="Test recording"),
        Line2D([], [], marker="o", ls="", color="#263244", markersize=8, label="Mean across recordings")],
        loc="lower left", frameon=False, fontsize=9)
    fig.savefig(output / "selected_test_performance.png", dpi=180, facecolor="white")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True)
    fig.subplots_adjust(left=.075, right=.985, bottom=.13, top=.76, wspace=.12)
    fig.suptitle("ZENITH reward-decoder learning curves", y=.98, fontsize=17, weight="bold")
    handles = []
    for ax, split, title in zip(axes, ("val", "test"), ("Validation", "Held-out test")):
        for run, color in zip(runs, COLORS):
            scores = np.array(run["curves"][split]) * 100
            line, = ax.plot(range(1, len(scores)+1), scores, color=color, linewidth=2,
                            label=run.get("label", f"NuCLR E{run['epoch']}"))
            selected = run["selected_epoch"]
            ax.scatter(selected, scores[selected-1], marker="D", s=55, color=color,
                       edgecolor="white", linewidth=.8, zorder=4)
            if split == "val":
                handles.append(line)
        ax.axhline(50, color="#7B8694", linestyle="--", linewidth=1)
        ax.set(xlim=(.5, 30.7), xticks=[1, 5, 10, 15, 20, 25, 30],
               xlabel="Decoder training epoch", title=title)
        ax.grid(alpha=.15)
        ax.set_axisbelow(True)
    values = [100*v for run in runs for split in ("val", "test") for v in run["curves"][split]]
    axes[0].set(ylim=(min(47, min(values)-3), max(values)+4), ylabel="Mean balanced accuracy (%)")
    handles.append(Line2D([], [], marker="D", ls="", color="#536174", markersize=6,
                          label="Validation-selected epoch"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.52, .91),
               ncol=3, frameon=False, fontsize=10)
    fig.savefig(output / "learning_curves.png", dpi=180, facecolor="white")
    plt.close(fig)


def write_comparison(config):
    from scripts.publish_output import publish_output

    runs, selected, curves, recordings, sources = load_comparison(config)
    output = Path(config["comparison_output"])
    output.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("selected_metrics.csv", selected), ("learning_curves.csv", curves),
                           ("selected_per_recording.csv", recordings)):
        with (output / filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    render_comparison(runs, output)
    published = publish_output(output, "zen_vb_reward_epoch_comparison",
        artifact_root=config["artifact_root"], inputs=[*sources, Path(__file__)])
    return dict(path=str(published), runs=[{k: r[k] for k in ("epoch", "selected_epoch", "run_id")}
                                          for r in runs])


def summarize_reference_runs(runs, plateau_start, validation_tolerance=.005):
    """Describe checkpoint sensitivity without selecting on held-out accuracy.

    The common post-warmup epoch range avoids comparing different training
    durations. Near-best epochs are selected using validation alone; their
    held-out range is descriptive, never a replacement checkpoint score.
    """
    if not runs or plateau_start < 1 or validation_tolerance < 0:
        raise ValueError("Need runs, a positive plateau start, and a nonnegative tolerance")
    common_end = min(len(run["curves"]["val"]) for run in runs)
    if common_end < plateau_start:
        raise ValueError("No shared post-warmup decoder epochs")
    rows = []
    for run in runs:
        val, held_out = run["curves"]["val"], run["curves"]["test"]
        selected = run["selected_epoch"] - 1
        expected = max(range(len(val)), key=lambda i: (val[i], i))
        if len(val) != len(held_out) or selected != expected:
            raise ValueError("Unequal histories or checkpoint not selected by validation")
        nearby = [i for i, value in enumerate(val) if value >= val[selected] - validation_tolerance]
        row = dict(encoder_epoch=run["epoch"], completed_decoder_epochs=len(val),
                   selected_decoder_epoch=selected+1, common_start_epoch=plateau_start,
                   common_end_epoch=common_end, validation_tolerance_pp=100*validation_tolerance,
                   near_best_epoch_count=len(nearby), near_best_first_epoch=min(nearby)+1,
                   near_best_last_epoch=max(nearby)+1)
        for split, values in (("validation", val), ("held_out", held_out)):
            common = values[plateau_start-1:common_end]
            row.update({f"{split}_selected_pct": 100*values[selected],
                        f"{split}_common_mean_pct": 100*mean(common),
                        f"{split}_common_epoch_sd_pp": 100*pstdev(common),
                        f"{split}_near_best_min_pct": 100*min(values[i] for i in nearby),
                        f"{split}_near_best_max_pct": 100*max(values[i] for i in nearby)})
        rows.append(row)
    return rows


def write_reference_analysis(config, output):
    from scripts.publish_output import publish_output

    runs, _, _, recordings, sources = load_comparison(config)
    cfg = OmegaConf.load(Path(runs[0]["results"]) / "config.yaml")
    rows = summarize_reference_runs(runs, plateau_start=int(cfg.lr.rise)+1)
    best = max(rows, key=lambda row: row["validation_selected_pct"])
    by_epoch = {run["epoch"]: run for run in runs}
    comparisons = []
    for row in rows:
        row["validation_gap_to_best_pp"] = best["validation_selected_pct"] - row["validation_selected_pct"]
        for split in ("val", "test"):
            reference = by_epoch[best["encoder_epoch"]]["selected"][split]["per_recording"]["binary_bacc"]
            values = by_epoch[row["encoder_epoch"]]["selected"][split]["per_recording"]["binary_bacc"]
            for rid in sorted(reference):
                comparisons.append(dict(encoder_epoch=row["encoder_epoch"],
                    reference_encoder_epoch=best["encoder_epoch"], split=split, recording_id=rid,
                    balanced_accuracy_pct=100*values[rid], reference_balanced_accuracy_pct=100*reference[rid],
                    difference_pp=100*(values[rid]-reference[rid])))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for filename, records in (("checkpoint_summary.csv", rows), ("paired_recordings.csv", comparisons)):
        with (output / filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    published = publish_output(output, "zen_vb_reference_checkpoint_analysis",
        artifact_root=config["artifact_root"], inputs=[*sources, Path(__file__)])
    return dict(path=str(published), highest_validation_encoder_epoch=best["encoder_epoch"],
                common_decoder_epochs=[rows[0]["common_start_epoch"], rows[0]["common_end_epoch"]],
                summaries=rows, reference_choice="pending user discussion",
                limitations=["One decoder seed per embedding checkpoint; no estimate of seed-to-seed uncertainty.",
                             "Epoch standard deviations describe the learning curve, not statistical confidence.",
                             "Near-best sensitivity uses a descriptive 0.5 percentage-point validation tolerance.",
                             "Held-out scores are reported at validation-selected checkpoints; no test-based selection."])
