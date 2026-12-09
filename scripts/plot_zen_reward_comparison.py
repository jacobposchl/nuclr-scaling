"""Plot the four completed ZEN reward runs using only saved JSON scores.

No model loading, inference, fitting, or resampling is performed.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.artifacts.lifecycle import resolve_path
from scripts.publish_output import publish_output


ROOT = Path(__file__).resolve().parents[1]
RUNS = (
    ("IBL-only · E10", "#2877B5", "nuclr-ibl-e10-reward-full-20261126/summary.json"),
    ("Scaled · E10", "#199781", "reward-scaled-42m-e10-queue-20261126/scaled/summary.json"),
    ("Scaled 42M · E10", "#D77928", "reward-scaled-42m-e10-queue-20261126/42m/summary.json"),
    ("ZEN reference", "#8062AD", "zen-reference-reward-full-20261127/summary.json"),
)
METRICS = (
    ("binary_bacc", "Balanced accuracy", "Primary metric"),
    ("auroc", "AUROC", "Ranking performance"),
    ("binary_macro_aurpc", "Macro average precision", "Precision–recall performance"),
    ("binary_macrof1", "Macro F1", "Thresholded performance"),
)


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_runs():
    sources, runs, selected_rows, curve_rows, recording_rows = {}, [], [], [], []
    expected_protocol, cohorts = None, {}

    def read(path):
        path = resolve_path(path, root=ROOT / "artifacts")
        raw = path.read_bytes()
        sources[str(path.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    for label, color, relative in RUNS:
        summary = read(ROOT / "runs/zen-ibl" / relative)
        run = summary["runs"]["reward"]
        assert summary["state"] == run["state"] == "complete"
        assert summary["seed"] == 42 and summary["batch_size"] == 512
        assert run["completed_epochs"] == 30
        result_dir = resolve_path(run["results"], root=ROOT / "artifacts")
        protocol = read(result_dir / "protocol.json")
        if expected_protocol is None:
            expected_protocol = protocol
        else:
            assert protocol == expected_protocol, "Decoder protocols differ"
        best = read(result_dir / "best.json")
        epoch = best["best_epoch_1based"]
        assert epoch == best["best_epoch"] + 1
        selected, curves = {}, {}
        for split in ("val", "test"):
            curves[split] = []
            for current_epoch in range(1, 31):
                scores = read(result_dir / f"{split}_epoch_{current_epoch:03d}.json")
                assert scores["epoch"] == current_epoch and scores["split"] == split
                for metric, title, _ in METRICS:
                    values = scores["per_recording"][metric]
                    assert values and all(math.isfinite(v) and 0 <= v <= 1 for v in values.values())
                    ids = set(values)
                    if split not in cohorts:
                        cohorts[split] = ids
                    assert ids == cohorts[split] == set(protocol["recording_ids"][split])
                    score = scores["means"][f"{split}/avg_{metric}"]
                    assert math.isclose(mean(values.values()), score, abs_tol=1e-10)
                    curve_rows.append(dict(variant=label, run_id=run["run_id"], split=split,
                                           decoder_epoch=current_epoch, metric=metric, score=score))
                    if current_epoch == epoch:
                        assert math.isclose(score, best[f"{split}/avg_{metric}"], abs_tol=1e-10)
                        selected_rows.append(dict(variant=label, run_id=run["run_id"], split=split,
                                                 selected_decoder_epoch=epoch, metric=metric,
                                                 score=score, recordings=len(values)))
                        recording_rows.extend(dict(variant=label, run_id=run["run_id"], split=split,
                                                   selected_decoder_epoch=epoch, metric=metric,
                                                   recording_id=rid, score=value)
                                              for rid, value in sorted(values.items()))
                curves[split].append(scores["means"][f"{split}/avg_binary_bacc"])
                if current_epoch == epoch:
                    selected[split] = scores
            assert len(curves[split]) == 30
        assert math.isclose(curves["val"][epoch - 1], max(curves["val"]), abs_tol=1e-10)
        runs.append(dict(label=label, color=color, epoch=epoch, selected=selected, curves=curves,
                         run_id=run["run_id"], summary=str((ROOT / "runs/zen-ibl" / relative).relative_to(ROOT))))
    return runs, selected_rows, curve_rows, recording_rows, sources


def style_axis(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=0, pad=8)
    ax.set_axisbelow(True)


def save(fig, output, stem):
    for extension in ("png", "pdf", "svg"):
        fig.savefig(output / f"{stem}.{extension}", dpi=170, facecolor="white")


def render(runs, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.labelcolor": "#354254", "text.color": "#182638",
                         "axes.edgecolor": "#C5CDD5", "xtick.color": "#536174",
                         "ytick.color": "#354254", "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9))
    fig.subplots_adjust(left=.18, right=.96, top=.80, bottom=.16, wspace=.65, hspace=.52)
    fig.text(.06, .95, "Reward decoding across four embedding variants", fontsize=21, weight="bold")
    fig.text(.06, .905, "Test scores at each run’s validation-selected checkpoint", fontsize=14)
    fig.text(.06, .866, "Same 29 test recordings · recording-averaged scores · higher is better", color="#536174")
    for ax, (metric, title, subtitle) in zip(axes.flat, METRICS):
        style_axis(ax)
        ax.grid(axis="x", alpha=.17)
        for i, run in enumerate(runs):
            score = run["selected"]["test"]["means"][f"test/avg_{metric}"] * 100
            ax.scatter(score, i, s=105, color=run["color"], zorder=3)
            ax.annotate(f"{score:.2f}", (score, i), xytext=(10, 0), textcoords="offset points",
                        va="center", color=run["color"], fontsize=12, weight="bold")
        ax.set(yticks=range(4), yticklabels=[r["label"] for r in runs],
               ylim=(3.6, -.6), xlim=(75, 97), xticks=[75, 80, 85, 90, 95], xlabel="Score × 100")
        ax.set_title(f"{title}\n{subtitle}", loc="left", pad=14, fontsize=13)
    fig.text(.06, .085, "Selected decoder epochs: IBL-only 28 · Scaled 22 · Scaled 42M 30 · ZEN reference 22.", fontsize=10.5)
    fig.text(.06, .052, "Zoomed score axes. One seed (42) per variant; differences are descriptive, without uncertainty estimates.", fontsize=10.5)
    fig.text(.06, .019, "Scaled = VB + VC + IBL pretraining. Our encoders saw held-out recordings without behavior labels.", fontsize=10.5)
    save(fig, output, "zen_reward_selected_test")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.7), sharey=True)
    fig.subplots_adjust(left=.075, right=.975, top=.72, bottom=.21, wspace=.12)
    fig.text(.075, .94, "How reward decoding improves during training", fontsize=21, weight="bold")
    fig.text(.075, .885, "Balanced accuracy · 30 decoder epochs · diamonds mark validation-selected epochs", fontsize=12)
    for ax, split, title in zip(axes, ("val", "test"), ("Validation · 40 recordings", "Test · 29 recordings")):
        style_axis(ax)
        ax.grid(alpha=.17)
        for run in runs:
            scores = [100 * value for value in run["curves"][split]]
            ax.plot(range(1, 31), scores, color=run["color"], lw=2.1)
            ax.scatter(run["epoch"], scores[run["epoch"] - 1], marker="D", s=65,
                       color=run["color"], edgecolor="white", linewidth=.9, zorder=4)
        ax.axhline(50, color="#8B95A2", ls="--", lw=1)
        ax.set(xlim=(.5, 30.7), ylim=(47, 92), xticks=[1, 5, 10, 15, 20, 25, 30],
               xlabel="Decoder training epoch", title=title)
    axes[0].set_ylabel("Mean balanced accuracy (%)")
    fig.legend([Line2D([0], [0], color=r["color"], lw=3) for r in runs],
               [r["label"] for r in runs], loc="upper center", bbox_to_anchor=(.52, .84),
               ncol=4, frameon=False)
    fig.text(.075, .105, "Checkpoints are selected using validation only; the test curves are descriptive. Dashed line: 50% chance level.", fontsize=10.5)
    fig.text(.075, .062, "E10 in the legend denotes encoder pretraining epoch; the x-axis counts decoder training epochs.", fontsize=10.5)
    fig.text(.075, .019, "Frozen neuron embeddings + one second of spikes. One seed per variant; identical decoder recording splits.", fontsize=10.5)
    save(fig, output, "zen_reward_learning_curves")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/.working/analysis/zen-reward-four-variants-20261130")
    args = parser.parse_args()
    runs, selected, curves, recordings, sources = load_runs()
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "selected_metrics.csv", selected)
    write_csv(args.output / "learning_curves.csv", curves)
    write_csv(args.output / "selected_per_recording.csv", recordings)
    render(runs, args.output)
    manifest = dict(task="reward", selection="Maximum mean validation balanced accuracy; one-based epochs",
                    aggregation="Unweighted mean of per-recording metrics", seed=42, decoder_epochs=30,
                    validation_recordings=40, test_recordings=29,
                    runs=[{k: r[k] for k in ("label", "run_id", "epoch", "summary")} for r in runs],
                    sources_sha256=sources,
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    checks="Identical protocols and recording IDs; finite scores; means recomputed; best epoch and all selected metrics verified",
                    limitations=["Single seed; no uncertainty or significance estimates",
                                 "Our encoder pretraining and extraction included decoder-held-out recordings",
                                 "Encoder E10 does not match pretraining compute across variants"])
    (args.output / "provenance.json").write_text(json.dumps(manifest, indent=2) + "\n")
    args.output = publish_output(args.output, "plot_zen_reward_comparison", artifact_root=ROOT / "artifacts",
                                 inputs=[ROOT / path for path in sources])
    print(json.dumps(dict(output=str(args.output.resolve()), runs=len(runs),
                          selected_metric_rows=len(selected), curve_rows=len(curves),
                          per_recording_rows=len(recordings), checks="passed"), indent=2))


if __name__ == "__main__":
    main()
