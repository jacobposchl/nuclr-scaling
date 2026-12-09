"""Compare completed paired CCF reward runs using saved recording-level scores."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.artifacts.lifecycle import resolve_path
from scripts.publish_output import publish_output


PAIRS = (
    ("10M IBL-only", "zen_nuclr_ibl_e10",
     "runs/zen-ibl/nuclr-ibl-e10-reward-full-20261126/summary.json",
     "runs/zen-ibl-ccf/ibl-e10-reward-20261201-11412939/summary.json"),
    ("10M scaled", "zen_nuclr_scaled_e10",
     "runs/zen-ibl/reward-scaled-42m-e10-queue-20261126/scaled/summary.json",
     "runs/zen-ibl-ccf/scaled-e10-reward-20261201-11412939/summary.json"),
    ("42M wide", "zen_nuclr_42m_e10",
     "runs/zen-ibl/reward-scaled-42m-e10-queue-20261126/42m/summary.json",
     "runs/zen-ibl-ccf/42m-e10-reward-20261201-11412939/summary.json"),
)
REFERENCE = "runs/zen-ibl/zen-reference-reward-full-20261127/summary.json"
METRICS = (
    ("binary_bacc", "Balanced accuracy"),
    ("auroc", "AUROC"),
    ("binary_macro_aurpc", "Macro average precision"),
    ("binary_macrof1", "Macro F1"),
)
COLORS = {False: "#526D94", True: "#008B78"}


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_runs(root, preview=False, pair_specs=PAIRS):
    from omegaconf import OmegaConf

    sources, selected, trajectories, recordings, differences = {}, [], [], [], []
    expected_protocol = None

    def read(path, yaml=False):
        path = resolve_path(path, root=root / "artifacts")
        raw = path.read_bytes()
        sources[str(path.relative_to(root))] = hashlib.sha256(raw).hexdigest()
        return OmegaConf.to_container(OmegaConf.create(raw.decode()), resolve=True) if yaml else json.loads(raw)

    def load(label, preset, relative, ccf):
        nonlocal expected_protocol
        summary = read(root / relative)
        run = summary["runs"]["reward"]
        if summary["state"] != "complete" or run["state"] != "complete" or run["completed_epochs"] != 30:
            raise ValueError(f"Need a completed 30-epoch run: {relative}")
        if summary["unit_encoder"] != preset or summary["seed"] != 42 or summary["batch_size"] != 512:
            raise ValueError(f"Unexpected embedding preset or training settings: {relative}")
        folder = resolve_path(run["results"], root=root / "artifacts")
        protocol = read(folder / "protocol.json")
        if expected_protocol is None:
            expected_protocol = protocol
        elif protocol != expected_protocol:
            raise ValueError("Recording protocols differ")
        config = read(folder / "config.yaml", yaml=True)
        if bool(config.get("ccf")) != ccf:
            raise ValueError("CCF condition disagrees with the saved configuration")
        best = read(folder / "best.json")
        if best != run["best"]:
            raise ValueError("Selected checkpoint scores differ between summary and result")
        epoch = best["best_epoch_1based"]
        if epoch != best["best_epoch"] + 1:
            raise ValueError("Inconsistent decoder epoch numbering")
        curves, selected_scores = {}, {}
        for split in ("val", "test"):
            curves[split] = []
            for current in range(1, 31):
                scores = read(folder / f"{split}_epoch_{current:03d}.json")
                if scores["epoch"] != current or scores["split"] != split:
                    raise ValueError("Incorrect score file")
                for metric, _ in METRICS:
                    values = scores["per_recording"][metric]
                    if set(values) != set(protocol["recording_ids"][split]):
                        raise ValueError("Metric recording cohorts differ")
                    if not all(math.isfinite(v) and 0 <= v <= 1 for v in values.values()):
                        raise ValueError("Nonfinite or out-of-range metric")
                    score = scores["means"][f"{split}/avg_{metric}"]
                    if not math.isclose(score, mean(values.values()), abs_tol=1e-10):
                        raise ValueError("Saved score does not equal the recording mean")
                    trajectories.append(dict(variant=label, ccf=ccf, run_id=run["run_id"],
                                             split=split, epoch=current, metric=metric, score=score))
                    if current == epoch:
                        if not math.isclose(score, best[f"{split}/avg_{metric}"], abs_tol=1e-10):
                            raise ValueError("Selected metric does not match its epoch")
                        selected.append(dict(variant=label, ccf=ccf, run_id=run["run_id"], split=split,
                                             selected_epoch=epoch, metric=metric, score=score,
                                             recordings=len(values)))
                        recordings.extend(dict(variant=label, ccf=ccf, run_id=run["run_id"], split=split,
                                               selected_epoch=epoch, metric=metric, recording_id=rid,
                                               score=value) for rid, value in sorted(values.items()))
                curves[split].append(scores["means"][f"{split}/avg_binary_bacc"])
                if current == epoch:
                    selected_scores[split] = scores["means"]
        # The trainer updates the best checkpoint on ties, so the latest maximum wins.
        expected_epoch = max(range(1, 31), key=lambda e: (curves["val"][e - 1], e))
        if expected_epoch != epoch:
            raise ValueError("Checkpoint was not selected by maximum validation balanced accuracy")
        return dict(label=label, ccf=ccf, run_id=run["run_id"], epoch=epoch, config=config,
                    embeddings=read(folder / "embeddings.json"), curves=curves,
                    selected=selected_scores, summary=relative)

    pairs, omitted = [], []
    for label, preset, without, with_ccf in pair_specs:
        path = resolve_path(root / with_ccf, root=root / "artifacts")
        if preview and (not path.exists() or json.loads(path.read_text()).get("state") != "complete"):
            omitted.append(label)
            continue
        off, on = load(label, preset, without, False), load(label, preset, with_ccf, True)
        if off["embeddings"] != on["embeddings"]:
            raise ValueError(f"Embedding payloads differ within {label}")
        for key in ("task", "dataset", "seed", "batch_size", "num_epochs", "lr", "wd", "grad_clip",
                    "train_transform", "eval_transform", "model_ema", "precision", "unit_encoder_train",
                    "unit_encoder_window_gap", "val", "test"):
            if off["config"][key] != on["config"][key]:
                raise ValueError(f"Paired training settings differ: {label}, {key}")
        for key, value in off["config"]["decoder"].items():
            if key != "_target_" and on["config"]["decoder"].get(key) != value:
                raise ValueError(f"Reference decoder setting changed: {label}, {key}")
        pairs.append((off, on))
        for split in ("val", "test"):
            for metric, _ in METRICS:
                key = f"{split}/avg_{metric}"
                differences.append(dict(variant=label, split=split, metric=metric,
                                        without_ccf=off["selected"][split][key],
                                        with_ccf=on["selected"][split][key],
                                        change=on["selected"][split][key] - off["selected"][split][key]))
    if not pairs:
        raise ValueError("No completed CCF pairs")
    ccf_settings = [on["config"]["ccf"] for _, on in pairs]
    wavelengths = [on["config"]["decoder"]["ccf_wavelengths_um"] for _, on in pairs]
    if any(value != ccf_settings[0] for value in ccf_settings) or any(value != wavelengths[0] for value in wavelengths):
        raise ValueError("Coordinate source, masking policy or wavelengths differ across CCF runs")
    reference = load("ZEN reference", "zen_reference", REFERENCE, False)
    return pairs, reference, selected, trajectories, recordings, differences, sources, omitted


def render(pairs, reference, output, preview, encoder_caption=None, stopping_caption=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import numpy as np

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "text.color": "#203044", "axes.labelcolor": "#3F4E60",
                         "axes.edgecolor": "#C8D0D9", "svg.fonttype": "none"})

    def style(ax):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=0, pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#DEE4EA", linewidth=.7)

    def save(fig, stem):
        for extension in ("png", "pdf", "svg"):
            fig.savefig(output / f"{stem}.{extension}", dpi=180, facecolor="white")
        plt.close(fig)

    suffix = " — completed-pairs preview" if preview else ""
    labels = [off["label"] for off, _ in pairs] + ["ZEN reference"]
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.subplots_adjust(left=.14, right=.965, top=.79, bottom=.15, wspace=.43, hspace=.45)
    fig.text(.05, .955, "IBL reward decoding: with and without CCF" + suffix, fontsize=20, weight="bold")
    fig.text(.05, .912, "Test scores at each run’s validation-selected checkpoint · 30 decoder epochs", fontsize=13)
    fig.legend([Line2D([], [], marker="o", color=COLORS[False], ls="", markersize=8),
                Line2D([], [], marker="D", color=COLORS[True], ls="", markersize=7)],
               ["Without CCF", "With CCF"], ncol=2, loc="upper center", bbox_to_anchor=(.5, .88), frameon=False)
    for ax, (metric, title) in zip(axes.flat, METRICS):
        style(ax)
        key = f"test/avg_{metric}"
        values = [100 * run["selected"]["test"][key] for pair in pairs for run in pair]
        values.append(100 * reference["selected"]["test"][key])
        lo, hi = min(values), max(values)
        padding = max(1.0, (hi - lo) * .15)
        for i, (off, on) in enumerate(pairs):
            scores = [100 * run["selected"]["test"][key] for run in (off, on)]
            ax.plot(scores, [i, i], color="#BCC6D1", lw=2, zorder=1)
            for score, condition, offset in zip(scores, (False, True), (13, -16)):
                ax.scatter(score, i, color=COLORS[condition], marker="D" if condition else "o", s=70, zorder=3)
                ax.annotate(f"{score:.2f}", (score, i), xytext=(0, offset), textcoords="offset points",
                            ha="center", va="center", fontsize=10, color=COLORS[condition])
        y, score = len(pairs), values[-1]
        ax.scatter(score, y, color="#8B939E", s=70, zorder=3)
        ax.annotate(f"{score:.2f} · CCF not run", (score, y), xytext=(0, 13), textcoords="offset points",
                    ha="center", fontsize=9, color="#687584")
        ax.set(yticks=range(len(labels)), yticklabels=labels, ylim=(len(labels)-.45, -.6),
               xlim=(lo-padding, hi+padding), xlabel="Score × 100 (zoomed axis)")
        ax.set_title(title, loc="left", fontsize=14, pad=13)
    fig.text(.05, .087, "Each point is an unweighted mean across the same 29 test recordings. Higher is better. Seed 42 only; no uncertainty estimates.", fontsize=10.5)
    fig.text(.05, .055, encoder_caption or "Our three variants use encoder E10. Scaled = VB + VC + IBL pretraining; the original ZEN encoder uses its reference checkpoint.", fontsize=10.5)
    fig.text(.05, .023, "Our encoder pretraining included decoder-held-out recordings. E10 does not equate pretraining updates or compute across variants.", fontsize=10.5)
    save(fig, "zen_reward_ccf_selected_test")

    changes = np.array([[100 * (on["selected"]["test"][f"test/avg_{metric}"] - off["selected"]["test"][f"test/avg_{metric}"])
                         for metric, _ in METRICS] for off, on in pairs])
    extent = max(1., float(np.abs(changes).max()))
    fig, ax = plt.subplots(figsize=(11.5, 5.5))
    fig.subplots_adjust(left=.19, right=.91, top=.78, bottom=.25)
    im = ax.imshow(changes, cmap="RdBu", vmin=-extent, vmax=extent, aspect="auto")
    ax.set(xticks=range(4), xticklabels=[title.replace("Macro average precision", "Macro average\nprecision") for _, title in METRICS],
           yticks=range(len(pairs)), yticklabels=[off["label"] for off, _ in pairs])
    ax.tick_params(length=0, pad=12)
    for i in range(len(pairs)):
        for j in range(4):
            ax.text(j, i, f"{changes[i,j]:+.2f}", ha="center", va="center", fontsize=17, weight="bold",
                    color="white" if abs(changes[i,j]) > extent*.6 else "#203044")
    fig.colorbar(im, ax=ax, fraction=.045, pad=.04, label="Change in score × 100")
    fig.text(.04, .94, "Change from adding CCF" + suffix, fontsize=21, weight="bold")
    fig.text(.04, .87, "With CCF − without CCF · test scores at validation-selected checkpoints", fontsize=12)
    fig.text(.04, .08, "Positive values favor CCF. Differences are descriptive: one training seed per condition, with no significance test.", fontsize=10.5)
    save(fig, "zen_reward_ccf_changes")

    fig, axes = plt.subplots(2, len(pairs), figsize=(5 * len(pairs), 8.5), sharex=True, sharey=True, squeeze=False)
    fig.subplots_adjust(left=.07, right=.98, top=.79, bottom=.15, wspace=.14, hspace=.25)
    for j, pair in enumerate(pairs):
        for i, split in enumerate(("val", "test")):
            ax = axes[i,j]
            style(ax)
            for run in pair:
                values = [100 * value for value in run["curves"][split]]
                ax.plot(range(1, 31), values, color=COLORS[run["ccf"]], lw=2)
                ax.scatter(run["epoch"], values[run["epoch"]-1], color=COLORS[run["ccf"]],
                           marker="D", edgecolor="white", linewidth=.7, s=60, zorder=4)
            ax.axhline(50, color="#A4AFBA", ls="--", lw=1)
            ax.set(xlim=(.5,30.5), ylim=(47,92), xticks=[1,5,10,15,20,25,30])
            if i == 0:
                ax.set_title(pair[0]["label"], fontsize=13, pad=12)
            if j == 0:
                ax.set_ylabel(("Validation" if split == "val" else "Test") + " balanced accuracy (%)")
            if i == 1:
                ax.set_xlabel("Decoder epoch")
    fig.text(.07, .95, "Reward decoding learning curves" + suffix, fontsize=21, weight="bold")
    fig.text(.07, .90, "Diamonds mark each condition’s validation-selected checkpoint", fontsize=12)
    fig.legend([Line2D([], [], color=COLORS[c], lw=3) for c in (False, True)], ["Without CCF", "With CCF"],
               ncol=2, loc="upper center", bbox_to_anchor=(.5, .87), frameon=False)
    fig.text(.07, .07, "40 validation recordings · 29 test recordings · test curves are descriptive and were not used for checkpoint selection.", fontsize=10.5)
    fig.text(.07, .025, stopping_caption or "All runs completed 30 epochs. CCF early stopping was disabled for scaled 10M and 42M; each pair shares its embedding payloads and recording split.", fontsize=10)
    save(fig, "zen_reward_ccf_learning_curves")


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-job-id", required=True)
    parser.add_argument("--preview-completed-pairs", action="store_true")
    parser.add_argument("--pairs-json", type=Path, help="Explicit comparison pairs and figure captions")
    args = parser.parse_args()
    if os.environ.get("SLURM_JOB_ID") != args.expected_job_id or not os.environ.get("SLURM_STEP_ID"):
        parser.error("Use the specified existing allocation")
    root, output = args.project_root.resolve(), args.output.resolve()
    specification = json.loads(args.pairs_json.read_text()) if args.pairs_json else {}
    pair_specs = specification.get("pairs", PAIRS)
    if not pair_specs or any(len(pair) != 4 for pair in pair_specs):
        raise ValueError("Each pair requires label, preset, no-CCF summary, and CCF summary")
    pairs, reference, selected, trajectories, recordings, differences, sources, omitted = load_runs(root, args.preview_completed_pairs, pair_specs)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "selected_metrics.csv", selected)
    write_csv(output / "learning_curves.csv", trajectories)
    write_csv(output / "selected_per_recording.csv", recordings)
    write_csv(output / "ccf_changes.csv", differences)
    render(pairs, reference, output, args.preview_completed_pairs,
           specification.get("encoder_caption"), specification.get("stopping_caption"))
    runs = [run for pair in pairs for run in pair] + [reference]
    provenance = dict(state="complete", preview=args.preview_completed_pairs, omitted_pairs=omitted,
                      job_id=args.expected_job_id, task="reward", decoder_epochs=30, seed=42,
                      selection="Latest maximum of mean validation balanced accuracy",
                      aggregation="Unweighted mean of per-recording scores", validation_recordings=40, test_recordings=29,
                      runs=[{k:r[k] for k in ("label", "ccf", "run_id", "epoch", "summary")} for r in runs],
                      sources_sha256=sources, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      pair_specification=specification,
                      checks="Completed runs, matching protocols and paired embeddings, shared training settings, finite scores, recomputed means, validation-only checkpoint selection",
                      limitations=["Single seed; no uncertainty or significance estimates",
                                   "Encoder pretraining included decoder-held-out recordings",
                                   "Equal encoder epochs do not match training updates or compute",
                                   "Original ZEN reference has no CCF run"],
                      early_stopping=[dict(variant=r["label"], ccf=r["ccf"], settings=r["config"]["early_stopping"]) for r in runs])
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    output = publish_output(output, "plot_zen_ccf_comparison", artifact_root=root / "artifacts",
                            inputs=[root / path for path in sources])
    print(json.dumps({"state":"complete", "output":str(output), "pairs":len(pairs), "preview":args.preview_completed_pairs}, indent=2))


if __name__ == "__main__":
    main()
