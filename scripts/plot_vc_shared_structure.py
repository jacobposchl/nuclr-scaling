"""Render the three-panel VC shared-structure figure from saved metrics only."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.artifacts.lifecycle import resolve_path
from scripts.publish_output import publish_output

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.metrics = resolve_path(args.metrics)
    rows = list(csv.DictReader(args.metrics.open()))
    epochs = [5, 10, 15, 20, 25, 30]
    panels = [
        ("VB-only 10.5M", "IBL-only 10.5M", "VB-only vs IBL-only", "VC unseen by both encoders"),
        ("IBL-only 10.5M", "Joint 42M", "IBL-only vs joint", "VC seen by joint encoder only"),
        ("VB-only 10.5M", "Joint 42M", "VB-only vs joint", "VC seen by joint encoder only"),
    ]
    styles = [
        ("raw", "Original embeddings", "#2459A6", "-", "o"),
        ("session_rate_residual", "Session + firing-rate adjusted", "#11867C", "--", "s"),
    ]
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelsize": 11, "axes.titleweight": "bold",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    })
    fig, axes = plt.subplots(1, 3, figsize=(12, 5.1), sharex=True, sharey=True)
    selected = []
    for i, (ax, (a, b, title, exposure)) in enumerate(zip(axes, panels)):
        ax.text(-.10, 1.09, "ABC"[i], transform=ax.transAxes,
                fontsize=15, fontweight="bold", va="bottom")
        ax.set_title(title, loc="left", fontsize=12, pad=28)
        ax.text(0, 1.035, exposure, transform=ax.transAxes, color="#555555", fontsize=9)
        for mode, label, color, linestyle, marker in styles:
            subset = sorted((r for r in rows if r["mode"] == mode
                             and {r["encoder_a"], r["encoder_b"]} == {a, b}),
                            key=lambda r: int(r["epoch"]))
            assert [int(r["epoch"]) for r in subset] == epochs
            assert all(int(r["neurons"]) == 39376 and int(r["sessions"]) == 57 for r in subset)
            values = [float(r["linear_cka"]) for r in subset]
            assert all(0 <= v <= 1 for v in values)
            ax.plot(epochs, values, color=color, linestyle=linestyle, marker=marker,
                    linewidth=2.3, markersize=5.5, label=label, zorder=3)
            selected.extend(subset)
            if mode == "raw":
                ax.plot(epochs, [float(r["within_session_shuffle_cka"]) for r in subset],
                        color="#8A8A8A", linestyle=":", linewidth=1.8, zorder=2)
        ax.set_xlim(3.8, 31.2)
        ax.set_ylim(0, 1)
        ax.set_xticks(epochs)
        ax.set_yticks([0, .2, .4, .6, .8, 1])
        ax.set_xlabel("Pretraining epoch", labelpad=8)
        ax.grid(axis="y", color="#E5E8EB", linewidth=.8)
        ax.tick_params(axis="both", length=3, color="#777777")
        ax.spines["left"].set_color("#AAAAAA")
        ax.spines["bottom"].set_color("#AAAAAA")
    axes[0].set_ylabel("Embedding similarity (linear CKA)", labelpad=9)
    fig.suptitle("Shared structure in VC embeddings across pretraining", x=.065, y=.975,
                 ha="left", fontsize=16, fontweight="bold")
    fig.text(.065, .911, "Same 39,376 neurons from 57 VC recordings compared across encoders",
             color="#555555", fontsize=10.5)
    handles = [Line2D([], [], color=color, linestyle=ls, marker=marker, linewidth=2.3,
                      markersize=5, label=label) for _, label, color, ls, marker in styles]
    handles.append(Line2D([], [], color="#8A8A8A", linestyle=":", linewidth=1.8,
                          label="Within-session identity shuffle"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.51, .078),
               ncol=3, frameon=False, fontsize=9.5, handlelength=2.8, columnspacing=2)
    fig.text(.065, .035, "VB-only and IBL-only: 10.5M parameters each. Joint (VB + VC + IBL): 42M parameters.",
             fontsize=9, color="#555555")
    fig.subplots_adjust(left=.065, right=.985, bottom=.24, top=.75, wspace=.19)
    args.output.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(args.output / f"vc_shared_structure.{ext}", dpi=240, facecolor="white")
    plt.close(fig)
    with (args.output / "plotted_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(selected)
    caption = (
        "Shared structure in VC embeddings across pretraining. Linear centered kernel "
        "alignment (CKA) compares matched neuron embeddings from VB-only and IBL-only "
        "encoders (A), IBL-only and joint encoders (B), and VB-only and joint encoders (C), "
        "at epochs 5, 10, 15, 20, 25, and 30. All comparisons use the same 39,376 "
        "positive-firing-rate neurons across 57 VC recordings (57 animals). Blue: original "
        "embeddings. Dashed teal: session means and a global linear effect of within-session "
        "centered log(1 + firing rate) removed from each embedding space. Dotted gray: "
        "original-embedding CKA after one fixed shuffle of neuron identities within sessions; "
        "this is a descriptive reference, not a significance test. CKA ranges from 0 to 1 "
        "and accommodates different embedding dimensions without fitting an alignment. "
        "The VB-only and IBL-only encoders have 10.5M parameters and 256-dimensional "
        "embeddings; the joint encoder has 42M parameters and 512-dimensional embeddings. "
        "VC was unseen during VB-only and IBL-only pretraining, but included in joint "
        "pretraining. One VC recording containing 634 neurons with zero saved firing rate "
        "throughout the extraction windows was excluded consistently. Values describe "
        "these fixed trained encoders; no error bars or replication across training seeds "
        "are available. Differences involving joint pretraining cannot isolate training-data "
        "effects from model-size effects.\n"
    )
    (args.output / "caption.txt").write_text(caption)
    (args.output / "provenance.json").write_text(json.dumps({
        "source_metrics": str(args.metrics.resolve()),
        "source_sha256": hashlib.sha256(args.metrics.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "panel_order": [p[2] for p in panels],
        "epochs": epochs, "plotted_metric_rows": len(selected),
        "note": "Rendering saved metrics only; no embeddings recomputed.",
    }, indent=2) + "\n")
    args.output = publish_output(args.output, "plot_vc_shared_structure", inputs=[args.metrics])
    print(json.dumps({"output": str(args.output), "metric_rows": len(selected), "status": "complete"}))


if __name__ == "__main__":
    main()
