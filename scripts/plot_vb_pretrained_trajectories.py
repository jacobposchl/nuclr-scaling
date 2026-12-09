"""Publish a VB-pretrained subset of the completed plain-logistic trajectories."""

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.artifacts.store import ArtifactStore, file_digest, write_json
from src.artifacts.tracking import read_receipt, tracked_execution

SOURCE = "42b135974cafc7a7407361c3e0822727d931472169b263c2234ed00999e750ce"
VARIANTS = {
    "1s30rxzc": ("VB-only 10.5M", "#df8b21"),
    "g3lr7ziv": ("Joint 10.5M", "#259d8c"),
    "xf6qqqr7": ("Joint 42M", "#277bb5"),
}
TASKS = {
    "VB_cell_type": "VB cell type · SST / VIP",
    "VB_region": "VB brain regions · Beryl",
    "IBL_region": "IBL brain regions · Beryl",
}
EPOCHS = list(range(5, 31, 5))
METRICS = {"balanced_accuracy": "Balanced accuracy (%)", "macro_f1": "Macro F1 (%)"}


def read_csv(path):
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


def render(stage, rows, controls):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "svg.fonttype": "none", "pdf.fonttype": 42})
    for metric, ylabel in METRICS.items():
        fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
        for ax, (task, title) in zip(axes, TASKS.items()):
            for run_id, (label, color) in VARIANTS.items():
                points = sorted((r for r in rows if r["run_id"] == run_id and r["task"] == task),
                                key=lambda r: int(r["epoch"]))
                x = [int(r["epoch"]) for r in points]
                y = [100 * float(r[metric]) for r in points]
                line, = ax.plot(x, y, "-o", color=color, linewidth=2.3, markersize=5, label=label)
                assert list(line.get_xdata()) == x and list(line.get_ydata()) == y
            rate = next(r for r in controls if r["task"] == task)
            ax.axhline(100 * float(rate[metric]), color="#777777", ls=":", lw=1.5,
                       label="Firing rate only")
            cohort = next(r for r in rows if r["task"] == task)
            ax.set_title(title + f'\n{cohort["eval_classes"]} classes · '
                         f'{int(cohort["eval_neurons"]):,} neurons · {cohort["eval_animals"]} eval animals',
                         fontsize=12)
            ax.set(xlabel="Encoder pretraining epoch", ylabel=ylabel, xticks=EPOCHS, xlim=(4, 31))
            ax.grid(axis="y", alpha=.2)
            assert len(ax.lines) == 4
        handles, labels = axes[0].get_legend_handles_labels()
        assert labels == [v[0] for v in VARIANTS.values()] + ["Firing rate only"]
        fig.legend(handles, labels, loc="lower center", ncol=4,
                   bbox_to_anchor=(.5, .025), frameon=False)
        fig.suptitle("Inductive NuCLR · variants pretrained on VB", fontsize=15, y=.98)
        fig.text(.5, .91, "Plain logistic regression · raw embeddings · C=1 · no class weighting",
                 ha="center", fontsize=11, color="#444444")
        fig.tight_layout(rect=(0, .12, 1, .89))
        for ext in ("png", "pdf", "svg"):
            fig.savefig(stage / f"trajectories_{metric}.{ext}", dpi=180)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID") or not os.environ.get("SLURM_STEP_ID"):
        raise RuntimeError("Run plotting inside the authorized Slurm CPU step.")
    args.work.mkdir(parents=True, exist_ok=True)
    import matplotlib

    store = ArtifactStore(ROOT / "artifacts")
    source = store.path("analyses", SOURCE)
    manifest = store.read("analyses", SOURCE, verify=False)
    consumed = ("metrics.csv", "rate_metrics.csv", "validation.json")
    for name in consumed:
        if file_digest(source / name) != manifest["files"][name]:
            raise ValueError(f"Source checksum mismatch: {name}")
    fields, all_rows = read_csv(source / "metrics.csv")
    rows = [r for r in all_rows if r["run_id"] in VARIANTS]
    _, controls = read_csv(source / "rate_metrics.csv")
    expected = {(run, task, epoch) for run in VARIANTS for task in TASKS for epoch in EPOCHS}
    actual = {(r["run_id"], r["task"], int(r["epoch"])) for r in rows}
    assert len(rows) == len(expected) == 54 and actual == expected
    assert len(controls) == 3 and {r["task"] for r in controls} == set(TASKS)
    cohort_fields = ("train_neurons", "train_animals", "train_classes", "eval_neurons",
                     "eval_animals", "eval_classes", "eligible_eval_neurons", "unsupported_eval_neurons")
    for task in TASKS:
        assert len({tuple(r[k] for k in cohort_fields) for r in rows + controls if r["task"] == task}) == 1
    for row in rows + controls:
        for metric in METRICS:
            assert 0 <= float(row[metric]) <= 1
    source_validation = json.loads((source / "validation.json").read_text())
    assert source_validation["all_converged"]
    classifier = manifest["recipe"]["classifier"]
    assert classifier["scaling"] == "none" and classifier["C"] == 1 and classifier["class_weight"] is None
    recipe = {
        "operation": "plot_vb_pretrained_inductive_trajectories", "source_analysis": SOURCE,
        "source_file_sha256": {name: manifest["files"][name] for name in consumed},
        "variants": VARIANTS, "tasks": TASKS, "epochs": EPOCHS,
        "classifier": classifier, "metrics": list(METRICS),
        "refit": False, "source_code_sha256": file_digest(__file__),
        "matplotlib": matplotlib.__version__, "formats": ["png", "pdf", "svg"],
    }
    provenance = {
        "started_at": datetime.now(timezone.utc).isoformat(), "host": socket.gethostname(),
        "command": sys.argv, "python": sys.version, "matplotlib": matplotlib.__version__,
        "resources": {k: os.environ.get(k) for k in ("SLURM_JOB_ID", "SLURM_STEP_ID", "SLURM_CPUS_PER_TASK")},
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "code_snapshot": "plot_vb_pretrained_trajectories.py", "recipe": recipe,
    }
    status = {"computation": "running", "wandb": "pending", "provenance": provenance}
    write_json(args.work / "status.json", status)
    try:
        with tracked_execution(store, "figure_refinement", recipe,
                               name="Inductive trajectories · VB-pretrained variants",
                               group="inductive_decoding_trajectories") as run:
            with store.build("analyses", recipe, label="Plain logistic trajectories · VB-pretrained variants",
                             parents=[{"kind": "analyses", "id": SOURCE}]) as (stage, artifact_id):
                if stage is not None:
                    with (stage / "metrics.csv").open("w", newline="") as stream:
                        writer = csv.DictWriter(stream, fieldnames=fields)
                        writer.writeheader()
                        writer.writerows(rows)
                    assert read_csv(stage / "metrics.csv")[1] == rows
                    shutil.copy2(source / "rate_metrics.csv", stage / "rate_metrics.csv")
                    shutil.copy2(__file__, stage / "plot_vb_pretrained_trajectories.py")
                    shutil.copy2(source / "validation.json", stage / "source_validation.json")
                    render(stage, rows, controls)
                    write_json(stage / "provenance.json", provenance)
                    write_json(stage / "validation.json", {
                        "source_consumed_file_hashes_verified": True, "selected_records": len(rows),
                        "scores_unchanged": True, "cohort_counts_unchanged": True,
                        "plotted_coordinates_match_saved_scores": True, "refitted_decoders": 0,
                        "all_expected_variant_task_epoch_combinations": True,
                        "source_full_payload_rehashed": False,
                    })
            output = store.path("analyses", artifact_id)
            store.read("analyses", artifact_id, verify=True)
            receipt = read_receipt(store, "analyses", artifact_id) or {}
            status.update(computation="completed", artifact_id=artifact_id, output=str(output),
                          wandb=receipt.get("state", "pending"),
                          wandb_payload_complete=receipt.get("remote_payload_complete", False),
                          run_url=receipt.get("producer_run_url"))
            if run is not None:
                import wandb
                run.log({metric: wandb.Image(str(output / f"trajectories_{metric}.png")) for metric in METRICS})
    except BaseException as exc:
        status.update(failure=type(exc).__name__ + ": " + str(exc))
        if status["computation"] != "completed":
            status["computation"] = "failed"
        raise
    finally:
        status["finished_at"] = datetime.now(timezone.utc).isoformat()
        write_json(args.work / "status.json", status)
    print(json.dumps({k: v for k, v in status.items() if k != "provenance"}, indent=2))


if __name__ == "__main__":
    main()
