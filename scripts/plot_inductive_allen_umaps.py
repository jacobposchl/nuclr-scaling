"""Fit independent UMAPs to every Allen neuron from the final inductive encoders."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
import shutil

import numpy as np


PANELS = {"VB": "VB only", "VC": "VC only", "joint10": "Joint"}
COLORS = {"VB": "#1265AF", "VC": "#DC541A"}
OPTIONS = dict(metric="euclidean", n_neighbors=15, min_dist=0.1, random_state=42, n_jobs=1)


def fit(root, stage, entry):
    from scripts.decode_inductive_scaling import SESSIONS, check_split, load
    from src.artifacts.store import ArtifactStore, file_digest
    from umap import UMAP

    model = entry["model"]
    store = ArtifactStore(root / entry["source"])
    folder = store.path("collections", entry["collection_id"])
    matrices, units, labels, splits = [], [], [], []
    counts = {}
    for d in (("VB", "VC") if model == "joint10" else (model,)):
        rows, x, _, payloads = load(store, entry, d, True)
        check_split(rows, SESSIONS[d])
        for p in payloads:
            if file_digest(folder / p["shard"] / "embeddings.h5") != p["published_hdf5_sha256"]:
                raise ValueError("Embedding checksum mismatch")
        matrices.append(x)
        labels.extend([d] * len(rows))
        units.extend(r["unit_uid"] for r in rows)
        splits.extend(r["split"] for r in rows)
        counts[d] = {s: sum(r["split"] == s for r in rows) for s in ("pretrain", "eval")}
    x = np.concatenate(matrices)
    if x.shape != (len(set(units)), 256):
        raise ValueError("Duplicate neurons or unexpected feature width")
    print(model, x.shape, counts, flush=True)
    xy = UMAP(**OPTIONS).fit_transform(x)
    if xy.shape != (len(units), 2) or not np.isfinite(xy).all():
        raise ValueError("Invalid projection")
    np.savez_compressed(stage / f"{model}.npz", xy=xy, unit_uid=units, dataset=labels, split=splits)
    print(model, "fit complete", flush=True)
    return counts


def draw(stage, entries):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6))
    fig.subplots_adjust(left=.014, right=.986, top=.81, bottom=.12, wspace=.06)
    for ax, (model, name) in zip(axes, PANELS.items()):
        with np.load(stage / f"{model}.npz") as data:
            xy, labels = data["xy"], data["dataset"]
        order = np.random.default_rng(42).permutation(len(xy))
        ax.scatter(*xy[order].T, c=[COLORS[d] for d in labels[order]], s=1.3, alpha=.55,
                   linewidths=0, rasterized=True)
        ax.set_aspect("equal", adjustable="datalim")
        ax.margins(.045)
        ax.axis("off")
        ax.text(.5, 1.13, name, transform=ax.transAxes, ha="center", fontsize=18,
                weight="bold", color="#19293E")
        ax.text(.5, 1.045, f"{entries[model]['steps']:,} steps   ·   {len(xy):,} neurons",
                transform=ax.transAxes, ha="center", fontsize=12, color="#42556B")
    handles = [Line2D([], [], marker="o", color=COLORS[d], ls="", ms=9, label=label)
               for d, label in zip(COLORS, ("Visual Behavior (VB)", "Visual Coding (VC)"))]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=13,
               handletextpad=.2, columnspacing=1.8)
    for ext in ("png", "pdf"):
        fig.savefig(stage / f"allen-umaps.{ext}", dpi=250)
    plt.close(fig)


def main():
    from scripts.decode_inductive_scaling import entries, matched_index
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[key] = "1"
    store = ArtifactStore(args.store)
    selected = {e["model"]: e for e in entries(store.root)
                if (e["model"], e["steps"]) in {("VB", 50176), ("VC", 50076), ("joint10", 149978)}}
    joint = selected["joint10"]
    for d in COLORS:
        ref = matched_index(store, selected[d]["collection_id"], d)
        if not ref or ref != matched_index(ArtifactStore(store.root / joint["source"]), joint["collection_id"], d):
            raise ValueError(f"Unmatched units, splits or windows for {d}")
    recipe = dict(operation="inductive_allen_umaps", entries=selected, selection="all VB and VC",
                  standardize=False, umap=OPTIONS, implementation=implementation_stamp(),
                  scripts={name: file_digest(Path(__file__).with_name(name)) for name in
                           (Path(__file__).name, "decode_inductive_scaling.py",
                            "decode_scaling_logistic.py", "compare_e10_visual_regions.py")})
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "resolved.json", recipe)
    parents = [dict(kind="collections", id=e["collection_id"]) for e in selected.values()]
    with store.build("analyses", recipe, "Inductive Allen neuron UMAPs", parents) as (stage, aid):
        if stage is not None:
            with ProcessPoolExecutor(3, mp_context=multiprocessing.get_context("spawn")) as pool:
                jobs = {m: pool.submit(fit, store.root, stage, selected[m]) for m in PANELS}
                counts = {m: job.result() for m, job in jobs.items()}
            if counts["joint10"] != {**counts["VB"], **counts["VC"]}:
                raise ValueError("Mismatched panel counts")
            write_json(stage / "counts.json", counts)
            draw(stage, selected)
    store.read("analyses", aid, verify=True)
    for name in ("counts.json", "allen-umaps.png", "allen-umaps.pdf", "manifest.json"):
        shutil.copyfile(store.path("analyses", aid) / name, args.output / name)
    write_json(args.output / "eden-result.json", dict(artifactId=aid, resolvedConfig="output/resolved.json"))
    print("Verified", aid, flush=True)


if __name__ == "__main__":
    main()
