"""Render fixed Allen UMAP grids from the inductive pretrain and eval cohorts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
import zipfile

import numpy as np

from scripts.plot_inductive_allen_umaps import OPTIONS, PANELS
from scripts.decode_scaling_logistic import VC_LABELS
from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json


PARENT = "8d9c93c7bc0937f90e17837d7df8622fed88095af8087a7623288c8db8edf719"
SPLITS = ("pretrain", "eval", "combined")
TITLES = {"split": "Split", "animal": "Animal", "session": "Session",
          "rate": "Firing rate", "cell": "Cell type", "region": "Brain region"}
INK = "#19293E"
SUB = "#445971"


def project(root, stage, entry):
    from scripts.decode_inductive_scaling import SESSIONS, check_split, load
    from src.datasets.allen_vc_optotagging import join_vc_labels
    from umap import UMAP

    model = entry["model"]
    source = ArtifactStore(root / entry["source"])
    folder = source.path("collections", entry["collection_id"])
    matrices, neurons, datasets, cells = [], [], [], []
    for d in (("VB", "VC") if model == "joint10" else (model,)):
        rows, x, _, shards = load(source, entry, d, True)
        check_split(rows, SESSIONS[d])
        for p in shards:
            if file_digest(folder / p["shard"] / "embeddings.h5") != p["published_hdf5_sha256"]:
                raise ValueError("Embedding checksum mismatch")
        if d == "VC":
            rows = join_vc_labels(rows, ArtifactStore(root).path("analyses", VC_LABELS))
        for r in rows:
            label = r["cell_type"] if r.get("optotagging_cre_positive") == "True" or d == "VC" else None
            cells.append(label or "Unlabeled")
        neurons.extend(rows)
        datasets.extend([d] * len(rows))
        matrices.append(x)
    meta = dict(cell=np.array(cells), dataset=np.array(datasets))
    for field, key in dict(unit="unit_uid", split="split", animal="subject_uid", session="session_uid",
                           region="brain_region", rate="firing_rate_hz").items():
        meta[field] = np.array([r[key] for r in neurons])
    if not np.isfinite(meta["rate"]).all() or meta["rate"].min() < 0:
        raise ValueError("Invalid firing rates")
    with np.load(ArtifactStore(root).path("analyses", PARENT) / f"{model}.npz") as old:
        for new, key in (("unit", "unit_uid"), ("dataset", "dataset"), ("split", "split")):
            np.testing.assert_array_equal(meta[new], old[key])
        meta["combined"] = old["xy"]
    x = np.concatenate(matrices)
    if x.shape != (len(neurons), 256):
        raise ValueError("Unexpected matrix")
    for split in SPLITS[:2]:
        subset = x[meta["split"] == split]
        print(model, split, subset.shape, flush=True)
        xy = UMAP(**OPTIONS).fit_transform(subset)
        if xy.shape != (len(subset), 2) or not np.isfinite(xy).all():
            raise ValueError("Invalid projection")
        meta[split] = xy
    np.savez_compressed(stage / f"{model}.npz", **meta)
    print(model, "verified", flush=True)


def categorical(values):
    """Distribute colors by farthest-point sampling in OKLab, prioritizing common groups."""
    from matplotlib.colors import to_hex
    names, counts = np.unique(values, return_counts=True)
    names = names[np.argsort(-counts, kind="stable")]
    rgb = np.indices((17, 17, 17)).reshape(3, -1).T / 16
    linear = np.where(rgb < .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)
    lms = linear @ np.array([[.412222, .536333, .051446], [.211903, .680700, .107397],
                             [.088302, .281719, .629979]]).T
    lab = np.cbrt(lms) @ np.array([[.210454, .793618, -.004072], [1.977998, -2.428592, .450594],
                                   [.025904, .782772, -.808676]]).T
    keep = (lab[:, 0] > .36) & (lab[:, 0] < .82) & (np.linalg.norm(lab[:, 1:], axis=1) > .09)
    lab, rgb = lab[keep], rgb[keep]
    dist = np.full(len(lab), np.inf)
    i = np.argmin(np.linalg.norm(rgb - [.05, .38, .75], axis=1))
    colors = {}
    for name in names:
        colors[str(name)] = to_hex(rgb[i])
        dist = np.minimum(dist, np.linalg.norm(lab - lab[i], axis=1))
        i = np.argmax(dist)
    if len(set(colors.values())) != len(names):
        raise ValueError("Palette exhausted")
    return colors


def short(key):
    return key.split("/")[-1].split(":")[-1]


def read_grids(stage):
    grids = {}
    for model in PANELS:
        with np.load(stage / f"{model}.npz") as data:
            grids[model] = dict(data)
    joint = grids["joint10"]
    for field in ("dataset", "unit", *TITLES):
        np.testing.assert_array_equal(joint[field], np.concatenate([grids[d][field] for d in ("VB", "VC")]))
    palettes = {f: categorical(joint[f]) for f in ("animal", "session", "region")}
    palettes["split"] = {"pretrain": "#1768B0", "eval": "#DE5211"}
    palettes["cell"] = {"Pvalb": "#8941B6", "Sst": "#008878", "Vip": "#E04C14", "Unlabeled": "#CED5DD"}
    counts = {}
    for f, colors in palettes.items():
        keys, nums = np.unique(joint[f], return_counts=True)
        counts[f] = dict(zip(keys.tolist(), nums.tolist()))
        if set(counts[f]) - set(colors):
            raise ValueError(f"Unexpected {f} labels: {set(counts[f]) - set(colors)}")
    counts["rate_hz"] = np.percentile(joint["rate"], [0, 50, 99, 100]).tolist()
    print("Counts", {f: len(c) for f, c in counts.items()}, counts["cell"], flush=True)
    write_json(stage / "summary.json", dict(counts=counts, palettes=palettes))
    return grids, palettes

def color_key(pdf, field, palette, joint):
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(13, 10))
    fig.text(.04, .94, TITLES[field] + "   /   Color key", fontsize=20, weight="bold", color=INK)
    fig.text(.04, .90, "Counts refer to unique neurons across VB and VC. Colors are shared across all nine panels.",
             fontsize=12, color=SUB)
    keys = sorted(palette, key=short)
    cols = 5 if len(keys) > 120 else 4
    rows = (len(keys) + cols - 1) // cols
    for i, key in enumerate(keys):
        col, row = divmod(i, rows)
        x, y = .04 + col * .93 / cols, .853 - row * min(.04, .81/rows)
        mask = joint[field] == key
        source = "/".join(sorted(set(joint["dataset"][mask]))) if field != "region" else ""
        fig.text(x, y, "●", color=palette[key], fontsize=12)
        fig.text(x+.018, y, f"{source} {short(key)}".strip(), fontsize=9, color=INK)
        fig.text(x+.93/cols-.026, y, f"{mask.sum():,}", ha="right", fontsize=9, color=SUB)
    pdf.savefig(fig)
    plt.close(fig)


def render(stage, entries):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.colors import to_rgba, FuncNorm
    from matplotlib.lines import Line2D

    grids, palettes = read_grids(stage)
    joint = grids["joint10"]
    maximum = float(joint["rate"].max())
    norm = FuncNorm((np.log1p, np.expm1), vmin=0, vmax=maximum)
    cmap = matplotlib.colormaps["viridis"]
    with PdfPages(stage / "Allen-UMAPs.pdf") as pdf:
        for num, (field, title) in enumerate(TITLES.items(), 1):
            fig, axes = plt.subplots(3, 3, figsize=(15, 15))
            fig.subplots_adjust(left=.076, right=.988, top=.846, bottom=.044, wspace=.035, hspace=.095)
            fig.text(.035, .955, title, fontsize=23, color=INK, weight="bold", va="center")
            fig.add_artist(Line2D([.035, .966], [.922, .922], transform=fig.transFigure, color="#C8D1DC", lw=.9))
            fig.text(.035, .014, "NuCLR   /   Inductive models     •     Separate UMAP fits by panel     •     VB and VC neurons only",
                     fontsize=11, color=SUB)
            fig.text(.963, .014, f"{num}  /  6", ha="right", fontsize=11, color=SUB)
            if field == "rate":
                bar = fig.colorbar(plt.cm.ScalarMappable(norm, cmap), cax=fig.add_axes([.48, .959, .48, .012]),
                                   orientation="horizontal")
                ticks = [t for t in (0, 1, 2, 5, 10, 20, 50, 100, 200, 500) if t < .82*maximum] + [maximum]
                bar.set_ticks(ticks, labels=[f"{t:g}" for t in ticks[:-1]] + [f"{maximum:.1f}"])
                bar.outline.set_visible(False)
                bar.ax.tick_params(length=2, colors=SUB, labelsize=10)
                fig.text(.46, .955, "Hz   ·   log(1 + rate)", ha="right", color=SUB, fontsize=12)
            elif field in ("animal", "session", "region"):
                n = len(palettes[field])
                label = dict(animal="animals", session="sessions", region="region labels")[field]
                fig.text(.96, .955, f"{n} {label}    ·    One color per {field}    ·    Full key in PDF",
                         fontsize=13, va="center", ha="right", color=SUB)
            else:
                handles = [Line2D([], [], marker="o", ms=10, ls="", color=c,
                                  label=k.capitalize() if field == "split" else k)
                           for k, c in palettes[field].items()]
                fig.legend(handles=handles, frameon=False, loc="center right", bbox_to_anchor=(.97, .955),
                           ncol=len(handles), handletextpad=.12, fontsize=14, columnspacing=1.35)
            for col, (model, heading) in enumerate(PANELS.items()):
                data = grids[model]
                if field == "rate":
                    colors = cmap(norm(data["rate"]))
                else:
                    lookup = {k: to_rgba(c) for k, c in palettes[field].items()}
                    colors = np.array([lookup[v] for v in data[field]])
                for row, split in enumerate(SPLITS):
                    ax = axes[row, col]
                    xy = data[split]
                    ids = np.arange(len(xy)) if row == 2 else np.flatnonzero(data["split"] == split)
                    order = np.random.default_rng(42).permutation(len(ids))
                    size = np.clip(100000/len(ids), 1.25, 4.0)
                    if field == "cell":
                        tagged = data["cell"][ids] != "Unlabeled"
                        for flag, s, a in ((False, size, .55), (True, 10, .92)):
                            idx = order[tagged[order] == flag]
                            ax.scatter(*xy[idx].T, c=colors[ids[idx]], s=s, alpha=a,
                                       linewidths=0, rasterized=True)
                    else:
                        ax.scatter(*xy[order].T, c=colors[ids[order]], s=size, alpha=.76,
                                   linewidths=0, rasterized=True)
                    ax.set_aspect("equal", adjustable="datalim")
                    ax.margins(.055)
                    ax.axis("off")
                    ax.text(.99, .006, f"n = {len(xy):,}", transform=ax.transAxes, ha="right",
                            color=SUB, fontsize=10, bbox=dict(fc="white", ec="none", alpha=.84, pad=1))
                    if row == 0:
                        ax.text(.5, 1.16, heading, ha="center", color=INK, weight="bold",
                                fontsize=17, transform=ax.transAxes)
                        ax.text(.5, 1.06, f"{entries[model]['steps']:,} steps", ha="center",
                                color=SUB, fontsize=12, transform=ax.transAxes)
                    if col == 0:
                        ax.text(-.105, .5, ("Pretrain", "Eval", "Pretrain + eval")[row],
                                transform=ax.transAxes, rotation=90, ha="center", va="center",
                                fontsize=16, color=INK, weight="bold")
            fig.savefig(stage / f"{num:02d}-{field}.png", dpi=180)
            pdf.savefig(fig, dpi=180)
            plt.close(fig)
            print("Rendered", field, flush=True)
        for f in ("animal", "session", "region"):
            color_key(pdf, f, palettes[f], joint)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[key] = "1"
    store = ArtifactStore(args.store)
    previous = store.read("analyses", PARENT)["recipe"]
    if previous["umap"] != OPTIONS or previous["standardize"]:
        raise ValueError("Combined fit differs from requested settings")
    entries = previous["entries"]
    recipe = dict(operation="inductive_allen_split_umap_grids", combined=PARENT, entries=entries,
                  umap=OPTIONS, splits=SPLITS, standardize=False, vc_labels=VC_LABELS,
                  implementation=implementation_stamp(), script=file_digest(__file__))
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "resolved.json", recipe)
    parents = [dict(kind="analyses", id=k) for k in (PARENT, VC_LABELS)]
    parents.extend(dict(kind="collections", id=e["collection_id"]) for e in entries.values())
    with store.build("analyses", recipe, "Allen UMAPs by cohort and metadata", parents) as (stage, aid):
        if stage is not None:
            with ProcessPoolExecutor(3, mp_context=multiprocessing.get_context("spawn")) as pool:
                jobs = [pool.submit(project, store.root, stage, entries[m]) for m in PANELS]
                for job in jobs:
                    job.result()
            render(stage, entries)
    store.read("analyses", aid, verify=True)
    folder = store.path("analyses", aid)
    with zipfile.ZipFile(args.output / "Allen-grids.zip", "x", zipfile.ZIP_DEFLATED) as bundle:
        for name in ["manifest.json", "summary.json", "Allen-UMAPs.pdf"] + [
                f"{i:02d}-{f}.png" for i, f in enumerate(TITLES, 1)]:
            bundle.write(folder / name, name)
    write_json(args.output / "eden-result.json", dict(artifactId=aid, resolvedConfig="output/resolved.json"))
    print("Verified", aid, flush=True)


if __name__ == "__main__":
    main()
