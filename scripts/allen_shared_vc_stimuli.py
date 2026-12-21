"""Joint E41, three shared blocks only. Compare VB with both Visual Coding protocols."""
import argparse
import csv
import json
import os
from pathlib import Path
import zipfile

import numpy as np

from scripts import allen_global_stimulus_map as grid
from scripts import allen_residual_stimulus_maps as residual
from scripts import allen_stimulus_cosine as base

COHORT = {"VB": (103, 54, grid.VB), "BO": (32, 32, grid.BO), "FC": (26, 26, 18168)}
SPLITS = {"VB": (88, 15), "BO": (16, 16), "FC": (26, 0)}


def load_protocol(root, sessions, p):
    splits = [s["split"] for s in sessions if s["protocol"] == p]
    if (splits.count("pretrain"), splits.count("eval")) != SPLITS[p]:
        raise ValueError(f"Unexpected split membership in {p}")
    x, mice, ids = base.load_means(root, sessions, p, base.SHARED, COHORT[p])
    y = x.copy()
    norms = residual.residualize(y, 3, require_all=False)
    repeated = (x[:, 0] == x[:, 1]).all(1) & (x[:, 0] == x[:, 2]).all(1)
    bad = norms <= 1e-12
    keep = ~bad.any(1)
    if (repeated & keep).any() or not keep.any() or (p == "VB" and not keep.all()):
        raise ValueError("Unexpected common cohort")
    audit = dict(original=len(keep), kept=int(keep.sum()), excluded=int((~keep).sum()),
                 identical_means=int(repeated.sum()), affected_mice=len(np.unique(mice[~keep])),
                 retained_mice=len(np.unique(mice[keep])), zero_per_block=bad.sum(0).tolist(),
                 min_kept=float(norms[keep].min()))
    print(p, audit, flush=True)
    return x[keep], y[keep], mice[keep], ids[keep], audit


def summarize(root):
    # grid.cell calls the second block column vc_bo for historical reasons.
    # Relabel it as vc in this study, where the second population pools BO and FC.
    with (root/"mixing.csv").open() as f:
        rows = list(csv.DictReader(f))
    pairs = [(a, b) for a in base.SHARED for b in base.SHARED]
    if [(r["vb"], r["vc_bo"]) for r in rows] != pairs:
        raise ValueError("Unexpected stimulus pairs")
    out = []
    for row in rows:
        col = row.pop("vc_bo")
        out.append(dict(vb=row.pop("vb"), vc=col, **row))
    residual.table(root/"mixing.csv", out)
    summary = []
    for metric in ("vb_to_vc_pct", "vc_to_vb_pct", "balanced_cross_pct"):
        scores = np.array([float(r[metric]) for r in rows]).reshape(3, 3)
        matched = np.trace(scores)/3
        other = scores[~np.eye(3, dtype=bool)].mean()
        summary.append(dict(condition=root.name, metric=metric, matched_pct=matched,
                            mismatched_pct=other, difference_pp=matched-other))
    print(summary[-1], flush=True)
    return summary


def analyze(folder, stage, workers):
    sessions = json.loads((folder/"index.json").read_text())["sessions"]
    a, b, c = [load_protocol(folder, sessions, p) for p in COHORT]
    audit = {p: group[4] for p, group in zip(COHORT, (a, b, c))}
    (stage/"cohort.json").write_text(json.dumps(audit, indent=2))
    vc_mice = np.r_[b[2], c[2]]
    ids = np.r_[a[3], b[3], c[3]]
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Nonunique unit IDs")
    # Keep mouse identities within each dataset, including across VC protocols.
    mice = np.r_[np.unique(a[2], return_inverse=True)[1],
                 COHORT["VB"][1]+np.unique(vc_mice, return_inverse=True)[1]]
    np.savez_compressed(stage/"units.npz", unit_uid=ids, mouse=np.r_[a[2], vc_mice],
                        protocol=np.repeat(list(COHORT), [audit[p]["kept"] for p in COHORT]))

    def blocks(index):
        return ([a[index][:, i].copy() for i in range(3)] +
                [np.concatenate([b[index][:, i], c[index][:, i]]) for i in range(3)])

    raw, centered = stage/"raw", stage/"centered"
    raw.mkdir()
    centered.mkdir()
    grid.fit_grid(blocks(0), mice, raw, workers, control=(blocks(1), mice, centered))
    residual.table(stage/"summary.csv", summarize(raw) + summarize(centered))


def main():
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMBA_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()
    if args.workers < 2:
        p.error("Specify at least two workers")
    args.output.mkdir(parents=True, exist_ok=True)
    store = ArtifactStore(args.store)
    source = store.read("analyses", base.PARENT, verify=True)["recipe"]
    joint = source["entries"]["joint10"]
    if (joint["epoch"], joint["steps"]) != (41, 149978):
        raise ValueError("Unexpected checkpoint")
    recipe = dict(operation="allen_shared_vc_stimuli", parent=base.PARENT, joint=joint,
                  blocks=base.SHARED, windows=source["windows"], umap=grid.OPTIONS,
                  cohorts=COHORT, splits=SPLITS, workers=args.workers,
                  layout="Single raw fit, block-major VB then VC (BO then FC), three blocks each.",
                  transform="Raw and residuals after subtracting the per-neuron mean of the "
                  "three unit-length block vectors. No whitening. Same neurons for all results.",
                  exclusions="Exclude any neuron with any residual norm <=1e-12 in both conditions.",
                  mixing="Exact cosine 10NN in 256D for each pair excluding own mouse. Mean over "
                  "neurons in each query dataset, then equal weights on VB and pooled VC. "
                  "Equal weights on pairs within the 3 matches and within the 6 mismatches.",
                  ids="Pair-specific neighbors index units.npz in VB, BO, FC order.",
                  script=file_digest(__file__), implementation=implementation_stamp(),
                  imports=[file_digest(m.__file__) for m in (grid, grid.maps, residual, base)])
    write_json(args.output/"resolved.json", recipe)
    with store.build("analyses", recipe, "VB versus all VC on the three shared blocks",
                     [dict(kind="analyses", id=base.PARENT)]) as (stage, aid):
        if stage is not None:
            analyze(store.path("analyses", base.PARENT), stage, args.workers)
    store.read("analyses", aid, verify=True)
    root = store.path("analyses", aid)
    with zipfile.ZipFile(args.output/"shared.zip", "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in ("manifest.json", "cohort.json", "summary.csv", "raw/mixing.csv",
                     "centered/mixing.csv", "raw/xy.npy", "raw/graph.json", "raw/component.npy"):
            z.write(root/name, name)
    inputs = [dict(collectionId=base.PARENT, versionId=base.PARENT)]
    outputs = [dict(versionId=aid, path="shared.zip", kind="analysis")]
    try:
        from eden_compute.manifest import write_manifest
    except ImportError:
        write_json(args.output/"eden-artifacts.json", dict(inputs=inputs, outputs=outputs))
    else:
        write_manifest(inputs=inputs, outputs=outputs, output_dir=args.output)
    write_json(args.output/"eden-result.json", dict(artifactId=aid, resolvedConfig="output/resolved.json"))
    print("Verified", aid, flush=True)


if __name__ == "__main__":
    main()
