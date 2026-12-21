"""Joint E41 stimulus residuals around each unit's five- or three-block mean."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import multiprocessing as mp
import os
from pathlib import Path
import zipfile

import numpy as np

from scripts import allen_global_stimulus_map as grid
from scripts import allen_stimulus_cosine as base

CENTERS = (5, 3)


def residualize(x, k, *, require_all=True):
    """Normalize each block, then subtract the unnormalized arithmetic mean per unit."""
    lengths = np.linalg.norm(x, axis=2)
    if not np.all(np.isfinite(lengths) & (lengths > 0)):
        raise ValueError("Invalid source vectors")
    x /= lengths[:, :, None]
    center = x[:, :k].mean(axis=1)
    x -= center[:, None, :]
    norms = np.linalg.norm(x, axis=2)
    if not np.isfinite(norms).all() or (require_all and np.any(norms <= 1e-12)):
        raise ValueError("Zero residual has no direction")
    # Check centering before the cosine calculations rescale each residual.
    np.testing.assert_allclose(x[:, :k].sum(axis=1), 0., atol=1e-12)
    np.testing.assert_allclose((norms[:, :k]**2).mean(axis=1),
                               1. - np.einsum("ij,ij->i", center, center), atol=1e-12)
    return norms


def audit(folder, sessions):
    """Count undefined directions per block and whether the three source means repeat."""
    rows = []
    for p, keys, cohort in [("VB", base.ROWS, (103, 54, grid.VB)),
                            ("BO", base.COLS, (32, 32, grid.BO))]:
        x, mice, _ = base.load_means(folder, sessions, p, keys, cohort)
        equal = (x[:, 0] == x[:, 1]).all(1) & (x[:, 0] == x[:, 2]).all(1)
        for k in CENTERS:
            norms = residualize(x.copy(), k, require_all=False)
            bad = norms <= 1e-12
            drop = bad.any(axis=1)
            row = dict(protocol=p, k=k, neurons=len(x), excluded=int(drop.sum()),
                       repeated=int(equal.sum()), exact_repeats_excluded=int(equal[drop].sum()),
                       mice_affected=len(np.unique(mice[drop])), blocks=bad.sum(0).tolist(),
                       min_kept=float(norms[~drop].min()))
            print(row, flush=True)
            rows.append(row)
        del x
    return rows


def table(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def norm_stats(name, labels, norms):
    for i, key in enumerate(labels):
        x = norms[:, i]
        lo, p1, med, hi = np.percentile(x, [0, 1, 50, 100]).tolist()
        yield dict(dataset=name, block=key, neurons=len(x), minimum=lo, p01=p1,
                   median=med, maximum=hi, mean_square=float(np.mean(x**2)))


def check_small_queries(stage, norms):
    """Sensitivity to query weights only. The candidate pool stays fixed."""
    keep = [x >= np.percentile(x, 1, axis=0) for x in norms]
    out = []
    for i, row in enumerate(base.ROWS):
        for j, col in enumerate(base.COLS):
            ids = np.load(stage / f"neighbors_{i}_{j}.npy")
            a = (ids[:grid.VB] >= grid.VB).mean(axis=1)*100
            b = (ids[grid.VB:] < grid.VB).mean(axis=1)*100
            ma, mb = keep[0][:, i], keep[1][:, j]
            out.append(dict(vb=row, vc_bo=col, vb_kept=int(ma.sum()), vc_kept=int(mb.sum()),
                            all_cross_pct=(a.mean()+b.mean())/2,
                            retained_query_cross_pct=(a[ma].mean()+b[mb].mean())/2))
    table(stage / "sensitivity.csv", out)


def analyze(folder, root, k, workers):
    stage = root / f"center{k}"
    stage.mkdir()
    sessions = json.loads((folder / "index.json").read_text())["sessions"]
    for p in ("VB", "BO"):
        if {s["split"] for s in sessions if s["protocol"] == p} != {"pretrain", "eval"}:
            raise ValueError("Expected both splits")
    a, am, au = base.load_means(folder, sessions, "VB", base.ROWS, (103, 54, grid.VB))
    b, bm, bu = base.load_means(folder, sessions, "BO", base.COLS, (32, 32, grid.BO))
    if len(np.unique(np.r_[au, bu])) != grid.VB + grid.BO:
        raise ValueError("Nonunique neuron IDs")
    repeated = (b[:, 0] == b[:, 1]).all(1) & (b[:, 0] == b[:, 2]).all(1)
    if repeated.sum() != 243 or len(np.unique(bm[repeated])) != 2:
        raise ValueError("Unexpected repeated VC-BO means")
    keep = ~repeated
    selected = keep if k == 3 else np.ones_like(keep)
    np.savez(stage / "units.npz", unit_uid=np.r_[au, bu[selected]], mouse=np.r_[am, bm[selected]])
    mice = np.r_[np.unique(am, return_inverse=True)[1], 54+np.unique(bm, return_inverse=True)[1]]
    common_mice = np.r_[mice[:grid.VB], mice[grid.VB:][keep]]
    control_dir = root / ("common5" if k == 5 else "common0")
    control_dir.mkdir()
    np.savez(control_dir / "units.npz", unit_uid=np.r_[au, bu[keep]], mouse=np.r_[am, bm[keep]])

    def common_blocks():
        # Independent copies because the cosine search normalizes in place.
        return [a[:, i].copy() for i in range(3)] + [b[keep, i] for i in range(3)]

    if k == 3:
        control = common_blocks()
    an, bn = residualize(a, k), residualize(b, k, require_all=False)
    expected = np.zeros(bn.shape, dtype=bool)
    if k == 3:
        expected[repeated, :3] = True
    np.testing.assert_array_equal(bn <= 1e-12, expected)
    if k == 5:
        control = common_blocks()
    else:
        b, bn, mice = b[keep], bn[keep], common_mice
    print("Center", k, "VB and VC-BO counts", len(a), len(b), flush=True)
    table(stage / "norms.csv", [*norm_stats("VB", base.ROWS, an),
                                *norm_stats("VC-BO", base.COLS, bn)])
    print("Baseline", k, "minimum residual norms", an.min(), bn.min(), flush=True)
    blocks = [np.ascontiguousarray(x[:, i]) for x in (a, b) for i in range(5)]
    del a, b
    grid.fit_grid(blocks, mice, stage, workers, control=(control, common_mice, control_dir))
    check_small_queries(stage, (an, bn))
    print("Finished baseline", k, flush=True)


def main():
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMBA_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    if args.workers < 2:
        p.error("Specify at least two workers")
    args.output.mkdir(parents=True, exist_ok=True)
    store = ArtifactStore(args.store)
    source = store.read("analyses", base.PARENT, verify=True)["recipe"]
    joint = source["entries"]["joint10"]
    if (joint["epoch"], joint["steps"]) != (41, 149978):
        raise ValueError("Unexpected checkpoint")
    if args.audit:
        folder = store.path("analyses", base.PARENT)
        counts = audit(folder, json.loads((folder / "index.json").read_text())["sessions"])
        write_json(args.output / "norm-audit.json", dict(parent=base.PARENT, results=counts))
        return
    recipe = dict(operation="allen_residual_stimulus_maps", parent=base.PARENT, joint=joint,
                  rows=base.ROWS, columns=base.COLS, windows=source["windows"], umap=grid.OPTIONS,
                  layout="One global map per center. Block-major 5 VB then 5 VC-BO, pretrain and eval.",
                  centers=CENTERS, transform="L2 normalize each neuron-block mean, subtract each "
                  "neuron's arithmetic mean across its first k blocks from all five. No whitening.",
                  neurons=[grid.VB, grid.BO], common_neurons=[grid.VB, grid.BO-243],
                  exclusions="Center3 excludes 243 VC-BO neurons with repeated means and thus zero "
                  "directions on the shared blocks. Exclude them across all five blocks. Center5 uses all.",
                  controls="Additional 3x3 scores on the center3 cohort for original and center5 vectors.",
                  mixing="Exact cosine 10NN among each pair excluding own "
                  "mouse. Average neurons per direction, then average directions equally.",
                  ids="Within each pair, VB first, units.npz order. Shared blocks are the first three.",
                  sensitivity="Omit queries below the block's first residual norm percentile. Keep candidates.",
                  script=file_digest(__file__), imports=[file_digest(m.__file__) for m in (base, grid.maps, grid)],
                  workers=args.workers, implementation=implementation_stamp())
    write_json(args.output / "resolved.json", recipe)
    with store.build("analyses", recipe, "Joint E41 neuron-centered global stimulus maps",
                     [dict(kind="analyses", id=base.PARENT)]) as (stage, aid):
        if stage is not None:
            folder = store.path("analyses", base.PARENT)
            with ProcessPoolExecutor(2, mp_context=mp.get_context("spawn")) as pool:
                jobs = [pool.submit(analyze, folder, stage, k, args.workers//2) for k in CENTERS]
                for job in jobs:
                    job.result()
            with np.load(stage/"center3/units.npz") as a:
                for ref in ("common0", "common5"):
                    with np.load(stage/ref/"units.npz") as b:
                        for key in ("mouse", "unit_uid"):
                            np.testing.assert_array_equal(a[key], b[key])
    store.read("analyses", aid, verify=True)
    root = store.path("analyses", aid)
    with zipfile.ZipFile(args.output / "residuals.zip", "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.write(root / "manifest.json", "manifest.json")
        for ref in ("common0", "common5"):
            z.write(root / ref / "mixing.csv", ref + "/mixing.csv")
        for k in CENTERS:
            for name in ("mixing.csv", "xy.npy", "component.npy", "graph.json", "norms.csv",
                         "sensitivity.csv"):
                path = f"center{k}/{name}"
                z.write(root / path, path)
    inputs = [dict(collectionId=base.PARENT, versionId=base.PARENT)]
    outputs = [dict(versionId=aid, path="residuals.zip", kind="analysis")]
    try:
        from eden_compute.manifest import write_manifest
    except ImportError:
        write_json(args.output / "eden-artifacts.json", dict(inputs=inputs, outputs=outputs))
    else:
        write_manifest(inputs=inputs, outputs=outputs, output_dir=args.output)
    write_json(args.output / "eden-result.json", dict(artifactId=aid, resolvedConfig="output/resolved.json"))
    print("Verified", aid, flush=True)


if __name__ == "__main__":
    main()
