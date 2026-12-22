"""One global cosine UMAP and pair-specific exact neighborhoods for joint E41."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import os
from pathlib import Path
import zipfile

import numpy as np

from scripts import allen_stimulus_cosine as base
from scripts import fit_allen_joint_domains as maps

VB, BO = 72370, 21842
OPTIONS = dict(maps.OPTIONS, metric="cosine")
K = maps.K


def layout(x, stage):
    from scipy.sparse.csgraph import connected_components
    from umap import UMAP
    from src.artifacts.store import write_json

    print("Fitting single UMAP", x.shape, flush=True)
    model = UMAP(**OPTIONS)
    xy = model.fit_transform(x)
    if xy.shape != (len(x), 2) or not np.isfinite(xy).all():
        raise ValueError("Unexpected global map")
    n, labels = connected_components(model.graph_, directed=False)
    sizes = sorted(np.bincount(labels).tolist(), reverse=True)
    np.save(stage / "xy.npy", xy)
    np.save(stage / "component.npy", labels)
    write_json(stage / "graph.json", dict(components=int(n), sizes=sizes))
    print("Global map complete. Graph components", n, "largest", sizes[:5], flush=True)


def merge_tile(dot, i0, j0, qm, rm, scores, ids):
    """Insert candidates in decreasing cosine order. IDs index the paired VB, BO array."""
    k = scores.shape[1]
    for i in range(dot.shape[0]):
        for j in range(dot.shape[1]):
            val = dot[i, j]
            if val < scores[i, k-1] or qm[i0+i] == rm[j]:
                continue
            idx = j0 + j
            pos = k
            while pos > 0:
                if (scores[i, pos-1] > val or
                        (scores[i, pos-1] == val and ids[i, pos-1] < idx)):
                    break
                pos -= 1
                if pos + 1 < k:
                    scores[i, pos+1] = scores[i, pos]
                    ids[i, pos+1] = ids[i, pos]
            if pos < k:
                scores[i, pos] = val
                ids[i, pos] = idx


def search(q, ref, qm, rm, offset, merge, prior=None):
    # Reuse the same within-block top ten across a whole row/column of the grid.
    if prior is None:
        scores = np.full((len(q), K), -np.inf)
        ids = np.full((len(q), K), -1, dtype=np.int32)
    else:
        scores, ids = (a.copy() for a in prior)
    for i in range(0, len(q), 512):
        part = slice(i, i+512)
        for j in range(0, len(ref), 8192):
            tile = slice(j, j+8192)
            merge(q[part] @ ref[tile].T, i, offset+j, qm, rm[tile], scores[part], ids[part])
    if (ids < 0).any():
        raise ValueError("Incomplete neighbor list")
    return scores, ids


def cell(i, j, blocks, within, mice, merge, stage):
    from scipy.spatial.distance import cdist

    a, b = blocks[i], blocks[j+len(blocks)//2]
    am, bm = mice[:VB], mice[VB:]
    va = search(a, b, am, bm, VB, merge, within[i])[1]
    vb = search(b, a, bm, am, 0, merge, within[j+len(blocks)//2])[1]
    ids = np.vstack([va, vb])
    if (np.any(mice[ids] == mice[:, None]) or np.any(np.diff(np.sort(ids), axis=1) == 0)):
        raise ValueError("Invalid other-mouse neighbor list")
    # Check sampled queries against direct SciPy cosine distances to the full pair.
    probes = np.r_[np.linspace(0, VB-1, 6, dtype=int), VB+np.linspace(0, len(b)-1, 6, dtype=int)]
    q = np.vstack([a[probes[:6]], b[probes[6:]-VB]])
    dist = np.hstack([cdist(q, x, "cosine") for x in (a, b)])
    dist[mice[probes, None] == mice] = np.inf
    wanted = np.sort(np.partition(dist, K-1, axis=1)[:, :K])
    np.testing.assert_allclose(np.take_along_axis(dist, ids[probes], axis=1), wanted,
                               atol=1e-10, rtol=1e-10)
    np.save(stage / f"neighbors_{i}_{j}.npy", ids)
    cross_a, cross_b = float((va >= VB).mean()*100), float((vb < VB).mean()*100)
    mixed = (cross_a + cross_b) / 2
    print(base.ROWS[i], base.COLS[j], "cross %", mixed, flush=True)
    return dict(vb=base.ROWS[i], vc_bo=base.COLS[j], vb_to_vc_pct=cross_a,
                vc_to_vb_pct=cross_b, balanced_cross_pct=mixed, vb_same_pct=100-cross_a,
                vc_same_pct=100-cross_b, balanced_same_pct=100-mixed)


def analyze(folder, stage, workers):
    sessions = json.loads((folder / "index.json").read_text())["sessions"]
    for p in ("VB", "BO"):
        if {s["split"] for s in sessions if s["protocol"] == p} != {"pretrain", "eval"}:
            raise ValueError("Expected both splits")
    a, am, au = base.load_means(folder, sessions, "VB", base.ROWS, (103, 54, VB))
    b, bm, bu = base.load_means(folder, sessions, "BO", base.COLS, (32, 32, BO))
    if len(np.unique(np.r_[au, bu])) != VB + BO:
        raise ValueError("Nonunique neuron IDs")
    np.savez(stage / "units.npz", unit_uid=np.r_[au, bu], mouse=np.r_[am, bm])
    mice = np.r_[np.unique(am, return_inverse=True)[1], 54+np.unique(bm, return_inverse=True)[1]]
    blocks = [np.ascontiguousarray(x[:, i]) for x in (a, b) for i in range(5)]
    del a, b
    fit_grid(blocks, mice, stage, workers)


def fit_grid(blocks, mice, stage, workers, control=None):
    """Fit one global UMAP, normalizing the double-precision blocks in place for kNN."""
    from numba import njit
    from threadpoolctl import threadpool_limits

    raw = np.concatenate(blocks, dtype=np.float32)
    merge = njit(nogil=True)(merge_tile)
    with threadpool_limits(limits=1, user_api="blas"), ThreadPoolExecutor(workers) as pool:
        fit = pool.submit(layout, raw, stage)
        score_grid(blocks, mice, stage, pool, merge)
        if control is not None:
            score_grid(*control, pool, merge)
        fit.result()


def score_grid(blocks, mice, stage, pool, merge):
    n = len(blocks)//2
    if len(blocks) != 2*n or n not in (3, 4, 5):
        raise ValueError("Expected three, four or five blocks per dataset")
    tasks = []
    for ix, x in enumerate(blocks):
        lengths = np.linalg.norm(x, axis=1)
        if not np.all(lengths > 0):
            raise ValueError("Undefined cosine")
        x /= lengths[:, None]
        m, off = (mice[:VB], 0) if ix < n else (mice[VB:], VB)
        if len(x) != len(m):
            raise ValueError("Unit count mismatch")
        tasks.append(pool.submit(search, x, x, m, m, off, merge))
    within = [t.result() for t in tasks]
    print(stage.name, "within-dataset neighborhoods complete", flush=True)
    pairs = {pool.submit(cell, i, j, blocks, within, mice, merge, stage): (i, j)
             for i in range(n) for j in range(n)}
    stats = {pairs[t]: t.result() for t in as_completed(pairs)}
    with (stage / "mixing.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(stats[0, 0]))
        writer.writeheader()
        writer.writerows(stats[k] for k in sorted(stats))
    print(stage.name, "all cells verified", flush=True)


def main():
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMBA_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    store = ArtifactStore(args.store)
    source = store.read("analyses", base.PARENT, verify=True)["recipe"]
    joint = source["entries"]["joint10"]
    if (joint["epoch"], joint["steps"]) != (41, 149978):
        raise ValueError("Unexpected checkpoint")
    recipe = dict(operation="allen_global_stimulus_map", parent=base.PARENT, joint=joint,
                  rows=base.ROWS, columns=base.COLS, windows=source["windows"], umap=OPTIONS,
                  layout="Single raw fit. Block-major, 5 VB then 5 VC-BO. Pretrain and eval.",
                  neurons=[VB, BO], mixing="Exact 256D cosine 10NN within each pair excluding own "
                  "mouse. Mean across neurons per direction, then average directions equally.",
                  ids="Neighbors indexed within each pair, VB first, both axes in units.npz order.",
                  script=file_digest(__file__), imports=[file_digest(m.__file__) for m in (base, maps)],
                  workers=args.workers, implementation=implementation_stamp())
    write_json(args.output / "resolved.json", recipe)
    with store.build("analyses", recipe, "Joint E41 global stimulus UMAP and pairwise mixing",
                     [dict(kind="analyses", id=base.PARENT)]) as (stage, aid):
        if stage is not None:
            analyze(store.path("analyses", base.PARENT), stage, args.workers)
    store.read("analyses", aid, verify=True)
    root = store.path("analyses", aid)
    with zipfile.ZipFile(args.output / "grid.zip", "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in ("manifest.json", "mixing.csv", "xy.npy", "graph.json", "component.npy"):
            z.write(root / name, name)
    inputs = [dict(collectionId=base.PARENT, versionId=base.PARENT)]
    outputs = [dict(versionId=aid, path="grid.zip", kind="analysis")]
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
