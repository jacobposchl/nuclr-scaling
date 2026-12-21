"""Separate versus shared Allen dataset centers, crossed with the saved E41 ZCA."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
import os
from pathlib import Path
import zipfile

import h5py
import numpy as np

from scripts import allen_stimulus_cosine as base
from scripts import fit_allen_joint_domains as maps

FIT = "9b29cd6cadc7146c62e81c149f9a2a4536fc25b91d6a3943b2b434534fc2adcc"
FIT_SHA = "6027c1ec46534e0cbeedd0ba1cf9eee601494eeb6b05b7d7b70e034ad5e15a80"
FIT_COLLECTION = "nuclr-art-allen-e41-shared-zca"
DOMAINS = ("gabors", "spontaneous", "flashes", "conservative")
METRICS = ("cosine", "euclidean")
CONDITIONS = ("shared", "separate", "shared_zca", "separate_zca")


def center(x, mouse):
    # First three entries are the same three blocks in both datasets.
    means = np.einsum("i,ijk->jk", base.mouse_weights(mouse), x[:, :3])
    return means.mean(axis=0)


def merge_tile(dot, q0, r0, mice, norms, inverse, best, ids):
    """Keep sorted top k for each metric. The squared query norm is constant."""
    k = ids.shape[2]
    for i in range(dot.shape[0]):
        a = q0 + i
        for j in range(dot.shape[1]):
            b = r0 + j
            if mice[a] == mice[b]:
                continue
            scores = (-dot[i, j] * inverse[a] * inverse[b], norms[b] - 2.0 * dot[i, j])
            for m in range(2):
                value = scores[m]
                if value >= best[m, i, k-1]:
                    continue
                pos = k-1
                while pos and value < best[m, i, pos-1]:
                    best[m, i, pos] = best[m, i, pos-1]
                    ids[m, i, pos] = ids[m, i, pos-1]
                    pos -= 1
                best[m, i, pos] = value
                ids[m, i, pos] = b


def exact_neighbors(x, mice, merge, batch=512, tile=8192):
    norms = np.einsum("ij,ij->i", x, x)
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise ValueError("Invalid vector norm")
    inverse = 1 / np.sqrt(norms)
    out = np.full((2, len(x), maps.K), -1, dtype=np.int32)
    for q in range(0, len(x), batch):
        block = x[q:q+batch]
        ids = out[:, q:q+batch]
        best = np.full(ids.shape, np.inf)
        for r in range(0, len(x), tile):
            merge(block @ x[r:r+tile].T, q, r, mice, norms, inverse, best, ids)
    if (np.any(out < 0) or np.any(mice[out] == mice[None, :, None])
            or np.any(np.diff(np.sort(out, axis=2), axis=2) == 0)):
        raise ValueError("Invalid neighbor list")
    return out


def verify(x, vc, mice, neighbors):
    from scipy.spatial.distance import cdist

    # Independent check against direct distances in both query directions.
    probes = np.concatenate([np.flatnonzero(vc == flag)[np.linspace(0, (vc == flag).sum()-1,
                                                       6, dtype=int)] for flag in (False, True)])
    for metric, ids in zip(METRICS, neighbors, strict=True):
        dist = cdist(x[probes], x, metric=metric)
        dist[mice[probes, None] == mice] = np.inf
        expected = np.partition(dist, maps.K-1, axis=1)[:, :maps.K]
        got = np.take_along_axis(dist, ids[probes], axis=1)
        np.testing.assert_allclose(np.sort(got), np.sort(expected), atol=1e-10, rtol=1e-10)


def transform(raw, vc, fit, condition):
    x = raw.copy()
    for flag, key in [(False, "vb"), (True, "bo")]:
        mask = vc == flag
        x[mask] -= fit[key] if condition.startswith("separate") else fit["shared"]
    if condition.endswith("_zca"):
        x = x @ fit["zca"]
    return x


def analyze_one(folder, stage, output, sessions, domain, condition):
    from numba import njit
    from scipy.sparse.csgraph import connected_components
    from src.artifacts.store import write_json

    name = domain + "_" + condition
    arrays, animals = [], []
    j = DOMAINS.index(domain)
    for s, key in maps.cohort(sessions, "bo", domain):
        if key != (base.ROWS if s["dataset"] == "VB" else base.COLS)[j]:
            raise ValueError("Stimulus mismatch")
        with h5py.File(folder / s["file"], "r") as f:
            arrays.append(f["joint10"][key][:])
        animals.extend([(s["dataset"], s["animal"])] * s["units"])
    lookup = {k: i for i, k in enumerate(sorted(set(animals)))}
    mice = np.array([lookup[k] for k in animals])
    vc = np.array([k[0] == "VC" for k in animals])
    np.testing.assert_array_equal(vc, np.arange(94212) >= 72370)
    raw = np.concatenate(arrays).astype(np.float64)
    del arrays
    with np.load(stage / "centers.npz") as fit:
        x = transform(raw, vc, fit, condition)
        # Within each dataset centering must be a pure translation even after ZCA.
        for v in [False, True]:
            ids = np.flatnonzero(vc == v)[::257]
            delta = raw[ids] - raw[ids[0]]
            if condition.endswith("_zca"):
                delta = delta @ fit["zca"]
            np.testing.assert_allclose(x[ids] - x[ids[0]], delta, atol=1e-10)
    del raw
    neighbors = exact_neighbors(x, mice, njit(merge_tile))
    verify(x, vc, mice, neighbors)
    stats = {}
    for metric, ids in zip(METRICS, neighbors, strict=True):
        np.save(stage / f"{name}_{metric}_neighbors.npy", ids)
        pct = (vc[ids] == vc[:, None]).mean(axis=1) * 100
        vb_pct, bo_pct = float(pct[~vc].mean()), float(pct[vc].mean())
        stats[metric] = dict(vb=vb_pct, vc=bo_pct, balanced=(vb_pct+bo_pct)/2)
    write_json(output / f"{name}.json", stats)
    print(name, "exact kNN verified", stats, flush=True)
    from umap import UMAP
    for metric in METRICS:
        model = UMAP(**dict(maps.OPTIONS, metric=metric))
        xy = model.fit_transform(x.astype(np.float32))
        if xy.shape != (len(x), 2) or not np.isfinite(xy).all():
            raise ValueError(f"Invalid map {name} {metric}")
        np.save(stage / f"{name}_{metric}.npy", xy)
        stats[metric]["components"] = int(connected_components(model.graph_, directed=False,
                                                            return_labels=False))
        print(name, metric, "UMAP complete", flush=True)
    return stats


def analyze(folder, reference, stage, output, workers):
    from src.artifacts.store import write_json

    sessions = json.loads((folder / "index.json").read_text())["sessions"]
    vb, vm, vi = base.load_means(folder, sessions, "VB", base.ROWS[:4], (103, 54, 72370))
    bo, bm, bi = base.load_means(folder, sessions, "BO", base.COLS[:4], (32, 32, 21842))
    with np.load(reference / "units.npz") as old:
        np.testing.assert_array_equal(np.r_[vi, bi], old["unit_uid"])
        np.testing.assert_array_equal(np.r_[vm, bm], old["mouse"])
    with np.load(reference / "fit.npz") as old:
        zca = old["zca"]
    a, b = center(vb, vm), center(bo, bm)
    np.savez(stage / "centers.npz", vb=a, bo=b, shared=(a+b)/2, zca=zca)
    del vb, bo
    stats = {}
    tasks = [(d, c) for d in DOMAINS for c in CONDITIONS]
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        pending = {pool.submit(analyze_one, folder, stage, output, sessions, d, c): d+"_"+c
                   for d, c in tasks}
        for job in as_completed(pending):
            stats[pending[job]] = job.result()
    write_json(stage / "neighbors.json", stats)


def main():
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMBA_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"
    args.output.mkdir(parents=True, exist_ok=True)
    store = ArtifactStore(args.store)
    source = store.read("analyses", base.PARENT, verify=True)["recipe"]
    ref = store.read("analyses", FIT, verify=True)
    if (ref["recipe"]["parent"] != base.PARENT or ref["files"]["fit.npz"] != FIT_SHA
            or source["entries"]["joint10"]["steps"] != 149978):
        raise ValueError("Unexpected whitening fit or encoder")
    recipe = dict(operation="allen_offset_maps", parent=base.PARENT, fit=FIT, fit_sha256=FIT_SHA,
                  joint=source["entries"]["joint10"], windows=source["windows"], domains=DOMAINS,
                  conditions=CONDITIONS, metrics=METRICS, centering_blocks=base.SHARED,
                  cohort="All VB and VC-BO pretrain and eval. Ordered IDs checked against previous fit.",
                  centers="Equal neurons within mouse, equal mice and blocks. Shared is midpoint of "
                          "VB and VC centers. Subtract before applying fixed original ZCA or identity.",
                  umap={k:v for k,v in maps.OPTIONS.items() if k != "metric"},
                  mixing="Exact other-mouse 10 nearest in 256D, average over neurons per dataset then 50/50",
                  script=file_digest(__file__), imports=[file_digest(m.__file__) for m in (base, maps)],
                  workers=args.workers, implementation=implementation_stamp())
    write_json(args.output / "resolved.json", recipe)
    with store.build("analyses", recipe, "Joint E41 centering and local mixing",
                     [dict(kind="analyses", id=i) for i in (base.PARENT, FIT)]) as (stage, aid):
        if stage is not None:
            analyze(store.path("analyses", base.PARENT), store.path("analyses", FIT), stage,
                    args.output, args.workers)
    store.read("analyses", aid, verify=True)
    root = store.path("analyses", aid)
    with zipfile.ZipFile(args.output / "maps.zip", "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in ["manifest.json", "neighbors.json", "centers.npz",
                     *[f"{d}_{c}_{m}.npy" for d in DOMAINS for c in CONDITIONS for m in METRICS]]:
            z.write(root / name, name)
    inputs = [dict(collectionId=base.PARENT, versionId=base.PARENT),
              dict(collectionId=FIT_COLLECTION, versionId=FIT)]
    outputs = [dict(versionId=aid, path="maps.zip", kind="analysis")]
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
