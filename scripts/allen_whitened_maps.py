"""Joint E41 cosine geometry and UMAPs after the shared Allen whitening sweep."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import zipfile

import h5py
import numpy as np

from scripts import allen_stimulus_cosine as base
from scripts import allen_stimulus_whitening as white
from scripts import fit_allen_joint_domains as maps

OPTIONS = dict(maps.OPTIONS, metric="cosine")
DOMAINS = ("gabors", "spontaneous", "flashes", "conservative")
LEVELS = (0, 50, 100)
REPEATS = 2000


def matrix(zca, t):
    return t * zca + (1 - t) * np.eye(len(zca))


def block_means(x, mouse, mean, change):
    # Mean of unit vectors, one per mouse and stimulus. Do not normalize again.
    out = []
    for m in np.unique(mouse):
        y = x[mouse == m]
        if change is not None:
            y = ((y - mean).reshape(-1, len(mean)) @ change).reshape(y.shape)
        norm = np.linalg.norm(y, axis=2)
        if not np.all(norm > 0):
            raise ValueError("Undefined cosine")
        out.append((y / norm[:, :, None]).mean(axis=0))
    return np.asarray(out)


def resample(x, rng):
    # Paired across all blocks for each mouse. The shared transformation stays fixed.
    n = len(x)
    weights = rng.multinomial(n, np.ones(n) / n, size=REPEATS) / n
    return (weights @ x.reshape(n, -1)).reshape(REPEATS, *x.shape[1:])


def geometry(a, b, mean, pcs):
    u, v = a.mean(0), b.mean(0)
    axis = mean / np.linalg.norm(mean)
    sim = u @ v.T
    along = np.outer(u @ axis, v @ axis)
    rng = np.random.default_rng(42)
    draws = 1 - resample(a, rng) @ resample(b, rng).transpose(0, 2, 1)
    winners = draws.argmin(axis=2)
    rates = np.stack([(winners == i).mean(axis=0) for i in range(len(v))], axis=1)
    bands = []
    for directions in (pcs[:, :26], pcs[:, 26:128], pcs[:, 128:]):
        part = (u @ directions) @ (v @ directions).T
        bands.append(part - part.mean(axis=1, keepdims=True))
    np.testing.assert_allclose(sum(bands), sim - sim.mean(1, keepdims=True), atol=1e-12)
    return dict(distance=1-sim, mean_axis_similarity=along, orthogonal_similarity=sim-along,
                vb_axis=u @ axis, bo_axis=v @ axis, vb_length=np.linalg.norm(u, axis=1),
                bo_length=np.linalg.norm(v, axis=1), nearest_fraction=rates,
                gabor_scenes_gap_ci=np.quantile(draws[:, 0, 0] - draws[:, 0, 3], [.025, .975]),
                row_similarity_by_pc=bands)


def fit_one(folder, stage, sessions, domain, strength):
    from scipy.sparse.csgraph import connected_components
    from umap import UMAP

    name = f"{domain}_{strength}"
    blocks, ids = [], []
    for s, key in maps.cohort(sessions, "bo", domain):
        with h5py.File(folder / s["file"], "r") as f:
            blocks.append(f["joint10"][key][:])
        ids.extend([(s["dataset"], s["animal"])] * s["units"])
    lookup = {key: i for i, key in enumerate(sorted(set(ids)))}
    animals = np.array([lookup[k] for k in ids])
    vc = np.array([k[0] == "VC" for k in ids])
    np.testing.assert_array_equal(vc, np.arange(94212) >= 72370)
    with np.load(stage / "fit.npz") as saved:
        y = (np.concatenate(blocks).astype(np.float64) - saved["mean"]) @ matrix(
            saved["zca"], strength / 100)
    del blocks
    if not np.isfinite(y).all() or not np.all(np.linalg.norm(y, axis=1) > 0):
        raise ValueError(name)
    model = UMAP(**OPTIONS)
    xy = model.fit_transform(y.astype(np.float32))
    if xy.shape != (len(vc), 2) or not np.isfinite(xy).all():
        raise ValueError(f"Bad coordinates: {name}")
    np.save(stage / f"{name}.npy", xy)
    print(name, "UMAP complete", flush=True)
    counts, neighbors = maps.other_animal(y, vc, animals, metric="cosine")
    np.save(stage / f"{name}_neighbors.npy", neighbors)
    vb_pct = float(counts[~vc].mean() * 100 / maps.K)
    vc_pct = float(counts[vc].mean() * 100 / maps.K)
    result = dict(vb=vb_pct, vc=vc_pct, balanced=(vb_pct + vc_pct) / 2,
                  components=int(connected_components(model.graph_, directed=False, return_labels=False)))
    print(name, "neighbors", result, flush=True)
    return result


def analyze(folder, stage, output, workers):
    from src.artifacts.store import write_json

    sessions = json.loads((folder / "index.json").read_text())["sessions"]
    vb, vm, vi = base.load_means(folder, sessions, "VB", base.ROWS, (103, 54, 72370))
    bo, bm, bi = base.load_means(folder, sessions, "BO", base.COLS, (32, 32, 21842))
    mean, cov, zca, _ = white.shared_fit([(vb, base.mouse_weights(vm)), (bo, base.mouse_weights(bm))])
    pcs = np.linalg.eigh(cov)[1][:, ::-1]
    np.savez(stage / "fit.npz", mean=mean, zca=zca, covariance=cov)
    np.savez_compressed(stage / "units.npz", unit_uid=np.r_[vi, bi], mouse=np.r_[vm, bm])
    tasks = [(d, s) for d in DOMAINS for s in LEVELS]
    for d in DOMAINS:
        chosen = maps.cohort(sessions, "bo", d)
        j = DOMAINS.index(d)
        if any(key != (base.ROWS if s["dataset"] == "VB" else base.COLS)[j] for s, key in chosen):
            raise ValueError("Block mismatch")
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        pending = {pool.submit(fit_one, folder, stage, sessions, d, s): f"{d}_{s}" for d, s in tasks}
        results = {}
        for t in (None, *white.STRENGTHS):
            change = None if t is None else matrix(zca, t)
            a, b = block_means(vb, vm, mean, change), block_means(bo, bm, mean, change)
            tag = "original" if t is None else f"centered_{round(100*t):03d}"
            results[tag] = {k: np.asarray(v).tolist() for k, v in geometry(a, b, mean, pcs).items()}
        del vb, bo
        write_json(stage / "geometry.json", results)
        shutil.copyfile(stage / "geometry.json", output / "geometry.json")
        print("Geometry ready", flush=True)
        stats = {}
        for job in as_completed(pending):
            stats[pending[job]] = job.result()
    write_json(stage / "neighbors.json", stats)


def main():
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMBA_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"
    args.output.mkdir(parents=True, exist_ok=True)
    store = ArtifactStore(args.store)
    source = store.read("analyses", base.PARENT, verify=True)["recipe"]
    joint = source["entries"]["joint10"]
    if (joint["epoch"], joint["steps"]) != (41, 149978):
        raise ValueError("Unexpected checkpoint")
    recipe = dict(operation="allen_whitened_maps", parent=base.PARENT, joint=joint,
                  rows=base.ROWS, columns=base.COLS, windows=source["windows"],
                  cohort="VB and VC-BO, pretrain and eval. Same ordered units for every map.",
                  fit="Reproduce shared mean and regularized ZCA on raw means with equal datasets, "
                      "blocks and mice, equal neurons per mouse", ridge=white.RIDGE,
                  strengths=white.STRENGTHS, maps_percent=LEVELS, maps_domains=DOMAINS,
                  umap=OPTIONS, mixing="exact cosine 10 nearest other-mouse neurons, balanced datasets",
                  diagnostic="Project animal-balanced mean unit vectors onto original shared mean axis. "
                             "Decompose row-centered similarity by covariance PC ranks 1-26,27-128,129-256.",
                  bootstrap=dict(unit="mouse", paired_blocks=True, fixed_fit=True, samples=REPEATS, seed=42),
                  script=file_digest(__file__), imports=[file_digest(m.__file__) for m in (base, white, maps)],
                  workers=args.workers, implementation=implementation_stamp())
    write_json(args.output / "resolved.json", recipe)
    with store.build("analyses", recipe, "Joint E41 cosine geometry and whitened UMAPs",
                     [dict(kind="analyses", id=base.PARENT)]) as (stage, aid):
        if stage is not None:
            analyze(store.path("analyses", base.PARENT), stage, args.output, args.workers)
    store.read("analyses", aid, verify=True)
    root = store.path("analyses", aid)
    with zipfile.ZipFile(args.output / "maps.zip", "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in ["manifest.json", "geometry.json", "neighbors.json",
                     *[f"{d}_{s}.npy" for d in DOMAINS for s in LEVELS]]:
            z.write(root / name, name)
    inputs = [dict(collectionId=base.PARENT, versionId=base.PARENT)]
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
