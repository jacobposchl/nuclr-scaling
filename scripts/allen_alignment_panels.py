"""Compare full-session and matched/mismatched stimulus mixing on identical neurons."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np

from scripts import allen_global_stimulus_map as grid
from scripts import allen_shared_vc_stimuli as shared
from scripts import allen_stimulus_cosine as base
from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json

SOURCE = "1ee793751760608fbf2a24c63587a3217b7df15e67ccee89d84f6a0c0946e5bd"
EXAMPLES = (("full", "full"), ("flashes", "flashes"), ("flashes", "gabors"))
SPECIFIC = {"VB": ["active", "passive"], "BO": ["scenes", "movies"], "FC": ["movies"]}
CONDITIONS = ["full", "shared", "dataset_specific"]


def averaged_conditions(x, protocol):
    """Average raw block vectors per neuron, equally weighting available categories."""
    if x.shape[1] != 1 + len(base.SHARED) + len(SPECIFIC[protocol]):
        raise ValueError("Unexpected number of block means")
    cut = 1 + len(base.SHARED)
    # The identical float32 matrix is used by UMAP and the double-precision search.
    return np.stack([x[:, 0], x[:, 1:cut].mean(1), x[:, cut:].mean(1)], axis=1).astype(np.float32)


def inputs(store, average_blocks=False):
    parent = store.read("analyses", base.PARENT, verify=True)["recipe"]
    ref = store.read("analyses", SOURCE, verify=True)["recipe"]
    if (ref["parent"] != base.PARENT or ref["joint"] != parent["entries"]["joint10"]
            or ref["joint"]["steps"] != 149978 or ref["umap"] != grid.OPTIONS
            or ref["blocks"] != base.SHARED):
        raise ValueError("Mismatch with pooled VC stimulus comparison")
    root = store.path("analyses", base.PARENT)
    reference = store.path("analyses", SOURCE)
    sessions = json.loads((root / "index.json").read_text())["sessions"]
    pieces, ids, animals = [], [], []
    for protocol, expected in shared.COHORT.items():
        keys = ["full", *base.SHARED]
        if average_blocks:
            keys.extend(SPECIFIC[protocol])
        x, mouse, uid = base.load_means(root, sessions, protocol, keys, expected)
        varying = (x[:, 1] != x[:, 2]).any(1) | (x[:, 1] != x[:, 3]).any(1)
        kept = x[varying]
        pieces.append(averaged_conditions(kept, protocol) if average_blocks else kept)
        ids.extend(uid[varying])
        animals.extend(mouse[varying])
    with np.load(reference / "units.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(ids, f["unit_uid"])
        np.testing.assert_array_equal(animals, f["mouse"])
        np.testing.assert_array_equal(f["protocol"], np.repeat(["VB", "BO", "FC"], [72370, 21599, 17534]))
    a = np.unique(animals[:grid.VB], return_inverse=True)[1]
    b = np.unique(animals[grid.VB:], return_inverse=True)[1]
    if len(set(a)) != 54 or len(set(b)) != 57:
        raise ValueError("Unexpected mouse cohort")
    if average_blocks:
        return np.concatenate(pieces), np.r_[a, b+54], None, ref["joint"]
    with (reference / "raw" / "mixing.csv").open() as stream:
        table = list(csv.DictReader(stream))
    if [(r["vb"], r["vc"]) for r in table] != [(u, v) for u in base.SHARED for v in base.SHARED]:
        raise ValueError("Unexpected block order")
    mat = np.array([float(r["balanced_cross_pct"]) for r in table]).reshape(3, 3)
    return np.concatenate(pieces), np.r_[a, b+54], mat, ref["joint"]


def baseline(x, mice, return_counts=False):
    """Use the same exhaustive double-precision cosine search as the nine block pairs."""
    from numba import njit
    from scipy.spatial.distance import cdist

    x = np.array(x, dtype=np.float64, order="C", copy=True)
    norms = np.linalg.norm(x, axis=1)
    if not np.all(norms > 0):
        raise ValueError("Zero-length embeddings")
    x /= norms[:, None]
    _, ids = grid.search(x, x, mice, mice, 0, njit(nogil=True)(grid.merge_tile))
    if np.any(mice[ids] == mice[:, None]) or np.any(np.diff(np.sort(ids), axis=1) == 0):
        raise ValueError("Invalid other-mouse neighbor list")
    probe = np.linspace(0, len(x)-1, 20, dtype=int)
    d = cdist(x[probe], x, "cosine")
    d[mice[probe, None] == mice] = np.inf
    np.testing.assert_allclose(np.take_along_axis(d, ids[probe], axis=1),
                               np.sort(np.partition(d, grid.K-1)[:, :grid.K]), atol=1e-10, rtol=1e-10)
    counts = np.sum((ids >= grid.VB) != (np.arange(len(ids)) >= grid.VB)[:, None], axis=1)
    if return_counts:
        return counts.astype(np.uint8)
    return np.array([counts[:grid.VB].mean(), counts[grid.VB:].mean()]) * (100 / grid.K)


def project_and_score(x, mice, path):
    """Independently fit and score the very same neurons and vectors."""
    if x.shape != (111503, 256) or not np.isfinite(x).all():
        raise ValueError("Invalid input matrix")
    path.mkdir()
    sha = hashlib.sha256(x).hexdigest()
    grid.layout(x.copy(), path)
    if hashlib.sha256(x).hexdigest() != sha:
        raise ValueError("Projection modified source vectors")
    counts = baseline(x, mice, return_counts=True)
    print(path.name, "cross neighbors", int(counts.sum()), flush=True)
    return counts, sha


def averaged_analysis(out, x, mice, recipe):
    recipe.update(panels=CONDITIONS, specific=SPECIFIC,
                  metric="Equal mean of raw category vectors per neuron before both analyses. "
                         "Full uses the original session mean. For each condition, compute the "
                         "fraction of 10 nearest cosine neighbors from other mice in 256D "
                         "belonging to the other dataset. Weight query datasets equally.")
    write_json(out / "resolved.json", recipe)
    with ProcessPoolExecutor(3, mp_context=mp.get_context("spawn")) as pool:
        jobs = [pool.submit(project_and_score, np.ascontiguousarray(x[:, i]), mice, out / name)
                for i, name in enumerate(CONDITIONS)]
        counts, hashes = zip(*(job.result() for job in jobs))
    counts = np.stack(counts)
    directions = np.stack([counts[:, :grid.VB].mean(1), counts[:, grid.VB:].mean(1)], axis=1)
    directions *= 100 / grid.K
    scores = directions.mean(1)
    xy = np.stack([np.load(out / name / "xy.npy") for name in CONDITIONS])
    print(CONDITIONS, scores, flush=True)
    target = out / "averaged.npz"
    np.savez_compressed(target, xy=xy, conditions=CONDITIONS, scores=scores,
                        directions=directions, counts=counts, matrix_sha256=hashes, mouse=mice)
    return target


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--store", type=Path, required=True)
    args.add_argument("--average-blocks", action="store_true",
                      help="Average each neuron's block vectors before scoring and projecting")
    opts = args.parse_args()
    out = Path(os.environ["EDEN_OUTPUT_DIR"])
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMBA_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = "1"
    from threadpoolctl import threadpool_limits

    x, mice, mat, joint = inputs(ArtifactStore(opts.store), opts.average_blocks)
    keys = ["full", *base.SHARED]
    recipe = dict(joint=joint, parent=base.PARENT, reference=SOURCE, umap=grid.OPTIONS,
                  panels=EXAMPLES, order="Reference units.npz, VB then VC BO then VC FC",
                  metric="Cross-dataset fraction of 10 cosine neighbors from other mice in 256D. "
                         "Average the two query directions equally, then average block pairs equally.",
                  blocks=base.SHARED, script=file_digest(__file__), implementation=implementation_stamp())
    with threadpool_limits(1):
        if opts.average_blocks:
            target = averaged_analysis(out, x, mice, recipe)
        else:
            target = pair_analysis(out, x, mice, recipe, keys, mat)
    write_json(out / "eden-artifacts.json", dict(
        inputs=[dict(collectionId=base.PARENT, versionId=base.PARENT)],
        outputs=[dict(versionId=file_digest(target), path=target.name, kind="analysis",
                      seed=grid.OPTIONS["random_state"], epoch=joint["epoch"], step=joint["steps"])]))


def pair_analysis(out, x, mice, recipe, keys, mat):
    write_json(out / "resolved.json", recipe)
    with ProcessPoolExecutor(3, mp_context=mp.get_context("spawn")) as pool:
        jobs = []
        for i, (vb, vc) in enumerate(EXAMPLES):
            dest = out / f"panel{i}"
            dest.mkdir()
            raw = np.concatenate([x[:grid.VB, keys.index(vb)], x[grid.VB:, keys.index(vc)]],
                                 dtype=np.float32)
            jobs.append(pool.submit(grid.layout, raw, dest))
        directions = baseline(x[:, 0], mice)
        scores = np.array([directions.mean(), np.trace(mat)/3, mat[~np.eye(3, dtype=bool)].mean()])
        print("Full, matched, mismatched", scores, flush=True)
        for job in jobs:
            job.result()
    maps = np.stack([np.load(out / f"panel{i}" / "xy.npy") for i in range(3)])
    if maps.shape != (3, 111503, 2) or not np.isfinite(maps).all():
        raise ValueError("Unexpected map shape or non-finite coordinates")
    target = out / "alignment.npz"
    np.savez_compressed(target, xy=maps, scores=scores, pairs=mat, full_directions=directions,
                        examples=np.asarray(EXAMPLES))
    return target


if __name__ == "__main__":
    main()
