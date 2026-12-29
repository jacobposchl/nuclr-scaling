"""Exact VB/VC mixing for the first 1 through 100 cosine neighbors."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from scripts import allen_global_stimulus_map as grid


MAX_K = 100
# From allen_alignment_panels --average-blocks, in its original unit order.
# Each entry stores the float32 matrix digest, uint8 count digest and balanced percent.
REFERENCE_FILE = "9accaf88380ca7e01bfa43945eabff28594fd7ff49af0e1c0ee693f2feaee8ac"
REFERENCE = {
    "session": ("05aadc457e39e05f36c31a9f3a370db56d610ecbeb85dece0795efdadd54b4c3",
                "02c262aaefcbe1f23759ad8a394095da8048967c1ff53758fbf62d8f6b3619f6",
                5.0513261921895936),
    "similar": ("10ff401a1382a942a0df3d5cfea85a5d5dab7b3df339e8383e3dcd8d6076f6f5",
                "bd7cc3b4e5531cdcfd60df54f0ac3fbf96417aa04ddb068fcb63758a81609932",
                10.675514329044454),
    "different": ("c7f530210662cf7062b941b55d96f8b80e012dc1d6ab664ac9de10e8016a2d29",
                  "fef9ba472f0be90e6bb8e64a210661247f6283d41990a3e59646906a159bb9ea",
                  3.970455657183322),
}


def session_groups(index, uids, animals, mice, vb):
    """Recover dataset/session prefixes in the exact units.npz order checked by panels.inputs."""
    datasets = {"VB": "allen_visual_behavior", "VC": "allen_visual_coding"}
    lookup = {f"{datasets[row['dataset']]}/{row['session']}": row for row in index}
    if len(lookup) != len(index) or len(uids) != len(mice) or len(set(uids)) != len(uids):
        raise ValueError("Duplicate sessions, duplicate neurons or inconsistent row counts")
    # The registry percent-encodes slashes in local unit IDs.
    names, sessions, sizes = np.unique([uid.rsplit("/", 1)[0] for uid in uids],
                                       return_inverse=True, return_counts=True)
    if not set(names).issubset(lookup):
        raise ValueError("Unit IDs refer to unknown recordings")
    rows = [lookup[name] for name in names]
    if (not np.array_equal(np.asarray([r["animal"] for r in rows])[sessions], animals)
            or not np.array_equal(np.asarray([r["dataset"] for r in rows])[sessions],
                                  np.repeat(["VB", "VC"], [vb, len(uids) - vb]))
            or (sizes > [r["units"] for r in rows]).any()):
        raise ValueError("Recording metadata disagree with the retained neurons")
    summary = {}
    eligible = np.zeros(len(uids), dtype=bool)
    offset = 0
    for dataset, part in (("VB", slice(None, vb)), ("VC", slice(vb, None))):
        mouse_ids, inverse = np.unique(animals[part], return_inverse=True)
        if not np.array_equal(inverse + offset, mice[part]):
            raise ValueError("Mouse indices disagree with the reference order")
        offset += len(mouse_ids)
        _, first = np.unique(sessions[part], return_index=True)
        n = np.bincount(inverse[first], minlength=len(mouse_ids))
        eligible[part] = n[inverse] > 1
        summary[dataset] = dict(
            sessions=len(first), mice=len(n), mice_with_multiple_sessions=int((n > 1).sum()),
            mice_by_session_count={str(k): int((n == k).sum()) for k in np.unique(n)},
            queries_with_other_session=int(eligible[part].sum()), queries=len(inverse))
    return sessions, eligible, summary


def session_neighbors(ids, mice, eligible, vb):
    """After excluding the recording, a same-mouse neighbor must be from another session."""
    same = mice[ids[:, :10]] == mice[:, None]
    if same[~eligible].any():
        raise ValueError("Same-mouse neighbor for a single-session mouse")
    summary = {}
    for name, part in (("VB", slice(None, vb)), ("VC", slice(vb, None))):
        subset = same[part][eligible[part]]
        summary[name] = dict(all_queries=float(100 * same[part].mean()),
                             eligible_queries=float(100 * subset.mean()) if len(subset) else None)
    return summary


def nearest(raw, mice, k, merge, workers, query_block=512, ref_block=8192, *,
            include_same_mouse=False, exclude_sessions=None):
    """Keep the original tile sizes and break equal cosine scores by smaller row ID."""
    x = np.array(raw, dtype=np.float64, order="C", copy=True)
    norms = np.linalg.norm(x, axis=1)
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise ValueError("Invalid embedding norms")
    x /= norms[:, None]
    ids = np.full((len(x), k), -1, dtype=np.int32)
    # merge_tile excludes candidates sharing the query's group. One group per
    # neuron excludes only the query row, even when other vectors are identical.
    groups = np.arange(len(x)) if include_same_mouse else mice
    if exclude_sessions is not None:
        if include_same_mouse or exclude_sessions.shape != (len(x),):
            raise ValueError("Invalid session exclusion")
        groups = exclude_sessions

    def search(i):
        rows = slice(i, i + query_block)
        scores = np.full((len(x[rows]), k), -np.inf)
        for j in range(0, len(x), ref_block):
            tile = slice(j, j + ref_block)
            merge(x[rows] @ x[tile].T, i, j, groups, groups[tile], scores, ids[rows])

    with threadpool_limits(1, user_api="blas"), ThreadPoolExecutor(workers) as pool:
        list(pool.map(search, range(0, len(x), query_block)))
    if ((ids < 0).any() or (ids >= len(x)).any() or (ids == np.arange(len(x))[:, None]).any()
            or (np.diff(np.sort(ids), axis=1) == 0).any()):
        raise ValueError("Invalid neighbor indices")
    if not include_same_mouse and (groups[ids] == groups[:, None]).any():
        raise ValueError("Neighbor belongs to excluded group")
    probe = np.linspace(0, len(x) - 1, min(20, len(x)), dtype=int)
    d = cdist(x[probe], x, "cosine")
    if include_same_mouse:
        d[np.arange(len(probe)), probe] = np.inf
    elif exclude_sessions is not None:
        d[exclude_sessions[probe, None] == exclude_sessions] = np.inf
    else:
        d[mice[probe, None] == mice] = np.inf
    np.testing.assert_allclose(np.take_along_axis(d, ids[probe], axis=1),
                               np.sort(np.partition(d, k - 1)[:, :k]), atol=1e-10, rtol=1e-10)
    return ids


def mixing(ids, vb):
    """Compute percentages for every prefix, weighting the two query datasets equally."""
    cross = (ids >= vb) != (np.arange(len(ids)) >= vb)[:, None]
    counts = np.cumsum(cross, axis=1, dtype=np.uint8)
    directions = np.stack([counts[:vb].mean(0), counts[vb:].mean(0)])
    directions *= 100 / np.arange(1, ids.shape[1] + 1)
    return directions.mean(0), counts[:, 9]


def check_reference(name, counts, score, *, include_same_mouse=False):
    _, expected_hash, expected_score = REFERENCE[name]
    digest = hashlib.sha256(counts.tobytes()).hexdigest()
    if include_same_mouse:
        # All added candidates come from the query's own dataset.
        if not 0 <= score <= expected_score + 1e-10:
            raise ValueError(f"{name} inclusive 10-NN outside [0, {expected_score}]: {score}")
    elif digest != expected_hash or abs(score - expected_score) > 1e-10:
        raise ValueError(f"{name} 10-NN mismatch: {digest} ({score}%), expected "
                         f"{expected_hash} ({expected_score}%). Check ties and numeric precision.")
    return digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=8)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--include-same-mouse", action="store_true",
                      help="Allow other neurons from the query mouse, excluding the query itself")
    mode.add_argument("--exclude-same-session", action="store_true",
                      help="Exclude the query recording, allowing other sessions of the same mouse")
    args = parser.parse_args()
    from numba import njit
    from scripts import allen_alignment_panels as panels
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json

    out = Path(os.environ["EDEN_OUTPUT_DIR"])
    store = ArtifactStore(args.store)
    x, mice, _, joint = panels.inputs(store, average_blocks=True)
    if x.shape != (111503, 3, 256) or panels.CONDITIONS != ["full", "shared", "dataset_specific"]:
        raise ValueError("Unexpected cohort or condition order")
    sessions, cohort = None, None
    exclusion = "the query neuron only" if args.include_same_mouse else "all neurons of the query mouse"
    if args.exclude_same_session:
        exclusion = "all neurons of the query recording session"
        root = store.path("analyses", panels.base.PARENT)
        index = json.loads((root / "index.json").read_text())["sessions"]
        with np.load(store.path("analyses", panels.SOURCE) / "units.npz", allow_pickle=False) as ref:
            sessions, eligible, cohort = session_groups(index, ref["unit_uid"], ref["mouse"],
                                                        mice, grid.VB)
        if (cohort["VB"]["mice_by_session_count"] != {"1": 5, "2": 49}
                or cohort["VB"]["queries_with_other_session"] != 68653
                or cohort["VC"]["mice_by_session_count"] != {"1": 57}):
            raise ValueError("Unexpected retained recording cohort")
        print("Retained recording cohort", cohort, flush=True)
    merge = njit(nogil=True)(grid.merge_tile)
    curves, checks = {}, {}
    for i, name in enumerate(REFERENCE):
        raw = np.ascontiguousarray(x[:, i])
        digest = hashlib.sha256(raw).hexdigest()
        if digest != REFERENCE[name][0]:
            raise ValueError(f"Unexpected {name} matrix SHA256: {digest}")
        ids = nearest(raw, mice, MAX_K, merge, args.workers,
                      include_same_mouse=args.include_same_mouse, exclude_sessions=sessions)
        curve, counts = mixing(ids, grid.VB)
        count_hash = check_reference(name, counts, curve[9],
                                     include_same_mouse=args.include_same_mouse or args.exclude_same_session)
        checks[name] = dict(matrix_sha256=digest, counts10_sha256=count_hash,
                            pct10=float(curve[9]), panel=panels.CONDITIONS[i])
        if args.exclude_same_session:
            checks[name]["same_mouse_other_session_pct10"] = session_neighbors(
                ids, mice, eligible, grid.VB)
        curves[name] = curve
        print(name, "10-NN", curve[9], flush=True)

    table, metadata = out / "mixing.csv", out / "resolved.json"
    with table.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["k", *curves])
        writer.writerows(zip(range(1, MAX_K + 1), *curves.values(), strict=True))
    write_json(metadata, dict(
        joint=joint, parent=panels.base.PARENT, reference=panels.SOURCE,
        averaged_npz_sha256=REFERENCE_FILE, checks=checks, blocks=panels.base.SHARED,
        specific=panels.SPECIFIC, units=dict(VB=grid.VB, VC=len(x) - grid.VB),
        include_same_mouse=args.include_same_mouse, exclude_same_session=args.exclude_same_session,
        excluded=exclusion, recording_cohort=cohort,
        metric="Mean of the two dataset-specific percentages of cross-dataset neighbors "
               f"among the first k=1..100 neighbors in 256D, excluding {exclusion}. Session mean or "
               "equal mean of available raw block vectors, then float64 cosine similarity. "
               "Ties favor earlier rows in reference units.npz.",
        workers=args.workers, script=file_digest(__file__), implementation=implementation_stamp()))
    write_json(out / "eden-artifacts.json", dict(
        inputs=[dict(collectionId=panels.base.PARENT, versionId=panels.base.PARENT)],
        outputs=[dict(versionId=file_digest(p), path=p.name, kind="analysis",
                      epoch=joint["epoch"], step=joint["steps"]) for p in (table, metadata)]))


if __name__ == "__main__":
    main()
