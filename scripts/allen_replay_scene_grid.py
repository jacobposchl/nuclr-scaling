"""E41 cosine mixing on a fixed cohort, optionally centering on all four blocks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from numba import njit
from threadpoolctl import threadpool_limits

from scripts import allen_global_stimulus_map as grid
from scripts import allen_residual_stimulus_maps as residuals
from scripts import allen_stimulus_cosine as base
from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json

# Artifact 31f761e1... (three-block residual map), ordered VB then BO.
UNIT_HASH = "f597559216a3126bca16744f4177858f092d40df2cca67df165720840baaf8db"


def center_four(x):
    """Verify the fourth residual is a positive rescaling of the three-block result."""
    fourth = np.zeros_like(x[:, 3])
    for i, weight in enumerate((-1 / 3, -1 / 3, -1 / 3, 1.)):
        z = x[:, i]
        fourth += weight * (z / np.linalg.norm(z, axis=1, keepdims=True))
    norms = residuals.residualize(x, 4)
    np.testing.assert_allclose(x[:, 3], 0.75 * fourth, atol=1e-12, rtol=1e-12)
    return dict(count=len(x), min_norm=float(norms.min()),
                max_fourth_error=float(np.abs(x[:, 3] - 0.75 * fourth).max()))


def analyze(folder, stage, workers, center):
    sessions = json.loads((folder / "index.json").read_text())["sessions"]
    a, am, au = base.load_means(folder, sessions, "VB", base.ROWS[:4], (103, 54, grid.VB))
    b, bm, bu = base.load_means(folder, sessions, "BO", base.COLS[:4], (32, 32, grid.BO))
    keep = (b[:, 0] != b[:, 1]).any(1) | (b[:, 0] != b[:, 2]).any(1)
    if (~keep).sum() != 243 or len(np.unique(bm[~keep])) != 2:
        raise ValueError("Unexpected repeated BO blocks")
    np.savez(stage / "units.npz", unit_uid=np.r_[au, bu[keep]], mouse=np.r_[am, bm[keep]])
    if file_digest(stage / "units.npz") != UNIT_HASH:
        raise ValueError("Cohort or unit order differs from the residual map")
    np.save(stage / "bo_indices.npy", np.flatnonzero(keep))
    mice = np.r_[np.unique(am, return_inverse=True)[1], 54 + np.unique(bm, return_inverse=True)[1][keep]]
    b = b[keep]
    if center:
        checks = dict(VB=center_four(a), BO=center_four(b))
        write_json(stage / "checks.json", checks)
        print("Verified four-block residuals", checks, flush=True)
    blocks = [np.ascontiguousarray(x[:, i]) for x in (a, b) for i in range(4)]
    del a, b
    with threadpool_limits(limits=1, user_api="blas"), ThreadPoolExecutor(workers) as pool:
        grid.score_grid(blocks, mice, stage, pool, njit(nogil=True)(grid.merge_tile))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--center-four", action="store_true",
                   help="Subtract each neuron's mean over its four L2-normalized block vectors.")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    store = ArtifactStore(args.store)
    source = store.read("analyses", base.PARENT, verify=True)["recipe"]
    joint = source["entries"]["joint10"]
    if (joint["epoch"], joint["steps"]) != (41, 149978):
        raise ValueError("Unexpected joint checkpoint")
    recipe = dict(operation="allen_replay_scene_grid", parent=base.PARENT, joint=joint,
                  rows=base.ROWS[:4], columns=base.COLS[:4], windows=source["windows"],
                  neurons=[grid.VB, grid.BO-243], units_sha256=UNIT_HASH,
                  exclusion="Exclude BO units identical across all three shared blocks.",
                  transform=("Subtract each neuron's mean of four unit vectors, including "
                             "VB replay or BO natural scenes." if args.center_four else "Raw means."),
                  mixing="Exact cosine 10NN in 256D for each block pair, other mice only. "
                  "Average the two query directions equally.",
                  script=file_digest(__file__),
                  imports=[file_digest(m.__file__) for m in (base, grid.maps, grid, residuals)],
                  workers=args.workers, implementation=implementation_stamp())
    write_json(args.output / "resolved.json", recipe)
    with store.build("analyses", recipe, "VB and VC-BO mixing including replay vs scenes",
                     [dict(kind="analyses", id=base.PARENT)]) as (stage, aid):
        if stage is not None:
            analyze(store.path("analyses", base.PARENT), stage, args.workers, args.center_four)
    store.read("analyses", aid, verify=True)
    root = store.path("analyses", aid)
    with ZipFile(args.output / "replay.zip", "w", compression=ZIP_DEFLATED) as z:
        for name in ("manifest.json", "mixing.csv", "bo_indices.npy"):
            z.write(root / name, name)
        if args.center_four:
            z.write(root / "checks.json", "checks.json")
    inputs = [dict(collectionId=base.PARENT, versionId=base.PARENT)]
    outputs = [dict(versionId=aid, path="replay.zip", kind="analysis")]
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
