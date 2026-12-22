"""Independent E41 cosine UMAPs on the displayed slide-50 neuron cohort."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from scripts import allen_stimulus_cosine as base
from scripts import allen_global_stimulus_map as grid
from scripts import allen_replay_scene_grid as replay
from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json


def fit(path, x):
    path.mkdir()
    if x.shape != (grid.VB + grid.BO - 243, 256) or (np.linalg.norm(x, axis=1) == 0).any():
        raise ValueError("Unexpected size or zero vector")
    print(path.name, x.shape, flush=True)
    grid.layout(x, path)


def analyze(folder, stage):
    sessions = json.loads((folder / "index.json").read_text())["sessions"]
    a, am, au = base.load_means(folder, sessions, "VB", base.ROWS[:4], (103, 54, grid.VB))
    b, bm, bu = base.load_means(folder, sessions, "BO", base.COLS[:4], (32, 32, grid.BO))
    keep = (b[:, 0] != b[:, 1]).any(1) | (b[:, 0] != b[:, 2]).any(1)
    np.savez(stage / "units.npz", unit_uid=np.r_[au, bu[keep]], mouse=np.r_[am, bm[keep]])
    if file_digest(stage / "units.npz") != replay.UNIT_HASH:
        raise ValueError("Cohort or unit order differs from slide 50")
    with ProcessPoolExecutor(4, mp_context=mp.get_context("spawn")) as pool:
        jobs = [pool.submit(fit, stage / key, np.concatenate((a[:, i], b[keep, i]), dtype=np.float32))
                for i, key in enumerate(base.ROWS[:4])]
        for job in jobs:
            job.result()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMBA_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"
    args.output.mkdir(exist_ok=True, parents=True)
    store = ArtifactStore(args.store)
    source = store.read("analyses", base.PARENT, verify=True)["recipe"]
    joint = source["entries"]["joint10"]
    if (joint["epoch"], joint["steps"]) != (41, 149978):
        raise ValueError("Unexpected joint checkpoint")
    recipe = dict(operation="allen_matched_stimulus_maps", parent=base.PARENT, joint=joint,
                  pairs=list(zip(base.ROWS[:4], base.COLS[:4])), windows=source["windows"],
                  neurons=[grid.VB, grid.BO-243], units_sha256=replay.UNIT_HASH,
                  layout="Independent raw fit per pair, VB then BO, pretrain and eval. "
                         "Exclude 243 BO units identical across the three shared stimuli.",
                  umap=grid.OPTIONS, script=file_digest(__file__), implementation=implementation_stamp(),
                  imports=[file_digest(m.__file__) for m in (base, grid, grid.maps, replay)])
    write_json(args.output / "resolved.json", recipe)
    with store.build("analyses", recipe, "Separate UMAPs for matched Allen stimulus pairs",
                     [dict(kind="analyses", id=base.PARENT)]) as (stage, aid):
        if stage is not None:
            analyze(store.path("analyses", base.PARENT), stage)
    store.read("analyses", aid, verify=True)
    root = store.path("analyses", aid)
    with ZipFile(args.output / "fits.zip", "w", compression=ZIP_DEFLATED) as z:
        z.write(root / "manifest.json", "manifest.json")
        for key in base.ROWS[:4]:
            for name in ("xy.npy", "component.npy", "graph.json"):
                z.write(root / key / name, key + "/" + name)
    inputs = [dict(collectionId=base.PARENT, versionId=base.PARENT)]
    outputs = [dict(versionId=aid, path="fits.zip", kind="analysis")]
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
