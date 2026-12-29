"""Independent AnchorMap fits for full and stimulus-matched joint NuCLR means."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
import json
import multiprocessing as mp
import os
from pathlib import Path
import tempfile

import h5py
import numpy as np

from scripts.fit_allen_joint_domains import DOMAINS, PARENT, cohort
from scripts.run_inductive_anchormap import (
    EXCLUDED, OPTIONS, WHEELS, configure_python_include, project, stage_dependencies,
)
from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json

PANELS = ("full", "gabors", "spontaneous", "flashes")


def select(rows):
    if len(rows) != 161 or len({s["session"] for s in rows}) != 161:
        raise ValueError("Unexpected session inventory")
    dropped = [s for s in rows if str(s["session"]) == EXCLUDED]
    if [(s["dataset"], s["protocol"], s["units"]) for s in dropped] != [("VC", "FC", 634)]:
        raise ValueError("Expected one previously identified zero-timestamp VC session")
    rows = [s for s in rows if str(s["session"]) != EXCLUDED]
    labels = np.repeat([s["dataset"] for s in rows], [s["units"] for s in rows])
    if not np.array_equal(labels, np.repeat(["VB", "VC"], [72370, 39376])):
        raise ValueError("Unexpected cleaned neuron counts or order")
    return rows, labels


def matrix(folder, rows, panel):
    blocks = []
    for s, key in cohort(rows, "all", panel):
        with h5py.File(folder / s["file"], "r") as f:
            ds = f["joint10"][key]
            if (ds.dtype != np.float16 or ds.shape != (s["units"], 256)
                    or ds.attrs["windows"] != s["counts"][key] or s["counts"][key] <= 0):
                raise ValueError(f"Invalid source {s['file']} {key}")
            blocks.append(ds[:].astype(np.float32))
    x = np.concatenate(blocks)
    if x.shape != (111746, 256) or not np.isfinite(x).all():
        raise ValueError(f"Invalid means for {panel}")
    return x


def fit(folder, rows, panel):
    import torch

    x = matrix(folder, rows, panel)
    free, total = torch.cuda.mem_get_info()
    # mem_get_info has already initialized the CUDA context. Keep 1 GiB above the cap.
    allocator_limit = 2 * 2**30
    if free < allocator_limit + 2**30:
        raise RuntimeError(f"Insufficient free GPU memory for {panel}: {free} bytes")
    torch.cuda.set_per_process_memory_fraction(allocator_limit / total)
    print(panel, x.shape, "GPU free bytes", free, flush=True)
    xy = np.asarray(project(x), dtype=np.float32)
    if xy.shape != (len(x), 2) or not np.isfinite(xy).all() or np.any(np.ptp(xy, axis=0) == 0):
        raise ValueError(f"Invalid coordinates for {panel}")
    print(panel, "peak reserved bytes", torch.cuda.max_memory_reserved(), flush=True)
    return xy


def run(root, out):
    store = ArtifactStore(root)
    folder = store.path("analyses", PARENT)
    entry = store.read("analyses", PARENT, verify=True)["recipe"]["entries"]["joint10"]
    if (entry["epoch"], entry["steps"]) != (41, 149978):
        raise ValueError("Unexpected joint checkpoint")
    rows, labels = select(json.loads((folder / "index.json").read_text())["sessions"])
    units = [u["unit_uid"] for s in rows
             for u in json.loads((folder / s["file"]).with_suffix(".json").read_text())["units"]]
    if len(units) != len(labels) or len(set(units)) != len(labels):
        raise ValueError("Inconsistent neuron IDs")
    stamp = implementation_stamp()
    for package in ("anchormap", "faiss-cpu", "triton"):
        stamp["packages"][package] = version(package)
    recipe = dict(operation="joint_allen_anchormap", parent=PARENT, joint=entry,
                  panels={k: DOMAINS[k] for k in PANELS}, excluded_vc_session=EXCLUDED,
                  splits=["pretrain", "eval"], representation="raw 256D", normalization="none",
                  independent_fits=True, anchormap=OPTIONS, wheel_sha256=WHEELS,
                  implementation=stamp, script=file_digest(__file__))
    write_json(out / "resolved.json", recipe)
    results = {}
    for panel in PANELS:
        # Reclaim the full CUDA context before the next fit.
        with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as pool:
            results[panel] = pool.submit(fit, folder, rows, panel).result()
    target = out / "anchormap.npz"
    with target.open("xb") as stream:
        np.savez_compressed(stream, dataset=labels, unit_uid=np.asarray(units), **results)
    write_json(out / "eden-artifacts.json", dict(
        inputs=[dict(collectionId=PARENT, versionId=PARENT)],
        outputs=[dict(versionId=file_digest(target), path=target.name, kind="analysis",
                      seed=OPTIONS["random_state"], epoch=entry["epoch"], step=entry["steps"])]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--python-include", type=Path, required=True)
    args = parser.parse_args()
    out = Path(os.environ["EDEN_OUTPUT_DIR"]).resolve()
    configure_python_include(args.python_include)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stage_dependencies(Path(tmp))
        run(args.store.resolve(), out)
