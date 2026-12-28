"""Fit separate CUDA AnchorMaps to four final inductive NuCLR encoders.

Run as a module with --store and EDEN_OUTPUT_DIR. Both animal splits participate
in each unsupervised fit. Only the joint encoder pools across datasets.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
import multiprocessing
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

import numpy as np

EPOCHS = {"VB": 112, "VC": 214, "IBL": 50, "joint10": 41}
DATASETS = ("VB", "VC", "IBL")
EXCLUDED = "816200189"
OPTIONS = dict(device="cuda", random_state=42)
COLLECTIONS = {"VB": "nuclr-art-ws-collections-vb", "VC": "nuclr-art-ws-collections-vc",
               "IBL": "nuclr-checkpoints-061dk8lx", "joint10": "nuclr-art-betty-extract"}
# Python 3.12 Linux x86-64. Keep the workstation environment unchanged.
WHEELS = {
    "anchormap==0.3.0": "1a723ef2f8d1cbdddfd9fe79aa712314f38d4c94dac4c4e79f3c49b7896f302f",
    "faiss-cpu==1.16.1": "244e8e0a49a947387df07315d94be3d476f643daa00edcde723815ec8abec8a3",
}


def configure_python_include(folder):
    """Let Triton's compiler find compatible headers in this job and its workers."""
    folder = folder.resolve()
    if not (folder / "Python.h").is_file() or os.pathsep in str(folder):
        raise ValueError("Expected a single include directory containing Python.h")
    header = (folder / "patchlevel.h").read_text()
    macros = dict(re.findall(r"(?m)^\s*#define\s+PY_(MAJOR|MINOR)_VERSION\s+(\d+)\b", header))
    if macros != {"MAJOR": str(sys.version_info.major), "MINOR": str(sys.version_info.minor)}:
        raise ValueError("Python header major/minor version differs from the interpreter")
    current = os.environ.get("CPATH")
    os.environ["CPATH"] = current + os.pathsep + str(folder) if current else str(folder)


def stage_dependencies(folder):
    requirements = folder / "requirements.txt"
    requirements.write_text("".join(f"{pkg} --hash=sha256:{sha}\n" for pkg, sha in WHEELS.items()))
    target = folder / "packages"
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-cache-dir", "--no-deps",
                    "--only-binary=:all:", "--require-hashes", "--target", str(target),
                    "-r", str(requirements)], check=True)
    sys.path.insert(0, str(target))


def select(root):
    from scripts.decode_inductive_scaling import entries, matched_index
    from src.artifacts.store import ArtifactStore

    selected = {e["model"]: e for e in entries(root) if e["epoch"] == EPOCHS[e["model"]]}
    if selected.keys() != EPOCHS.keys():
        raise ValueError("Missing final encoder")
    for d in DATASETS:
        single, joint = selected[d], selected["joint10"]
        ref = matched_index(ArtifactStore(root / single["source"]), single["collection_id"], d)
        if not ref or ref != matched_index(ArtifactStore(root / joint["source"]), joint["collection_id"], d):
            raise ValueError(f"Unmatched units, splits or windows for {d}")
    return selected


def inputs(root, entry):
    from scripts.decode_inductive_scaling import SESSIONS, check_split, load
    from src.artifacts.store import ArtifactStore, file_digest

    model = entry["model"]
    store = ArtifactStore(root / entry["source"])
    folder = store.path("collections", entry["collection_id"])
    matrices, metadata, counts = [], [], {}
    for d in (DATASETS if model == "joint10" else (model,)):
        rows, x, _, payloads = load(store, entry, d, True)
        check_split(rows, SESSIONS[d])
        for p in payloads:
            path = folder / p["shard"] / "embeddings.h5"
            if file_digest(path) != p["published_hdf5_sha256"]:
                raise ValueError(f"Embedding checksum mismatch for {model}/{d}/{p['shard']}")
        if d == "VC":
            drop = np.array([str(r["session_id"]) == EXCLUDED for r in rows])
            if drop.sum() != 634 or any(rows[i]["split"] != "pretrain" or rows[i]["firing_rate_hz"] != 0
                                        for i in np.flatnonzero(drop)):
                raise ValueError("Expected 634 silent VC pretraining units in the excluded session")
            x = x[~drop]
            rows = [r for r, excluded in zip(rows, drop) if not excluded]
        counts[d] = {s: sum(r["split"] == s for r in rows) for s in ("pretrain", "eval")}
        matrices.append(x)
        metadata.extend((r["unit_uid"], d, r["split"], r["session_id"], r["subject_uid"],
                         r["brain_region"], r["firing_rate_hz"]) for r in rows)
    features = np.concatenate(matrices) if len(matrices) > 1 else matrices[0]
    names = ("unit_uid", "dataset", "split", "session_id", "subject", "brain_region", "firing_rate_hz")
    columns = {k: np.asarray(values, dtype=float if k == "firing_rate_hz" else str)
               for k, values in zip(names, zip(*metadata))}
    if features.shape != (len(set(columns["unit_uid"])), 256):
        raise ValueError("Duplicate neurons or unexpected feature width")
    return features, columns, counts


def project(x):
    import torch
    from anchormap import AnchorMap

    if not torch.cuda.is_available():
        raise RuntimeError("AnchorMap requires CUDA for this run")
    mapper = AnchorMap(**OPTIONS)
    print("AnchorMap parameters", mapper.resolved_params(), flush=True)
    xy = mapper.fit_transform(x)
    print("AnchorMap", mapper.device_, mapper.info_, "peak allocated bytes",
          torch.cuda.max_memory_allocated(), flush=True)
    return xy


def fit(root, output, entry):
    from src.artifacts.store import file_digest

    model = entry["model"]
    x, columns, counts = inputs(root, entry)
    print(model, x.shape, counts, flush=True)
    start = time.monotonic()
    xy = np.asarray(project(x), dtype=np.float32)
    if xy.shape != (len(x), 2) or not np.isfinite(xy).all():
        raise ValueError(f"Invalid projection for {model}")
    path = output / f"{model}.npz"
    with path.open("xb") as stream:
        np.savez_compressed(stream, xy=xy, **columns)
    print(model, "fit complete in", round(time.monotonic() - start, 1), "s", flush=True)
    return counts, dict(versionId=file_digest(path), path=path.name, kind="analysis",
                        seed=OPTIONS["random_state"], epoch=entry["epoch"], step=entry["steps"])


def run(root, output, selected, job_deps):
    from src.artifacts.store import file_digest, implementation_stamp, write_json

    stamp = implementation_stamp()
    for package in ("anchormap", "faiss-cpu", "triton"):
        stamp["packages"][package] = version(package)
    sources = (Path(__file__).name, "decode_inductive_scaling.py",
               "decode_scaling_logistic.py", "compare_e10_visual_regions.py")
    recipe = dict(operation="inductive_anchormap", entries=selected, representation="raw unit_mean",
                  dimension=256, standardize=False, splits=["pretrain", "eval"],
                  pooled_joint_order=DATASETS, excluded=dict(dataset="VC", session_id=EXCLUDED, units=634),
                  anchormap=OPTIONS, wheel_sha256=WHEELS if job_deps else {}, implementation=stamp,
                  scripts={s: file_digest(Path(__file__).with_name(s)) for s in sources})
    write_json(output / "resolved.json", recipe)
    parents = [dict(collectionId=COLLECTIONS[m], versionId=e["checkpoint_id" if m == "IBL" else "collection_id"])
               for m, e in selected.items()]
    counts, outputs = {}, []
    for model in EPOCHS:
        # Releasing the process also releases the CUDA context before the next fit.
        with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
            counts[model], result = pool.submit(fit, root, output, selected[model]).result()
        if model == "joint10" and counts[model] != {d: counts[d][d] for d in DATASETS}:
            raise ValueError("Mismatched single and joint cohort counts")
        outputs.append(result)
        write_json(output / "counts.json", counts)
        try:
            from eden_compute.manifest import write_manifest
        except ImportError:
            write_json(output / "eden-artifacts.json", dict(inputs=parents, outputs=outputs))
        else:
            write_manifest(inputs=parents, outputs=outputs, output_dir=output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--job-deps", action="store_true",
                        help="Stage pinned AnchorMap and FAISS wheels for this job only")
    parser.add_argument("--python-include", type=Path,
                        help="Append matching Python headers to this job's compiler include path")
    args = parser.parse_args()
    if args.python_include is not None:
        configure_python_include(args.python_include)
    output = Path(os.environ["EDEN_OUTPUT_DIR"]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    root = args.store.resolve()
    selected = select(root)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        if args.job_deps:
            stage_dependencies(Path(tmp))
        run(root, output, selected, args.job_deps)


if __name__ == "__main__":
    main()
