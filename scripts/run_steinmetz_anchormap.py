"""Fit one AnchorMap per seed-42 encoder on the same held-out Steinmetz neurons."""

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import urllib.request
from zipfile import ZipFile

import numpy as np

from scripts.evaluate_steinmetz_fixed_vis import COLLECTION, ENTRY
from scripts.evaluate_steinmetz_only import EMBEDDINGS
from scripts.evaluate_steinmetz_regions import FOUR, SPEC, target_data
from scripts.evaluate_steinmetz_single import DATA
from scripts.evaluate_steinmetz_source_transfer import MICE, conditions
from scripts.transfer_steinmetz_vis import DATA_SHA, check, load_units
from src.artifacts.store import ArtifactStore, file_digest, write_json


# Linux x86-64, CPython 3.12. Keep the checkout and shared environment unchanged.
WHEELS = {
    ("https://files.pythonhosted.org/packages/22/d3/3f96fbe122223566389b374248a64fe72af175f452eecc304d5c9a9c8340/"
     "anchormap-0.3.0-cp312-cp312-manylinux_2_28_x86_64.whl"):
        "1a723ef2f8d1cbdddfd9fe79aa712314f38d4c94dac4c4e79f3c49b7896f302f",
    ("https://files.pythonhosted.org/packages/09/50/8575f870e9cda29e17a5a85bc7452d7541dff874c56e13c25eb07150e9cd/"
     "faiss_cpu-1.16.1-cp310-abi3-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl"):
        "244e8e0a49a947387df07315d94be3d476f643daa00edcde723815ec8abec8a3",
}
ENCODERS = ("Steinmetz", "VB", "VC", "IBL", "Joint")


def stage_dependencies(folder, wheel_dir):
    for url, digest in WHEELS.items():
        filename = url.rsplit("/", 1)[1]
        wheel = folder / filename
        if wheel_dir is None:
            with urllib.request.urlopen(url, timeout=45) as stream, wheel.open("xb") as dest:
                shutil.copyfileobj(stream, dest)
        else:
            shutil.copyfile(wheel_dir / filename, wheel)
        check(file_digest(wheel) == digest, f"Unexpected wheel hash for {filename}")
        with ZipFile(wheel) as archive:
            archive.extractall(folder)
    sys.path.insert(0, str(folder))


def held_out(store, spec, units, name, entry, target):
    mapping = dict(spec, steinmetz={name: target})
    x, ids, mice, _, labels, split = target_data(store, entry, mapping, units, name)
    sel = np.flatnonzero(split == "test")
    sel = sel[np.argsort(ids[sel])]
    ids, mice, labels = ids[sel], mice[sel], labels[sel]
    check(len(ids) == len(np.unique(ids)) == 7137 and set(mice) == set(MICE),
          f"Unexpected held-out cohort for {name}")
    check(tuple(np.count_nonzero(labels == k) for k in FOUR) == (2693, 193, 1819, 2432),
          f"Unexpected region counts for {name}")
    return np.ascontiguousarray(x[sel], dtype=np.float32), (ids, mice, labels)


def run(store, processed, output):
    import torch
    from anchormap import AnchorMap

    check(torch.cuda.is_available(), "CUDA required for AnchorMap")
    spec = json.loads(SPEC.read_text())
    units = load_units(processed, file_digest)
    models = [("Steinmetz", ENTRY, EMBEDDINGS, COLLECTION)]
    models.extend((name, entry, collection, target)
                  for name, entry, _, collection, target in conditions(spec))
    check(tuple(m[0] for m in models) == ENCODERS, "Unexpected encoder order")
    inputs = [dict(collectionId=DATA, versionId=DATA_SHA)]
    projections = []
    reference = None
    for name, entry, collection, target in models:
        check(entry["seed"] == 42 and 49000 <= entry["step"] <= 52000, "Wrong checkpoint")
        x, cohort = held_out(store, spec, units, name, entry, target)
        if reference is None:
            reference = cohort
        for actual, expected in zip(cohort, reference, strict=True):
            np.testing.assert_array_equal(actual, expected)
        check(x.shape == (7137, 256) and np.isfinite(x).all(), f"Invalid inputs for {name}")
        print(name, entry["step"], x.shape, flush=True)
        mapper = AnchorMap(device="cuda", random_state=42)
        xy = np.asarray(mapper.fit_transform(x), dtype=np.float32)
        check(xy.shape == (7137, 2) and np.isfinite(xy).all() and np.all(np.ptp(xy, axis=0) > 0),
              f"Invalid coordinates for {name}")
        print(name, mapper.device_, mapper.info_, flush=True)
        projections.append(xy)
        inputs.append(dict(collectionId=collection, versionId=target))
        del mapper

    path = output / "coordinates.npz"
    ids, _, labels = reference
    with path.open("xb") as stream:
        np.savez_compressed(stream, xy=np.stack(projections), labels=labels,
                            unit_ids=ids, encoders=np.asarray(ENCODERS))
    artifact = dict(kind="analysis", path=path.name, versionId=file_digest(path), seed=42)
    write_json(output / "eden-artifacts.json", dict(inputs=inputs, outputs=[artifact]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--processed", type=Path, required=True)
    parser.add_argument("--wheel-dir", type=Path, help="Use the two pinned wheels offline")
    args = parser.parse_args()
    output = Path(os.environ["EDEN_OUTPUT_DIR"]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        stage_dependencies(Path(tmp), args.wheel_dir)
        run(ArtifactStore(args.store), args.processed, output)


if __name__ == "__main__":
    main()
