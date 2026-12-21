"""Animal-balanced pairwise cosine distances for the joint E41 Allen stimulus means."""
import argparse
import csv
import json
from pathlib import Path
import shutil

import h5py
import numpy as np

PARENT = "8c8334ec1d7cb0c3cae283205f3720d79605228d92b7bac9cde01587165d3a0e"
SHARED = ["gabors", "matched_spontaneous", "flashes"]
ROWS = SHARED + ["passive", "active"]
COLS = SHARED + ["scenes", "movies"]


def load_means(root, sessions, protocol, keys, expected):
    selected = [s for s in sessions if s["protocol"] == protocol]
    n = sum(s["units"] for s in selected)
    if (len(selected), len({s["animal"] for s in selected}), n) != expected:
        raise ValueError(f"Unexpected cohort for {protocol}")
    x = np.empty((n, len(keys), 256), dtype=np.float64)
    uid, mouse, start = [], [], 0
    for s in selected:
        end = start + s["units"]
        path = root / s["file"]
        units = json.loads(path.with_suffix(".json").read_text())["units"]
        if len(units) != s["units"] or s["dataset"] != ("VB" if protocol == "VB" else "VC"):
            raise ValueError(f"Unit mismatch in {path}")
        uid.extend(u["unit_uid"] for u in units)
        mouse.extend([s["animal"]] * len(units))
        with h5py.File(path, "r") as f:
            for j, key in enumerate(keys):
                ds = f["joint10"][key]
                if (ds.shape != (len(units), 256) or ds.dtype != np.float16 or
                        ds.attrs["windows"] != s["counts"][key] or s["counts"][key] <= 0):
                    raise ValueError(f"Invalid block {path} {key}")
                x[start:end, j] = ds[:]
        start = end
    if len(set(uid)) != n or not np.isfinite(x).all():
        raise ValueError(f"Invalid units or means for {protocol}")
    return x, np.asarray(mouse), np.asarray(uid)


def mouse_weights(mouse):
    _, idx, n = np.unique(mouse, return_inverse=True, return_counts=True)
    return 1.0 / (len(n) * n[idx])


def distances(vb, vm, bo, bm):
    """Average over all cross-dataset pairs, preserving each VB anchor's matrix."""
    # Normalize each neuron and block before averaging. Do not normalize pooled means.
    for x in (vb, bo):
        lengths = np.einsum("ijk,ijk->ij", x, x) ** 0.5
        if not np.all(lengths > 0):
            raise ValueError("Undefined cosine distance")
        x /= lengths[:, :, None]
    vc_mean = np.einsum("i,ijk->jk", mouse_weights(bm), bo)
    anchors = 1.0 - vb @ vc_mean.T
    raw = np.einsum("i,ijk->jk", mouse_weights(vm), anchors)
    return anchors, raw, raw - raw.mean(axis=1, keepdims=True)


def check(vb, vm, bo, bm, anchors, raw, centered):
    # Compare all 25 cells for three anchors with explicit pairwise distances.
    from scipy.spatial.distance import cdist

    def pooled(x, ids):
        return np.mean([x[ids == m].mean(axis=0) for m in np.unique(ids)], axis=0)

    errors = []
    for i in (0, len(vm) // 2, len(vm) - 1):
        direct = cdist(vb[i], bo.reshape(-1, 256), metric="cosine")
        ref = pooled(direct.reshape(len(ROWS), len(bo), len(COLS)).transpose(1, 0, 2), bm)
        errors.append(float(np.max(np.abs(anchors[i] - ref))))
    errors.append(float(np.max(np.abs(raw - pooled(anchors, vm)))))
    if max(errors) > 1e-11 or not np.isfinite(raw).all() or not (0 <= raw.min() <= raw.max() <= 2):
        raise ValueError(f"Invalid pooling {errors}")
    np.testing.assert_allclose(centered.mean(axis=1), 0, atol=1e-14)
    return max(errors)


def analyze(root, stage):
    sessions = json.loads((root / "index.json").read_text())["sessions"]
    vb, vm, uid = load_means(root, sessions, "VB", ROWS, (103, 54, 72370))
    bo, bm, _ = load_means(root, sessions, "BO", COLS, (32, 32, 21842))
    anchors, raw, centered = distances(vb, vm, bo, bm)
    error = check(vb, vm, bo, bm, anchors, raw, centered)
    print("Verified maximum pooling error", error, flush=True)
    np.savez_compressed(stage / "vb_anchors.npz", distances=anchors, unit_uid=uid,
                        animal=vm, rows=ROWS, columns=COLS)
    with (stage / "cosine.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["vb", "vc_bo", "cosine_distance", "row_centered"])
        for i, row in enumerate(ROWS):
            for j, col in enumerate(COLS):
                writer.writerow([row, col, raw[i, j], centered[i, j]])
    print("Raw", raw, "Row centered", centered, sep="\n", flush=True)


def main():
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    store = ArtifactStore(args.store)
    source = store.read("analyses", PARENT, verify=True)["recipe"]
    joint = source["entries"]["joint10"]
    if (joint["epoch"], joint["steps"]) != (41, 149978):
        raise ValueError("Unexpected checkpoint")
    recipe = dict(operation="allen_stimulus_cosine", parent=PARENT, joint=joint,
                  rows=ROWS, columns=COLS, windows=source["windows"], splits="pretrain and eval",
                  cohort="VB and VC Brain Observatory only", distance="1 - cosine, float64",
                  pooling="neurons equally within mouse across sessions, mice equally per dataset",
                  centering="subtract arithmetic mean across five VC columns within each VB row",
                  script=file_digest(__file__), implementation=implementation_stamp())
    write_json(args.output / "resolved.json", recipe)
    with store.build("analyses", recipe, "VB vs VC-BO joint stimulus cosine distances",
                     [dict(kind="analyses", id=PARENT)]) as (stage, aid):
        if stage is not None:
            analyze(store.path("analyses", PARENT), stage)
    store.read("analyses", aid, verify=True)
    target = args.output / "matrices"
    target.mkdir(exist_ok=True)
    for name in ("cosine.csv", "vb_anchors.npz", "manifest.json"):
        shutil.copyfile(store.path("analyses", aid) / name, target / name)
    inputs = [dict(collectionId=PARENT, versionId=PARENT)]
    outputs = [dict(versionId=aid, path="matrices", kind="analysis")]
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
