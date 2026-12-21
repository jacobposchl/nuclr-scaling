"""Shared partial ZCA whitening of joint E41 stimulus means before cosine pooling."""
import argparse
import csv
import json
from pathlib import Path
import shutil

import numpy as np
from scripts import allen_stimulus_cosine as base

STRENGTHS = (0., .25, .50, .75, 1.)
RIDGE = 1e-4  # fraction of the mean variance


def shared_fit(groups, ridge=RIDGE):
    """Weight datasets and blocks equally, using neuron weights within each block."""
    dim = groups[0][0].shape[-1]
    mean = np.zeros(dim)
    for x, w in groups:
        np.testing.assert_allclose(w.sum(), 1., rtol=0, atol=1e-12)
        mean += np.einsum("i,ijk->k", w, x) / (len(groups) * x.shape[1])
    cov = np.zeros((dim, dim))
    for x, w in groups:
        for start in range(0, len(x), 2048):
            s = slice(start, start + 2048)
            z = x[s] - mean
            z *= np.sqrt(w[s] / (len(groups) * x.shape[1]))[:, None, None]
            z = z.reshape(-1, dim)
            cov += z.T @ z
    scale = np.trace(cov) / dim
    if not (np.isfinite(scale) and scale > 0):
        raise ValueError("Invalid global variance")
    # Make the interpolation independent of the measurement units of the embeddings.
    eig, vectors = np.linalg.eigh(cov / scale)
    if eig.min() < -1e-10:
        raise ValueError("Invalid covariance")
    inv_sd = 1. / np.sqrt(np.maximum(eig, 0) + ridge)
    zca = (vectors * inv_sd) @ vectors.T
    eye = np.eye(dim)
    np.testing.assert_allclose(zca @ (cov / scale + ridge * eye) @ zca, eye, atol=1e-9)
    return mean, cov, zca, eig


def transform(x, mean, matrix):
    if matrix is None:
        return x.copy()
    out = np.empty_like(x)
    for start in range(0, len(x), 2048):
        s = slice(start, start + 2048)
        out[s] = ((x[s] - mean).reshape(-1, x.shape[-1]) @ matrix).reshape(x[s].shape)
    return out


def analyze(root, stage):
    sessions = json.loads((root / "index.json").read_text())["sessions"]
    vb, vm, uid = base.load_means(root, sessions, "VB", base.ROWS, (103, 54, 72370))
    bo, bm, _ = base.load_means(root, sessions, "BO", base.COLS, (32, 32, 21842))
    mean, cov, zca, eig = shared_fit([(vb, base.mouse_weights(vm)), (bo, base.mouse_weights(bm))])
    np.savez(stage / "fit.npz", mean=mean, covariance=cov, regularized_zca=zca,
             scaled_eigenvalues=eig, ridge=RIDGE, strengths=STRENGTHS)
    print("Scaled covariance eigenvalue range", eig.min(), eig.max(), flush=True)
    np.savez_compressed(stage / "anchors.npz", unit_uid=uid, animal=vm, rows=base.ROWS, columns=base.COLS)
    with (stage / "whitening.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["condition", "strength", "vb", "vc_bo", "cosine_distance", "row_centered"])
        for t in (None, *STRENGTHS):
            tag = "original" if t is None else f"centered_{round(100*t):03d}"
            matrix = None if t is None else (1 - t) * np.eye(len(mean)) + t * zca
            x = transform(vb, mean, matrix)
            y = transform(bo, mean, matrix)
            anchors, raw, centered = base.distances(x, vm, y, bm)
            err = base.check(x, vm, y, bm, anchors, raw, centered)
            print(tag, "max pooling error", err, "row minima", raw.argmin(1), flush=True)
            np.save(stage / f"{tag}.npy", anchors)
            for i, row in enumerate(base.ROWS):
                for j, col in enumerate(base.COLS):
                    writer.writerow([tag, t, row, col, raw[i, j], centered[i, j]])
            del x, y, anchors


def main():
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    store = ArtifactStore(args.store)
    source = store.read("analyses", base.PARENT, verify=True)["recipe"]
    joint = source["entries"]["joint10"]
    if (joint["epoch"], joint["steps"]) != (41, 149978):
        raise ValueError("Unexpected checkpoint")
    recipe = dict(operation="allen_stimulus_whitening", parent=base.PARENT, joint=joint,
                  rows=base.ROWS, columns=base.COLS, windows=source["windows"],
                  cohort="Fit and evaluate on all VB and VC Brain Observatory, pretrain and eval",
                  fit="Raw 256D means. One global mean and population covariance C. Equal datasets, "
                      "equal blocks per dataset, equal mice, equal neurons per mouse across sessions",
                  transform="Unchanged baseline, then (x-mean) @ ((1-t)I + t (C / mean(diag(C)) "
                            "+ ridge I)^(-1/2)), shared across all blocks and datasets",
                  strengths=STRENGTHS, ridge=RIDGE, distance="1 - cosine, float64 after transform",
                  pooling="Equal neurons per mouse across sessions and equal mice per dataset",
                  centering="Subtract average over the five VC columns from each VB row",
                  script=file_digest(__file__), cosine_script=file_digest(base.__file__),
                  implementation=implementation_stamp())
    write_json(args.output / "resolved.json", recipe)
    with store.build("analyses", recipe, "Shared whitening of VB and VC-BO stimulus means",
                     [dict(kind="analyses", id=base.PARENT)]) as (stage, aid):
        if stage is not None:
            analyze(store.path("analyses", base.PARENT), stage)
    manifest = store.read("analyses", aid, verify=True)
    target = args.output / "matrices"
    target.mkdir(exist_ok=True)
    for name in [*manifest["files"], "manifest.json"]:
        shutil.copyfile(store.path("analyses", aid) / name, target / name)
    inputs = [dict(collectionId=base.PARENT, versionId=base.PARENT)]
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
