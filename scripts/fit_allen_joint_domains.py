"""Joint Allen encoder, full session and matched domains, all units and both splits.

Fit one UMAP per distinct matrix. Save coordinates separately for figure rendering.
Measure mixing in the original 256 dimensions with other-animal neighbors.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import time
import zipfile

import h5py
import numpy as np

PARENT = "8c8334ec1d7cb0c3cae283205f3720d79605228d92b7bac9cde01587165d3a0e"
EUCLIDEAN = "fa159981dfe47250cdbb53c558267116f7c65d78e0ab1299b8c21626674e4083"
OPTIONS = dict(n_neighbors=15, min_dist=0.1, metric="euclidean", random_state=42, n_jobs=1)
DOMAINS = {
    "full": ("full_session", "full"),
    "gabors": ("broad", "gabors"),
    "spontaneous": ("broad", "matched_spontaneous"),
    "flashes": ("broad", "flashes"),
    "broad": ("broad", "naturalistic"),
    "conservative": ("conservative", "naturalistic"),
}
K = 10


def cohort(rows, group, domain):
    if group == "all" and domain == "conservative":
        raise ValueError("No natural scenes in FC")
    scheme, label = DOMAINS[domain]
    return [(s, s["schemes"][scheme][label]) for s in rows
            if group == "all" or s["protocol"] != "FC"]


def other_animal(x, vc, animals, metric="euclidean"):
    """Exhaustive, blocked search in the original 256-dimensional space."""
    y = x.astype(np.float64)
    if metric == "cosine":
        lengths = np.linalg.norm(y, axis=1)
        if not np.all(lengths > 0):
            raise ValueError("Cosine distance requires nonzero vectors")
        y /= lengths[:, None]
    elif metric == "euclidean":
        y -= y.mean(axis=0)
        norms = np.einsum("ij,ij->i", y, y)
    else:
        raise ValueError(metric)
    neighbors = np.empty((len(y), K), dtype=np.int32)
    for a in range(0, len(y), 128):
        b = min(a + 128, len(y))
        d = y[a:b] @ y.T
        if metric == "cosine":
            np.subtract(1., d, out=d)
        else:
            d *= -2
            d += norms
        d[animals[a:b, None] == animals[None, :]] = np.inf
        neighbors[a:b] = np.argpartition(d, K-1, axis=1)[:, :K]
    if np.any(animals[neighbors] == animals[:, None]):
        raise ValueError("Same animal in neighbors")
    counts = (vc[neighbors] == vc[:, None]).sum(1)
    return counts, neighbors


def fit(folder, stage, rows, group, domain, options, baseline):
    from umap import UMAP

    start = time.monotonic()
    chosen = cohort(rows, group, domain)
    tag = group + "_" + domain
    blocks, animal, dataset = [], [], []
    for s, key in chosen:
        with h5py.File(folder/s["file"], "r") as f:
            ds = f["joint10"][key]
            if ds.dtype != np.float16 or ds.shape != (s["units"], 256) or ds.attrs["windows"] != s["counts"][key]:
                raise ValueError(f"Invalid source {s['file']} {key}")
            blocks.append(ds[:].astype(np.float32))
        animal.extend([(s["dataset"], str(s["animal"]))] * s["units"])
        dataset.extend([s["dataset"]] * s["units"])
    x = np.concatenate(blocks)
    del blocks
    vc = np.array(dataset) == "VC"
    expected = 40010 if group == "all" else 21842
    if (len(vc) != expected + 72370 or vc.sum() != expected or vc[:72370].any()
            or not np.isfinite(x).all()):
        raise ValueError("Cohort mismatch")
    ids = {key: i for i, key in enumerate(sorted(set(animal)))}
    animals = np.array([ids[key] for key in animal])
    metric = options["metric"]
    min_norm = float(np.linalg.norm(x.astype(np.float64), axis=1).min())
    if metric == "cosine" and not min_norm > 0:
        raise ValueError(f"Undefined cosine distance in {tag}")
    print(tag, x.shape, metric, "minimum norm", min_norm, "fitting", flush=True)
    xy = UMAP(**options).fit_transform(x)
    if xy.shape != (len(vc), 2) or not np.isfinite(xy).all():
        raise ValueError("Invalid coordinates")
    print(tag, "UMAP done", round(time.monotonic()-start), flush=True)
    np.save(stage/f"{tag}.npy", xy)
    counts, neighbors = other_animal(x, vc, animals, metric)
    np.save(stage/f"{tag}_neighbors.npy", neighbors)
    vb_pct = float(100 * counts[~vc].mean()/K)
    vc_pct = float(100 * counts[vc].mean()/K)
    means = x[~vc].mean(0, dtype=np.float64), x[vc].mean(0, dtype=np.float64)
    centroid = (1 - np.dot(*means) / (np.linalg.norm(means[0])*np.linalg.norm(means[1]))
                if metric == "cosine" else np.linalg.norm(means[0]-means[1]))
    result = dict(cohort=group, domain=domain, vb=int((~vc).sum()), vc=int(vc.sum()),
                  vb_same_pct=vb_pct, vc_same_pct=vc_pct, balanced_same_pct=(vb_pct+vc_pct)/2,
                  centroid_distance=float(centroid), min_norm=min_norm)
    if baseline is not None:
        old = np.load(baseline/f"{tag}_neighbors.npy")
        if old.shape != neighbors.shape or np.any(animals[old] == animals[:, None]):
            raise ValueError("Invalid reference neighbors")
        ref_counts = (vc[old] == vc[:, None]).sum(1)
        overlap = (old[:, :, None] == neighbors[:, None, :]).any(axis=2).sum(1)
        for key, mask in (("vb", ~vc), ("vc", vc)):
            result[key+"_euclidean_pct"] = float(100 * ref_counts[mask].mean()/K)
            result[key+"_retained_pct"] = float(100 * overlap[mask].mean()/K)
    print(tag, result, "seconds", round(time.monotonic()-start), flush=True)
    return result


def main():
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--metric", choices=("euclidean", "cosine"), default="euclidean")
    args = p.parse_args()
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMBA_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = "1"
    args.output.mkdir(exist_ok=True, parents=True)
    store = ArtifactStore(args.store)
    folder = store.path("analyses", PARENT)
    source = store.read("analyses", PARENT, verify=True)["recipe"]
    if source["entries"]["joint10"]["steps"] != 149978:
        raise ValueError("Unexpected checkpoint")
    rows = json.loads((folder/"index.json").read_text())["sessions"]
    if len(rows) != 161 or len({s["session"] for s in rows}) != 161:
        raise ValueError("Session mismatch")
    tasks = [(g, d) for g in ("all", "bo") for d in DOMAINS if (g, d) != ("all", "conservative")]
    options = dict(OPTIONS, metric=args.metric)
    parents = [dict(kind="analyses", id=PARENT)]
    baseline = None
    if args.metric == "cosine":
        baseline = store.path("analyses", EUCLIDEAN)
        ref = store.read("analyses", EUCLIDEAN, verify=True)["recipe"]
        if (ref["parent"] != PARENT or ref["options"] != OPTIONS or ref["mixing"]["k"] != K
                or ref["domains"] != {k: list(v) for k, v in DOMAINS.items()}):
            raise ValueError("Euclidean reference differs")
        parents.append(dict(kind="analyses", id=EUCLIDEAN))
    recipe = dict(operation="allen_joint_domains", parent=PARENT, joint=source["entries"]["joint10"],
                  domains=DOMAINS, tasks=tasks, options=options, normalization="none",
                  euclidean_reference=EUCLIDEAN if baseline is not None else None,
                  cohort="all pretrain and eval, bo drops FC, conservative only in bo",
                  mixing=dict(k=K, metric=args.metric, exclude="same animal", space="raw 256D"),
                  script=file_digest(__file__), implementation=implementation_stamp())
    write_json(args.output/"resolved.json", recipe)
    with store.build("analyses", recipe, f"Joint Allen matched domain UMAPs ({args.metric})",
                     parents) as (stage, aid):
        if stage is not None:
            for g in ("all", "bo"):
                ordered = [r["unit_uid"] for s, _ in cohort(rows, g, "full")
                           for r in json.loads((folder/s["file"]).with_suffix(".json").read_text())["units"]]
                if len(ordered) != len(set(ordered)) or len(ordered) != (112380 if g == "all" else 94212):
                    raise ValueError("Unexpected unit IDs")
                if baseline is not None:
                    with np.load(baseline/f"{g}_identities.npz") as old:
                        np.testing.assert_array_equal(ordered, old["unit_uid"])
                np.savez_compressed(stage/f"{g}_identities.npz", unit_uid=ordered)
            stats = {}
            with ProcessPoolExecutor(len(tasks), mp_context=mp.get_context("spawn")) as pool:
                pending = {pool.submit(fit, folder, stage, rows, g, d, options, baseline): (g, d)
                           for g, d in tasks}
                for future in as_completed(pending):
                    stats[pending[future]] = future.result()
            with (stage/"separation.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(stats[tasks[0]]))
                w.writeheader()
                w.writerows(stats[t] for t in tasks)
    store.read("analyses", aid, verify=True)
    root = store.path("analyses", aid)
    with zipfile.ZipFile(args.output/"plot-data.zip", "w", compression=zipfile.ZIP_DEFLATED) as z:
        for g, d in tasks:
            name = f"{g}_{d}.npy"
            z.write(root/name, name)
        z.write(root/"separation.csv", "separation.csv")
        z.write(args.output/"resolved.json", "resolved.json")
    shutil.copyfile(root/"separation.csv", args.output/"separation.csv")
    write_json(args.output/"eden-result.json", dict(artifactId=aid, resolvedConfig="output/resolved.json"))
    print("Verified", aid, flush=True)


if __name__ == "__main__":
    main()
