"""Use the fixed, class-weighted NuCLR probe on all three inductive region tasks.

Use the same animal splits, unit indices, classes and 10M checkpoint selection
as the fixed-holdout study. Match the Allen probe for IBL as well.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import os
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.decode_allen_original_probe import evaluate
from scripts.decode_pretrain_eval_cosmos import CLASSES
from scripts.decode_scaling_logistic import REGIONS, table
from scripts.tune_inductive_joint import BASE, RUNS, matched_index, read_csv, read_means
from src.artifacts.store import ArtifactStore, digest, file_digest, implementation_stamp, write_json


AREAS = {"VB": REGIONS, "VC": REGIONS, "IBL": CLASSES}


def check_inventory(entries):
    if len({e["collection_id"] for e in entries}) != 117 or len(entries) != 117:
        raise ValueError("Expected 117 unique embedding collections")
    for model, (run_id, rate, epochs, _) in RUNS.items():
        actual = sorted((e["run_id"], e["epoch"], e["steps"]) for e in entries if e["model"] == model)
        if actual != [(run_id, epoch, epoch * rate) for epoch in epochs]:
            raise ValueError(f"Wrong schedule for {model}")


def read_plans(store, parent, entries):
    def verified(name):
        path = store.path("analyses", BASE) / name
        if file_digest(path) != parent["files"][name]:
            raise ValueError(f"Parent file changed: {name}")
        return path

    expected = {(r["dataset"], r["collection_id"]): r["cohort_id"]
                for r in read_csv(verified("metrics.csv")) if r["task"] == "region"}
    jobs = []
    for d, classes in AREAS.items():
        path = verified(d + "_region.npz")
        with np.load(path, allow_pickle=False) as data:
            cid = digest([data[k].tolist() for k in ("units", "labels", "animals", "test")])
            y, animals, test = data["labels"], data["animals"], data["test"]
            if set(animals[test]) & set(animals[~test]):
                raise ValueError("Animal leakage")
            if any(set(y[mask]) != set(classes) for mask in (test, ~test)):
                raise ValueError("Regional label mismatch")
        reference = None
        for e in entries:
            if e["model"] not in (d, "joint10"):
                continue
            if expected.pop((d, e["collection_id"])) != cid:
                raise ValueError("Parent cohort mismatch")
            source = ArtifactStore(store.root / e["source"])
            index = matched_index(source, e["collection_id"], d)
            if not index or (reference is not None and index != reference):
                raise ValueError("Units, windows or splits changed")
            reference = index
            jobs.append((d, e, cid, path))
    if expected or len(jobs) != 199:
        raise ValueError("Unexpected number of region tasks")
    # Start the largest jobs first.
    return sorted(jobs, key=lambda item: {"IBL": 0, "VB": 1, "VC": 2}[item[0]])


def fit_one(root, stage, d, entry, cohort_id, path):
    cid = entry["collection_id"]
    store = ArtifactStore(root / entry["source"])
    with np.load(path, allow_pickle=False) as data, threadpool_limits(limits=1):
        x = read_means(store, entry, d)[data["indices"]].astype(np.float64)
        labels = data["labels"]
        stats, matrix = evaluate(x, labels, data["animals"], data["test"], stage / f"{d}_{cid}.npz")
    key = dict(dataset=d, run_id=entry["run_id"], epoch=entry["epoch"], optimizer_steps=entry["steps"])
    result = dict(**key, **stats, cohort_id=cohort_id, collection_id=cid, checkpoint_id=entry["checkpoint_id"])
    counts = [dict(**key, label=label, actual=matrix[i].sum(), predicted=matrix[:, i].sum(),
                   correct=matrix[i, i]) for i, label in enumerate(np.unique(labels))]
    return result, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    if not 1 <= args.workers <= int(os.environ.get("OMP_NUM_THREADS", os.cpu_count() or 1)):
        raise ValueError("Invalid worker count")
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    args.output.mkdir(exist_ok=True, parents=True)
    store = ArtifactStore(args.store)
    parent = store.read("analyses", BASE, verify=False)
    entries = parent["recipe"]["entries"]
    check_inventory(entries)
    jobs = read_plans(store, parent, entries)
    scripts = (Path(__file__).stem, "decode_allen_original_probe", "decode_pretrain_eval_cosmos",
               "decode_scaling_logistic", "tune_inductive_joint", "decode_inductive_scaling")
    recipe = dict(operation="inductive_class_weighted_regions_v1", parent=BASE,
                  entries=entries, classes=AREAS, implementation=implementation_stamp(),
                  scripts={s: file_digest(Path(__file__).with_name(s+".py")) for s in scripts},
                  reference="NuCLR v0.1.0 Allen class-weighted recipe for VB, VC and IBL",
                  split="Fit on pretraining animals only. Score on fixed unseen animals at every checkpoint.",
                  input="256-D unit_mean", scaler="StandardScaler",
                  classifier=dict(C=1., penalty="l2", class_weight="balanced", solver="newton-cg",
                                  tol=1e-4, max_iter=1000, fit_intercept=True),
                  scoring="Pooled macro F1 and balanced accuracy, no tuning or oversampling")
    write_json(args.output / "resolved.json", recipe)
    parents = [dict(kind="analyses", id=BASE)]
    parents.extend(dict(kind="collections", id=e["collection_id"]) for e in entries)
    with store.build("analyses", recipe, "Class-weighted NuCLR region decoding", parents) as (stage, aid):
        if stage is not None:
            metrics, counts = [], []
            with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
                futures = [pool.submit(fit_one, store.root, stage, *job) for job in jobs]
                for i, f in enumerate(as_completed(futures), 1):
                    result, cells = f.result()
                    metrics.append(result)
                    counts.extend(cells)
                    print(f"{i}/{len(jobs)} {result['dataset']} {result['run_id']} E{result['epoch']}", flush=True)
                    table(args.output / "progress.csv", metrics)
            if len(metrics) != 199 or len(counts) != 1398:
                raise ValueError("Incomplete metrics")
            for name, records in (("metrics", metrics), ("counts", counts)):
                records.sort(key=lambda r: (r["dataset"], r["run_id"], r["epoch"]))
                table(stage / (name + ".csv"), records)
            write_json(stage / "index.json", dict(fits=len(metrics), checkpoints=len(entries),
                                                  max_iterations=max(r["iterations"] for r in metrics)))
    store.read("analyses", aid, verify=True)
    for name in ("metrics.csv", "counts.csv", "index.json"):
        (args.output / name).write_bytes((store.path("analyses", aid) / name).read_bytes())
    write_json(args.output / "eden-result.json", dict(artifactId=aid, resolvedConfig="output/resolved.json"))
    print("Verified", aid, flush=True)


if __name__ == "__main__":
    main()
