"""Fixed NuCLR v0.1.0 Allen probe on every matched six-area 10M checkpoint.

Use the original probe with our inductive animal split. No validation-based
checkpoint selection, regularization search, class offsets or encoder training.
"""
import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from threadpoolctl import threadpool_limits

from scripts.decode_pretrain_eval_cosmos import fit_logreg
from scripts.decode_scaling_logistic import CELL, REGIONS, table
from scripts.tune_inductive_joint import BASE, RUNS, matched_index, read_csv, read_means
from src.artifacts.store import ArtifactStore, digest, file_digest, implementation_stamp, write_json


def evaluate(x, labels, animals, test, dest):
    if set(animals[test]) & set(animals[~test]):
        raise ValueError("Animal overlap")
    classes = np.unique(labels[~test])
    if set(classes) != set(labels[test]) or not np.isfinite(x).all():
        raise ValueError("Invalid class coverage or features")
    probe = fit_logreg(x[~test], labels[~test], classes)
    scaler, head = probe.named_steps["scaler"], probe.named_steps["classifier"]
    if (head.C, head.class_weight, head.solver, head.tol, head.max_iter) != (
            1.0, "balanced", "newton-cg", 1e-4, 1000):
        raise ValueError("Unexpected NuCLR probe settings")
    truth, pred = labels[test], probe.predict(x[test])
    # Independently reconstruct predictions from raw coordinates.
    coef = head.coef_ / scaler.scale_
    logits = x[test] @ coef.T + (head.intercept_ - coef @ scaler.mean_)
    idx = (logits[:, 0] > 0).astype(int) if len(classes) == 2 else logits.argmax(axis=1)
    np.testing.assert_array_equal(pred, classes[idx])
    matrix = confusion_matrix(truth, pred, labels=classes)
    ba = balanced_accuracy_score(truth, pred)
    f1 = f1_score(truth, pred, labels=classes, average="macro", zero_division=0)
    hit, actual, called = matrix.diagonal(), matrix.sum(1), matrix.sum(0)
    np.testing.assert_allclose([ba, f1], [(hit/actual).mean(), (2*hit/(actual+called)).mean()],
                               rtol=0, atol=1e-12)
    np.savez_compressed(dest, predictions=pred, truth=truth, classes=classes, confusion=matrix,
                        mean=scaler.mean_, scale=scaler.scale_, coef=head.coef_, intercept=head.intercept_)
    return dict(macro_f1=float(f1), balanced_accuracy=float(ba), iterations=int(head.n_iter_.max())), matrix


def plan(store, parent, dataset):
    name = dataset + "_cell_type.npz"
    path = store.path("analyses", BASE) / name
    if file_digest(path) != parent["files"][name]:
        raise ValueError("Parent cohort checksum mismatch")
    with np.load(path, allow_pickle=False) as f:
        data = dict(f)
    identity = digest([data[k].tolist() for k in ("units", "labels", "animals", "test")])
    if set(data["labels"]) != set(CELL[dataset]):
        raise ValueError("Unexpected optotagged classes")
    return identity, data


def run(store, parent, entries, stage):
    path = store.path("analyses", BASE) / "metrics.csv"
    if file_digest(path) != parent["files"]["metrics.csv"]:
        raise ValueError("Parent inventory changed")
    expected = {(r["dataset"], r["collection_id"]): r["cohort_id"] for r in read_csv(path)
                if r["task"] == "cell_type"}
    metrics, counts = [], []
    for d in CELL:
        cohort, data = plan(store, parent, d)
        reference = None
        for e in entries:
            if e["model"] not in (d, "joint10"):
                continue
            cid = e["collection_id"]
            if expected.pop((d, cid)) != cohort:
                raise ValueError("Cohort changed")
            source = ArtifactStore(store.root / e["source"])
            index = matched_index(source, cid, d)
            if not index or (reference is not None and index != reference):
                raise ValueError("Units, windows or splits differ")
            reference = index
            x = read_means(source, e, d)[data["indices"]].astype(np.float64)
            stats, matrix = evaluate(x, data["labels"], data["animals"], data["test"],
                                     stage / f"{d}_{cid}.npz")
            key = dict(dataset=d, run_id=e["run_id"], epoch=e["epoch"], optimizer_steps=e["steps"])
            metrics.append(dict(**key, **stats, cohort_id=cohort, collection_id=cid,
                                checkpoint_id=e["checkpoint_id"]))
            for i, label in enumerate(np.unique(data["labels"])):
                counts.append(dict(**key, label=label, actual=matrix[i].sum(),
                                   predicted=matrix[:, i].sum(), correct=matrix[i, i]))
            if len(metrics) % 10 == 0:
                print(f"Verified {len(metrics)}/148", flush=True)
    if expected or len(metrics) != 148 or len(counts) != 380:
        raise ValueError("Incomplete trajectory")
    table(stage / "metrics.csv", metrics)
    table(stage / "counts.csv", counts)
    write_json(stage / "index.json", dict(fits=len(metrics), checkpoints=len(entries),
                                          max_iterations=max(r["iterations"] for r in metrics)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    store = ArtifactStore(args.store)
    parent = store.read("analyses", BASE, verify=False)
    models = ("VB", "VC", "joint10")
    entries = [e for e in parent["recipe"]["entries"] if e["model"] in models]
    if set(parent["recipe"]["allen_areas"]) != set(REGIONS):
        raise ValueError("Visual areas changed")
    for model in models:
        run_id, steps, epochs, _ = RUNS[model]
        actual = sorted((e["run_id"], e["epoch"], e["steps"]) for e in entries if e["model"] == model)
        if actual != [(run_id, epoch, epoch * steps) for epoch in epochs]:
            raise ValueError(f"Wrong schedule for {model}")
    scripts = (Path(__file__).stem, "decode_pretrain_eval_cosmos", "decode_scaling_logistic",
               "tune_inductive_joint", "decode_inductive_scaling")
    recipe = dict(operation="inductive_allen_nuclr_v010_probe_v1", parent=BASE,
                  entries=entries, regions=REGIONS, classes=CELL, implementation=implementation_stamp(),
                  scripts={s: file_digest(Path(__file__).with_name(s+".py")) for s in scripts},
                  reference="nerdslab/nuclr v0.1.0 eval_scripts/multi_split_eval.py (weight)",
                  split="Parent pretrain animals for scaler and fit. Fixed eval animals. All steps.",
                  input="256-D unit_mean", scaler="StandardScaler",
                  classifier=dict(C=1., penalty="l2", class_weight="balanced", solver="newton-cg",
                                  tol=1e-4, max_iter=1000, fit_intercept=True),
                  scoring="Held-out pooled macro F1 and balanced accuracy, no tuning")
    write_json(args.output / "resolved.json", recipe)
    parents = [dict(kind="analyses", id=BASE)]
    parents.extend(dict(kind="collections", id=e["collection_id"]) for e in entries)
    with store.build("analyses", recipe, "Original NuCLR probe on held-out Allen cells", parents) as (stage, aid):
        if stage is not None:
            with threadpool_limits(limits=1):
                run(store, parent, entries, stage)
    store.read("analyses", aid, verify=True)
    for name in ("metrics.csv", "counts.csv", "index.json"):
        (args.output / name).write_bytes((store.path("analyses", aid) / name).read_bytes())
    write_json(args.output / "eden-result.json", dict(artifactId=aid, resolvedConfig="output/resolved.json"))
    print("Verified", aid, flush=True)


if __name__ == "__main__":
    main()
