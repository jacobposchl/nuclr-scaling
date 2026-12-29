"""Score archived seven-mouse Steinmetz probes at matched ~50k checkpoints."""
import argparse
import csv
import gzip
import json
import os
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy.special import logsumexp
from sklearn.metrics import f1_score, roc_auc_score
from threadpoolctl import threadpool_limits

from scripts.evaluate_steinmetz_only import EMBEDDINGS as LOCAL
from scripts.evaluate_steinmetz_regions import FOUR, SPEC, target_data
from scripts.evaluate_steinmetz_single import DATA, EMBEDDINGS
from scripts.evaluate_steinmetz_source_transfer import JOINT_TARGETS
from scripts.transfer_steinmetz_vis import DATA_SHA, check, load_units


# Immutable original summaries in order: Steinmetz, singles, repeats, joint.
SUMMARIES = (
    "248d0ec2ca80e0da18225619aadf2414a0a3a2a361eec5d62fb4dfbd967e7270",
    "5de5d861bdaa81c37192654a90ea3492d0824ab7750427252e07ce709388f4e8",
    "9015ab265a2303b12e7a26aaf467c4a3a889374ce0c7a0652ec563fa2fef961b",
    "56ed4a575918dbb28bba8130db25c0e176e58e4ab1afb06aebc1d5d7d2987e68",
)
EPOCHS = {"Steinmetz": 424, "VB": 112, "VC": 214, "IBL": 45, "Joint": 14}


def plans(folders, digest):
    for folder, expected, group in zip(folders, SUMMARIES, ("local", "single", "repeat", "joint"), strict=True):
        path = folder / ("regions.json" if group == "repeat" else "summary.json")
        check(digest(path) == expected, f"Unexpected {group} reference")
        record = json.loads(path.read_text())
        for entry in ([record] if group == "local" else record["conditions"]):
            seed, epoch = entry["seed"], entry["epoch"]
            if group == "joint":
                if epoch != 14:
                    continue
                name, collection, suffix = "Joint", JOINT_TARGETS, f"-{seed}-{epoch}"
                root = folder
            elif group == "local":
                name, collection, suffix, root = "Steinmetz", LOCAL, "", folder
            else:
                family = entry["family"]
                name, collection, suffix = family.split("-")[0].upper(), EMBEDDINGS, ""
                root = folder / (family if group == "single" else f"{family}-s{seed}")
            check(epoch == EPOCHS[name] and 49000 < entry["step"] < 52000, "Unexpected checkpoint")
            yield (name, entry, collection, root / f"heads{suffix}.npz", root / f"predictions{suffix}.csv.gz")


def score_head(head, x, truth, reference):
    """Rank held-out units by each class's softmax log-odds."""
    prefix = "steinmetz_seven_"
    classes, mu, scale, coef, intercept = (head[prefix + k] for k in
        ("classes", "scaler_mean", "scaler_scale", "coef", "intercept"))
    check(tuple(classes) == FOUR and set(truth) == set(FOUR), "Unexpected regions")
    check(mu.shape == scale.shape == (256,) and np.all(scale > 0) and coef.shape == (4, 256)
          and intercept.shape == (4,), "Wrong head shape")
    z = ((x.astype(np.float64) - mu) / scale) @ coef.T + intercept
    check(np.all(np.isfinite(z)), "Invalid decision scores")
    calls = classes[z.argmax(1)]
    np.testing.assert_array_equal(calls, reference)
    by_region = {}
    for i, key in enumerate(FOUR):
        odds = z[:, i] - logsumexp(np.delete(z, i, axis=1), axis=1)
        by_region[key] = float(roc_auc_score(truth == key, odds))
    return dict(f1=float(f1_score(truth, calls, average="macro")), auroc=mean(by_region.values()),
                auroc_by_region=by_region, matched=len(calls))


def evaluate(data, path, predictions):
    x, ids, mice, areas, labels, split = data
    test = split == "test"
    check(len(ids) == 19872 and set(mice[test]) == {"cori", "forssmann", "hench"}
          and len(set(mice[~test])) == 7 and not set(mice[test]) & set(mice[~test])
          and [sum(labels[test] == c) for c in FOUR] == [2693, 193, 1819, 2432],
          "Incorrect seven-to-three split")
    with gzip.open(predictions, "rt", newline="") as stream:
        rows = list(csv.DictReader(stream))
    saved = {r["id"]: r for r in rows}
    check(len(saved) == len(rows) == len(ids), "Missing or duplicate predictions")
    refs = []
    for uid, mouse, area, label, part in zip(ids, mice, areas, labels, split, strict=True):
        row = saved.pop(uid)
        check((row["mouse"], row["area"], row["label"], row["split"]) == (mouse, area, label, part)
              and bool(row["stz"]) == (part == "test"), "Changed reference assignments")
        if part == "test":
            refs.append(row["stz"])
    with np.load(path, allow_pickle=False) as head:
        return score_head(head, x[test], labels[test], refs)


def aggregate(records):
    groups = {}
    for name in EPOCHS:
        rows = sorted((r for r in records if r["name"] == name), key=lambda r: r["seed"])
        seeds = [r["seed"] for r in rows]
        check(seeds == ([42] if name in ("Steinmetz", "VC") else [42, 43, 44]), "Wrong seed set")
        group = dict(seeds=seeds)
        for k in ("f1", "auroc"):
            values = [r[k] for r in rows]
            group[k] = mean(values)
            group["sd_" + k] = stdev(values) if len(rows) > 1 else None
        groups[name] = group
    return groups


def main():
    from src.artifacts.store import ArtifactStore, file_digest, write_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--processed", type=Path, required=True)
    parser.add_argument("--references", type=Path, nargs=4, required=True,
                        metavar=("STEINMETZ", "SINGLE", "REPEATS", "JOINT"))
    args = parser.parse_args()
    store = ArtifactStore(args.store)
    spec = json.loads(SPEC.read_text())
    units = load_units(args.processed, file_digest)
    inputs = [dict(collectionId=DATA, versionId=DATA_SHA)]
    records = []
    for name, entry, collection, head, calls in plans(args.references, file_digest):
        aid = entry["target_id"]
        data = target_data(store, entry, dict(spec, steinmetz={name: aid}), units, name)
        result = evaluate(data, head, calls)
        np.testing.assert_allclose(result["f1"], entry["scores"]["steinmetz_three"]["macro_f1"], atol=1e-12, rtol=0)
        records.append(dict(name=name, seed=entry["seed"], epoch=entry["epoch"], step=entry["step"],
                            target_id=aid, head_sha256=file_digest(head), predictions_sha256=file_digest(calls),
                            **result))
        inputs.append(dict(collectionId=collection, versionId=aid))
        print(name, entry["seed"], result["f1"], result["auroc"], flush=True)
    output = Path(os.environ["EDEN_OUTPUT_DIR"])
    metrics = output / "summary.json"
    write_json(metrics, dict(records=records, groups=aggregate(records), regions=list(FOUR),
                             protocol="Pooled macro F1 and macro one-vs-rest AUROC on three held-out mice"))
    artifact = dict(kind="metrics", path=metrics.name, versionId=file_digest(metrics))
    write_json(output / "eden-artifacts.json", dict(inputs=inputs, outputs=[artifact]))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
