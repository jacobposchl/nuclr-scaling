"""Apply frozen seed-42 visual-area probes to matched Steinmetz unit means.

Keep the source decision rule intact. VISal has no true target cases, but a
prediction of VISal is still an error on the five supported target areas.
"""

import argparse
import csv
import gzip
import json
import os
from pathlib import Path

import h5py
import numpy as np


REGIONS = ("VISal", "VISam", "VISl", "VISp", "VISpm", "VISrl")
SOURCES = ("VB", "VC", "IBL")
SEED = 20261227
DRAWS = 10_000
HEADS = "c54d30e3f3d4363aca207a892bcbbeb6cafa017fbce42b1ebe8eb3ca527a24ea"
MANIFEST_SHA = "b94a5be36821e5a82a95bc19db6288bf4f879f977e33382050001090802b338e"
DATA_SHA = "c079f801eb5105f626b7d8a287e8d7ad8857aff178d0c1364681dd2a8226e297"
TARGETS = {
    14: "a248587545e534a703fc049580a3cc3457f6cdc7e5c5a1648872d80e8cad38f6",
    41: "28cca76f3ac61a5a0954d51926b38645397b0d61f1f45d3bedd3fe48ace70270",
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def predict(heads, epoch, source, features):
    prefix = f"E{epoch}_{source}_"
    labels = heads[prefix + "classes"]
    check(tuple(labels) == REGIONS, "Unexpected source class order")
    mean, scale, coef, intercept = (heads[prefix + key] for key in
                                    ("scaler_mean", "scaler_scale", "coef", "intercept"))
    check(mean.shape == scale.shape == (256,) and coef.shape == (6, 256)
          and intercept.shape == (6,) and np.all(scale > 0), "Bad source head")
    x = (np.asarray(features, dtype=np.float64) - mean) / scale
    logits = x @ coef.T + intercept
    check(np.isfinite(logits).all(), "Nonfinite logits")
    return np.asarray(labels)[logits.argmax(axis=1)]


def stats(matrices):
    m = np.asarray(matrices, dtype=np.float64)
    check(m.shape[-2:] == (6, 6) and not np.any(m[..., 0, :]), "Unexpected target labels")
    # Drop the empty ground-truth row only after counting every predicted class.
    tp = np.diagonal(m, axis1=-2, axis2=-1)[..., 1:]
    n = m.sum(-1)[..., 1:]
    predicted = m.sum(-2)[..., 1:]
    complete = (n > 0).all(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"balanced_accuracy": np.where(complete, (tp / n).mean(-1), np.nan),
                "macro_f1": np.where(complete, (2 * tp / (n + predicted)).mean(-1), np.nan)}


def interval(values):
    valid = values[np.isfinite(values)]
    check(len(valid), "No bootstrap replicate covers all five areas")
    return [float(x) for x in np.percentile(valid, [2.5, 97.5])]


def summarize(y, prediction, mice, order, weights):
    from sklearn.metrics import f1_score, recall_score

    counts = np.zeros((len(order), 6, 6), dtype=np.int64)
    np.add.at(counts, (np.searchsorted(order, mice), np.searchsorted(REGIONS, y),
                       np.searchsorted(REGIONS, prediction)), 1)
    matrix = counts.sum(axis=0)
    point = stats(matrix)
    reference = {"balanced_accuracy": recall_score(y, prediction, labels=REGIONS[1:],
                                                   average="macro", zero_division=0),
                 "macro_f1": f1_score(y, prediction, labels=REGIONS[1:],
                                      average="macro", zero_division=0)}
    for metric in point:
        np.testing.assert_allclose(point[metric], reference[metric], atol=1e-12, rtol=0)
    samples = stats((weights @ counts.reshape(len(order), -1)).reshape(-1, 6, 6))
    result = {"n": len(y), "mice": len(order), "confusion": matrix.tolist(),
              "visal_predictions": int(matrix[:, 0].sum()),
              "valid_draws": int(np.isfinite(samples["balanced_accuracy"]).sum())}
    for metric in point:
        result[metric] = float(point[metric])
        result[metric + "_ci"] = interval(samples[metric])
    return result, samples


def load_units(root, file_digest):
    metadata = root / "manifest.json"
    check(file_digest(metadata) == DATA_SHA, "Unexpected preprocessing manifest")
    table = root / "units.csv"
    check(file_digest(table) == json.loads(metadata.read_text())["sha256"]["units.csv"],
          "Unexpected unit table")
    with table.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    units = {row["unit_id"]: row for row in rows}
    check(len(units) == len(rows) == 48661, "Unexpected unit IDs")
    return units


def target(store, aid, entry, units):
    recipe = store.read("collections", aid, verify=True)["recipe"]
    check(recipe["checkpoint_id"] == entry["checkpoint_id"] and entry["run_id"] == "gy8rikh7",
          "Source and target encoders differ")
    check(recipe["normalization"] == "none" and recipe["output"] == "unit_mean"
          and recipe["window"]["duration_seconds"] == 20, "Unexpected target extraction")
    root = store.path("collections", aid)
    index = json.loads((root / "index.json").read_text())
    check(len(index["sessions"]) == 92 and index["dimension"] == 256, "Unexpected target shape")
    seen, cohort, features = set(), [], []
    for shard in index["sessions"]:
        folder = root / shard["shard"]
        rows = json.loads((folder / "units.json").read_text())
        keep = []
        for i, row in enumerate(rows):
            uid = row["unit_id"]
            src = units[uid]
            check(uid not in seen and src["probe"] == row["session_id"] == shard["session_id"]
                  and row["brain_region"] == src["brain_area"] and i == int(src["local_unit"])
                  and row["subject_id"] == src["session"].split("_")[0], "Invalid target join")
            seen.add(uid)
            if row["brain_region"] not in REGIONS:
                continue
            check(row["brain_region"] != "VISal", "VISal has target support, revisit estimand")
            check(np.isfinite(row["firing_rate_hz"]) and row["firing_rate_hz"] >= 0, "Bad rate")
            if row["firing_rate_hz"] > 0:
                keep.append(i)
                cohort.append(dict(unit_id=uid, session=src["session"], mouse=row["subject_id"],
                                   probe=src["probe"], area=src["brain_area"],
                                   phy=int(float(src["phy_annotation"])), rate=row["firing_rate_hz"]))
        if keep:
            with h5py.File(folder / "embeddings.h5", "r") as f:
                check(f["unit_mean"].shape == (len(rows), 256), "Unexpected feature shape")
                features.append(f["unit_mean"][:][keep])
    check(seen == set(units), "Missing target units")
    return cohort, np.concatenate(features)


def main():
    from src.artifacts.store import ArtifactStore, file_digest, write_json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heads", required=True, type=Path)
    parser.add_argument("--store", required=True, type=Path)
    parser.add_argument("--processed", required=True, type=Path)
    args = parser.parse_args()
    output = Path(os.environ["EDEN_OUTPUT_DIR"])
    store = ArtifactStore(args.store)
    manifest = args.heads / "manifest.json"
    check(file_digest(manifest) == MANIFEST_SHA, "Unexpected source manifest")
    provenance = json.loads(manifest.read_text())
    archive = args.heads / "heads.npz"
    check(provenance["id"] == HEADS and file_digest(archive) == provenance["files"]["heads.npz"],
          "Source probe archive changed")
    recipe = provenance["recipe"]
    check(tuple(recipe["regions"]) == REGIONS and recipe["probe"]["scaler"] == "StandardScaler"
          and recipe["probe"]["class_weight"] == "balanced" and recipe["probe"]["C"] == 1,
          "Unexpected source probe settings")
    units = load_units(args.processed, file_digest)
    rows, calls = None, {}
    with np.load(archive, allow_pickle=False) as heads:
        for entry in recipe["entries"]:
            epoch = entry["epoch"]
            cohort, features = target(store, TARGETS[epoch], entry, units)
            if rows is None:
                rows = cohort
            check(rows == cohort, "Target cohort or order differs across epochs")
            for source in SOURCES:
                calls[f"E{epoch}_{source}"] = predict(heads, epoch, source, features)
    check(len(calls) == 6, "Incomplete probe set")
    truth = np.array([row["area"] for row in rows])
    mice = np.array([row["mouse"] for row in rows])
    phy = np.array([row["phy"] for row in rows])
    check(set(truth) == set(REGIONS[1:]) and set(phy) <= {1, 2, 3}, "Unexpected cohort")
    check(sum(row["brain_area"] in REGIONS for row in units.values()) == 4746,
          "Unexpected visual area coverage")
    summary = dict(classes=REGIONS, averaged_over=REGIONS[1:], source=HEADS, targets=TARGETS,
                   draws=DRAWS, bootstrap_seed=SEED, cohorts={})
    for name, keep in (("active", phy > 0), ("good", phy == 2)):
        y = truth[keep]
        animals = mice[keep]
        order = np.unique(animals)
        # Use identical target-mouse draws for all checkpoints and sources.
        picks = np.random.default_rng(SEED).integers(len(order), size=(DRAWS, len(order)))
        weights = np.stack([(picks == i).sum(1) for i in range(len(order))], axis=1)
        support = {r: [int(sum(y == r)), len(np.unique(animals[y == r]))] for r in REGIONS[1:]}
        result = dict(support=support, n=len(y), mice=order.tolist(),
                      sessions=len({row["session"] for row, use in zip(rows, keep) if use}),
                      conditions={}, changes={})
        samples = {}
        for label, predictions in calls.items():
            point, samples[label] = summarize(y, predictions[keep], animals, order, weights)
            result["conditions"][label] = point
            print(name, label, "n", len(y), "BA", point["balanced_accuracy"],
                  "F1", point["macro_f1"], flush=True)
        for source in SOURCES:
            early, late = f"E14_{source}", f"E41_{source}"
            change = {}
            for metric in ("balanced_accuracy", "macro_f1"):
                change[metric] = result["conditions"][late][metric] - result["conditions"][early][metric]
                change[metric + "_ci"] = interval(samples[late][metric] - samples[early][metric])
            result["changes"][source] = change
        summary["cohorts"][name] = result
    with gzip.open(output / "predictions.csv.gz", "wt", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*rows[0], *calls])
        writer.writeheader()
        for i, row in enumerate(rows):
            writer.writerow({**row, **{key: pred[i] for key, pred in calls.items()}})
    write_json(output / "summary.json", summary)
    write_json(output / "source_manifest.json", provenance)
    inputs = [{"collectionId": "nuclr-steinmetz-source-vis-heads", "versionId": HEADS},
              {"collectionId": "nuclr-artifact-steinmetz-2019-sorted-v2", "versionId": DATA_SHA}]
    inputs.extend({"collectionId": "nuclr-embeddings-steinmetz-joint-10m", "versionId": aid}
                  for aid in TARGETS.values())
    outputs = [dict(path=name, kind=kind, versionId=file_digest(output / name)) for name, kind in
               (("summary.json", "metrics"), ("predictions.csv.gz", "predictions"))]
    write_json(output / "eden-artifacts.json", dict(inputs=inputs, outputs=outputs))


if __name__ == "__main__":
    main()
