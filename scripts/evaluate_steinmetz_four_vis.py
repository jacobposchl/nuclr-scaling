"""Refit matched seed-42 visual probes without VISl and test on three Steinmetz mice."""
import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from scripts import evaluate_steinmetz_fixed_vis as fixed
from scripts import evaluate_steinmetz_source_transfer as transfer
from scripts import steinmetz_source_probe as source
from scripts.evaluate_steinmetz_regions import SPEC, assignment_hash, fit, predict, report, target_data
from scripts.transfer_steinmetz_vis import DATA_SHA, check, load_units


CLASSES = fixed.TRAIN_CLASSES
TEST_SHA = "28359ad8cf80a7db9485cc5ec5d5fd4c9f93cbe18faacbdc14b4a2b6bb634332"
TRAIN_N = {"VB": 16270, "VC": 7765, "IBL": 1130, "Joint": 25165, "Steinmetz": 2720}
LOCAL_F1 = 0.1905258951  # Prior E424 calls restricted to the four supported areas.


def held_out(data):
    x, ids, mice, areas = transfer.held_out(data)
    keep = np.isin(areas, CLASSES)
    ids, mice, areas = ids[keep], mice[keep], areas[keep]
    check(len(ids) == 1495 and Counter(areas) == dict(zip(CLASSES, (252, 715, 317, 211), strict=True))
          and Counter(mice) == dict(zip(transfer.MICE, (928, 40, 527), strict=True))
          and assignment_hash(zip(ids, mice, areas, strict=True)) == TEST_SHA,
          "Unexpected four-area held-out assignments")
    return x[keep], ids, mice, areas


def local_training(data):
    x, ids, mice, areas, _, split = data
    assigned = set(mice[split == "train"])
    train = (split == "train") & np.isin(areas, CLASSES)
    check(len(assigned) == 7 and assigned.isdisjoint(transfer.MICE)
          and assigned - set(mice[train]) == {"richards"}
          and set(ids[train]).isdisjoint(ids[split == "test"]), "Invalid Steinmetz training split")
    check(assignment_hash(zip(ids[train], mice[train], areas[train], strict=True)) == fixed.TRAIN_SHA
          and Counter(areas[train]) == dict(zip(CLASSES, (1154, 1016, 383, 167), strict=True)),
          "Unexpected Steinmetz training assignments")
    return x[train], areas[train], dict(assignment_sha256=fixed.TRAIN_SHA, contributing_mice=6)


def external_training(store, entry, source_id, sources, assignments):
    """Verify the original eligibility and matching single/joint units, then remove VISl."""
    recipe = store.read("collections", source_id, verify=True)["recipe"]
    check(recipe["checkpoint_id"] == entry["checkpoint_id"] and recipe["output"] == "unit_mean"
          and recipe["representation"] == "encoder" and recipe["normalization"] == "none"
          and recipe["dtype"] == "bfloat16"
          and recipe["window"]["duration_seconds"] == recipe["window"]["step_seconds"] == 20,
          "Unexpected source encoder or extraction")
    root = store.path("collections", source_id)
    index = json.loads((root / "index.json").read_text())
    check(index["dimension"] == 256, "Source dimension changed")
    partitions = json.loads(source.SPLIT.read_text())["partitions"]
    batches = [source._source_rows(root, index, name, partitions) for name in sources]
    x = np.concatenate([b[0] for b in batches])
    y = np.concatenate([b[1] for b in batches])
    meta = dict(checkpoint_id=entry["checkpoint_id"], source_id=source_id, sources=sources,
                n=len(y), support=dict(Counter(y.tolist())),
                datasets={name: b[2] for name, b in zip(sources, batches, strict=True)})
    transfer.validate_source(meta, entry, source_id, sources, assignments)
    keep = np.isin(y, CLASSES)
    return x[keep], y[keep], dict(five_area_assignment_sha256={s: assignments[s] for s in sources})


def metrics(truth, mice, logits):
    """Pool test neurons. Rank each class by its softmax log odds, with half credit for ties."""
    check(logits.shape == (len(truth), len(CLASSES)) and np.isfinite(logits).all(),
          "Invalid four-area logits")
    calls = np.asarray(CLASSES)[logits.argmax(1)]
    scores = report(truth, calls, CLASSES, mice)  # Confusion counts checked against sklearn.
    auc = {}
    for i, area in enumerate(CLASSES):
        pos = truth == area
        odds = logits[:, i] - np.logaddexp.reduce(np.delete(logits, i, axis=1), axis=1)
        auc[area] = float(roc_auc_score(pos, odds))
        n = int(pos.sum())
        rank_auc = (rankdata(odds)[pos].sum() - n * (n + 1) / 2) / (n * (len(pos) - n))
        np.testing.assert_allclose(auc[area], rank_auc, atol=1e-12, rtol=0)
    scores.update(auroc_ovr=auc, macro_auroc_ovr=float(np.mean(list(auc.values()))))
    return scores, calls


def evaluate(train, y, query, truth, mice):
    check(set(y) == set(CLASSES) and set(truth) == set(CLASSES), "Four areas required")
    storage = {}
    model = fit(train, y, CLASSES, storage, "source")
    head = {k.removeprefix("source_"): v for k, v in storage.items()}
    z = (query.astype(np.float64) - head["scaler_mean"]) / head["scaler_scale"]
    logits = z @ head["coef"].T + head["intercept"]
    np.testing.assert_allclose(logits, model.decision_function(query.astype(np.float64)),
                               atol=1e-10, rtol=1e-10)
    scores, calls = metrics(truth, mice, logits)
    np.testing.assert_array_equal(calls, predict(model, query))
    return head, scores, calls, logits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--processed", type=Path, required=True)
    args = parser.parse_args()
    from src.artifacts.store import ArtifactStore, file_digest, write_json

    output = Path(os.environ["EDEN_OUTPUT_DIR"])
    output.mkdir(parents=True, exist_ok=True)
    store = ArtifactStore(args.store)
    spec = json.loads(SPEC.read_text())
    units = load_units(args.processed, file_digest)
    inputs = [dict(collectionId=transfer.DATA, versionId=DATA_SHA)]
    outputs, records, predictions, assignments = [], {}, {}, {}
    plan = list(transfer.conditions(spec))
    plan.append(("Steinmetz", fixed.ENTRY, ("Steinmetz",), fixed.EMBEDDINGS, fixed.COLLECTION))
    for name, entry, sources, collection, target_id in plan:
        mapping = dict(spec, steinmetz={name: target_id})
        data = target_data(store, entry, mapping, units, name)
        query, ids, mice, truth = held_out(data)
        for key, values in (("id", ids), ("mouse", mice), ("area", truth)):
            np.testing.assert_array_equal(predictions.setdefault(key, values), values)
        inputs.append(dict(collectionId=collection, versionId=target_id))
        if name == "Steinmetz":
            source_id = target_id
            train, y, meta = local_training(data)
        else:
            source_collection, source_id = transfer.SOURCES[name]
            inputs.append(dict(collectionId=source_collection, versionId=source_id))
            train, y, meta = external_training(store, entry, source_id, sources, assignments)
        check(len(y) == TRAIN_N[name], f"Wrong {name} training size")
        head, scores, calls, logits = evaluate(train, y, query, truth, mice)
        if name == "Steinmetz":
            np.testing.assert_allclose(scores["macro_f1"], LOCAL_F1, atol=1e-9, rtol=0)
        path = output / f"heads-{name}.npz"
        np.savez_compressed(path, **head, checkpoint_id=entry["checkpoint_id"],
                            sources=sources, source_id=source_id)
        outputs.append(dict(kind="heads", path=path.name, versionId=file_digest(path),
                            seed=entry["seed"], epoch=entry["epoch"], step=entry["step"]))
        predictions[name], predictions[name + "_logits"] = calls, logits
        records[name] = dict(**entry, source_id=source_id, target_id=target_id, sources=sources,
                             training=dict(**meta, n=len(y), support=dict(Counter(y.tolist()))),
                             scores=scores)
        print(name, len(y), scores["n"], scores["macro_f1"], scores["macro_auroc_ovr"], flush=True)

    np.savez_compressed(output / "predictions.npz", classes=CLASSES, **predictions)
    write_json(output / "summary.json", dict(
        classes=CLASSES, conditions=records, cohort_sha256=TEST_SHA, split=spec["split"],
        split_sha256=spec["split_sha256"], source_split_sha256=file_digest(source.SPLIT),
        manifest_sha256=DATA_SHA, script_sha256=file_digest(__file__),
        probe=dict(scaler="training-only StandardScaler", C=1, class_weight="balanced",
                   solver="newton-cg", max_iter=1000, penalty="l2"),
        protocol="Exclude VISl before scaling, fitting and testing. Pool neurons of the three "
                 "held-out mice for macro F1 and macro one-vs-rest AUROC using softmax log odds."))
    with (output / "scores.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("encoder", "seed", "epoch", "steps", "n_train", "n_test",
                         "macro_f1_pct", "macro_auroc_ovr_pct"))
        for name, row in records.items():
            scores = row["scores"]
            writer.writerow((name, row["seed"], row["epoch"], row["step"], row["training"]["n"],
                             scores["n"], 100 * scores["macro_f1"], 100 * scores["macro_auroc_ovr"]))
    for file, kind in (("scores.csv", "metrics"), ("summary.json", "metrics"),
                       ("predictions.npz", "predictions")):
        outputs.append(dict(kind=kind, path=file, versionId=file_digest(output / file)))
    write_json(output / "eden-artifacts.json", dict(inputs=inputs, outputs=outputs))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
