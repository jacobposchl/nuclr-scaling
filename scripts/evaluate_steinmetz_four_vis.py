"""Refit matched seed-42 visual probes without VISl and test on three Steinmetz mice."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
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
HEAD_SHA = {
    "Steinmetz": "8931b27afd50c2286319b413fb8178cf2e090b70b5c9668ae959d84ee430498d",
    "VB": "b6a9b3047dcdbe48fe14c29adc021c2dcca84f4a80033917e7b03d746d62ef24",
    "VC": "6b8b890a4961e3b29fba2556785b64f0d1e7ddcce55db5a2f78a19b268026e93",
    "IBL": "6d2dfc33e2258b25e0250dfdee203d7e2a7656fda0e806cd91ee3e276eeb6256",
    "Joint": "e3f230f3f1a6a607b1391a3f3706d69ef6c4eeab01fd936e76b000028bb35752",
}
CALL_SHA = "95cbe55a8e94232b1e9e5163c028b18002360e322cc203fe65f52b8280b43384"
# Fingerprint of the four external F1/AUROC pairs logged before the E424 check.
EXTERNAL_SHA = "6cc0401253512c6356c27fafe6d8ae07e352530b346cdc35b0b91b502ceff5b0"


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


def decision(head, query):
    z = (query.astype(np.float64) - head["scaler_mean"]) / head["scaler_scale"]
    return z @ head["coef"].T + head["intercept"]


def evaluate(train, y, query, truth, mice):
    check(set(y) == set(CLASSES) and set(truth) == set(CLASSES), "Four areas required")
    storage = {}
    model = fit(train, y, CLASSES, storage, "source")
    head = {k.removeprefix("source_"): v for k, v in storage.items()}
    logits = decision(head, query)
    np.testing.assert_allclose(logits, model.decision_function(query.astype(np.float64)),
                               atol=1e-10, rtol=1e-10)
    scores, calls = metrics(truth, mice, logits)
    np.testing.assert_array_equal(calls, predict(model, query))
    return head, scores, calls, logits


def saved_head(path, name, entry, source_id, sources, train, digest):
    check(digest(path) == HEAD_SHA[name], f"Changed {name} head")
    with np.load(path, allow_pickle=False) as saved:
        check(saved["checkpoint_id"].item() == entry["checkpoint_id"]
              and saved["source_id"].item() == source_id and tuple(saved["classes"]) == CLASSES
              and (name == "Steinmetz" or tuple(saved["sources"]) == sources),
              f"Wrong {name} head provenance")
        head = {k: saved[k] for k in ("classes", "scaler_mean", "scaler_scale", "coef", "intercept")}
    scaler = StandardScaler().fit(train.astype(np.float64))
    np.testing.assert_allclose(head["scaler_mean"], scaler.mean_, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(head["scaler_scale"], scaler.scale_, atol=1e-10, rtol=1e-10)
    return head


def compare_local(path, digest, head, data, train, y, calls, logits, score):
    """First require the historical head to reproduce every original prediction."""
    check(digest(path) == CALL_SHA, "Changed E424 predictions")
    with gzip.open(path, "rt", newline="") as f:
        rows = list(csv.DictReader(f))
    x, ids, mice, areas = transfer.held_out(data)
    original = head["classes"][decision(head, x).argmax(1)]
    for key, values in (("id", ids), ("mouse", mice), ("area", areas), ("Steinmetz", original)):
        np.testing.assert_array_equal(values, [r[key] for r in rows])
    mask = np.isin(areas, CLASSES)
    np.testing.assert_array_equal(original[mask], calls)
    # Diagnostic only. Keep the archived probe for both reported metrics.
    with threadpool_limits(limits=1):
        _, fresh, predictions, z = evaluate(train, y, x[mask], areas[mask], mice[mask])
    diagnostic = dict(verified_original_calls=len(rows), retained=len(calls),
                      archive_f1=score, prior_f1=LOCAL_F1, refit_f1=fresh["macro_f1"],
                      archive_matches_prior=bool(abs(score - LOCAL_F1) <= 1e-9),
                      refit_changed_calls=int((predictions != calls).sum()),
                      max_abs_logit_difference=float(np.max(np.abs(z - logits))))
    print("E424 archived vs single-thread refit", diagnostic, flush=True)
    return dict(**diagnostic, original_calls_sha256=CALL_SHA)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--processed", type=Path, required=True)
    parser.add_argument("--original-steinmetz", type=Path, help="Fixed E424 output directory")
    parser.add_argument("--external-heads", type=Path, help="Four-area external fit output directory")
    args = parser.parse_args()
    if bool(args.original_steinmetz) != bool(args.external_heads):
        parser.error("Provide both head directories or neither")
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
        if args.external_heads:
            local = name == "Steinmetz"
            archive = (args.original_steinmetz / "heads.npz" if local
                       else args.external_heads / f"heads-{name}.npz")
            head = saved_head(archive, name, entry, source_id, sources, train, file_digest)
            meta["archived_head_sha256"] = HEAD_SHA[name]
            logits = decision(head, query)
            scores, calls = metrics(truth, mice, logits)
            if local:
                meta["comparison"] = compare_local(args.original_steinmetz / "predictions.csv.gz",
                    file_digest, head, data, train, y, calls, logits, scores["macro_f1"])
        else:
            head, scores, calls, logits = evaluate(train, y, query, truth, mice)
            if name == "Steinmetz":
                np.testing.assert_allclose(scores["macro_f1"], LOCAL_F1, atol=1e-9, rtol=0,
                                           err_msg="Refit differs from E424. Compare archived heads.")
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

    if args.external_heads:
        external = {n: records[n]["scores"] for n in transfer.SOURCES}
        logged = "|".join(f"{n}:{s['macro_f1']:.11f}:{s['macro_auroc_ovr']:.11f}"
                          for n, s in sorted(external.items()))
        check(hashlib.sha256(logged.encode()).hexdigest() == EXTERNAL_SHA, "External scores changed")
    np.savez_compressed(output / "predictions.npz", classes=CLASSES, **predictions)
    write_json(output / "summary.json", dict(
        using_archived_heads=bool(args.external_heads),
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
