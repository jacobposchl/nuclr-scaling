"""Cross seed-42 NuCLR encoders with four VIS5 source probes on all Steinmetz mice."""
import argparse
import csv
import gzip
import json
import os
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts import evaluate_steinmetz_source_transfer as transfer
from scripts import steinmetz_source_probe as source
from scripts.evaluate_steinmetz_all_vis import ALL_SHA, ORIGINAL, all_visual, visual_auroc
from scripts.evaluate_steinmetz_regions import PLAN, SPEC, VIS, fit, predict, report, target_data
from scripts.transfer_steinmetz_vis import DATA_SHA, check, load_units


REFERENCE_SHA = "59ae7d0d8c4715d11fde655b701120b671d8b1b99cbf7a4c75635c40b2d66fb4"
SINGLES = tuple(source.DATASETS)
PROBES = {**{s: (s,) for s in SINGLES}, "Pooled": SINGLES}


def source_grid(paths):
    """Each JSON file maps encoder -> source dataset -> collection receipt or version ID."""
    grid = {(name, dataset): transfer.SOURCES[name] for name in transfer.SOURCES
            for dataset in SINGLES if name in (dataset, "Joint")}
    for path in paths:
        for encoder, row in json.loads(path.read_text()).items():
            for dataset, item in row.items():
                key = encoder, dataset
                check(encoder in SINGLES and dataset in SINGLES and key not in grid,
                      f"Unexpected or duplicate encoder/source pair {key}")
                grid[key] = (("nuclr-embeddings-steinmetz-cross-sources", item)
                             if isinstance(item, str) else (item["collectionId"], item["versionId"]))
    check(not paths or len(grid) == 12, "Expected all six cross-source collections")
    return grid


def joint_e41_plan(spec):
    """Use the final joint embeddings for both sides. No archived head applies."""
    checkpoints = json.loads(PLAN.read_text())["checkpoints"]
    entry, = [e for e in checkpoints if e["seed"] == 42 and e["epoch"] == 41]
    check(entry["run_id"] == "gy8rikh7" and entry["step"] == 149978,
          "Unexpected final joint checkpoint")
    # For seed 42 the 'ibl' key points to the full three-dataset extraction.
    source_ref = (transfer.SOURCES["Joint"][0], spec["ibl"]["42-41"])
    grid = {("Joint", dataset): source_ref for dataset in SINGLES}
    return grid, [("Joint", entry, None, transfer.JOINT_TARGETS, spec["steinmetz"]["42-41"])]


def cross_partitions(partitions, index, name):
    """A crossed extraction may omit sessions with no eligible neurons."""
    dataset = source.DATASETS[name]
    training, = [r for r in partitions["pretrain"] if r["dataset_id"] == dataset]
    sessions = [s["session_id"] for s in index["sessions"]
                if s["dataset_id"] == dataset and s["split"] == "pretrain"]
    check(sessions and set(sessions) <= set(training["sessions"]), f"Unexpected {name} sessions")
    return dict(partitions, pretrain=[dict(training, sessions=sessions)])


def source_batches(store, entry, versions, expected, *, joint=False):
    """Read each pretraining partition once and require the original unit/mouse/label assignments."""
    partitions = json.loads(source.SPLIT.read_text())["partitions"]
    batches, indexes = {}, {}
    for name, aid in versions.items():
        if aid not in indexes:
            recipe = store.read("collections", aid, verify=True)["recipe"]
            check(recipe["checkpoint_id"] == entry["checkpoint_id"]
                  and recipe["output"] == "unit_mean" and recipe["representation"] == "encoder"
                  and recipe["normalization"] == "none" and recipe["dtype"] == "bfloat16"
                  and recipe["window"]["duration_seconds"] == recipe["window"]["step_seconds"] == 20
                  and recipe["window"].get("max_windows_per_session") is None,
                  f"Wrong source encoder or extraction recipe for {name}")
            root = store.path("collections", aid)
            index = json.loads((root / "index.json").read_text())
            check(index["dimension"] == 256, "Unexpected source feature dimension")
            indexes[aid] = root, index
        root, index = indexes[aid]
        crossed = not joint and aid != transfer.SOURCES[name][1]
        split = cross_partitions(partitions, index, name) if crossed else partitions
        x, y, info = source._source_rows(root, index, name, split)
        # Only session count may change. The exact (dataset, neuron, mouse, area)
        # hash, support, mouse count and flagged VC session must still match.
        reference = dict(expected[name], sessions=info["sessions"]) if crossed else expected[name]
        check(len(y) == transfer.SOURCE_COUNTS[name] and info == reference,
              f"Unmatched source cohort for {name}")
        batches[name] = x, y, info["sessions"]
    return batches


def archived_head(path, entry, datasets, version, train, digest):
    check(digest(path) == ORIGINAL[path.name], f"Changed reference head {path.name}")
    with np.load(path, allow_pickle=False) as saved:
        check(saved["source_id"].item() == version and tuple(saved["sources"]) == datasets
              and saved["checkpoint_id"].item() == entry["checkpoint_id"], "Wrong archived probe")
        head = dict(saved)
    scaler = StandardScaler().fit(train.astype(np.float64))
    np.testing.assert_allclose(head["scaler_mean"], scaler.mean_, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(head["scaler_scale"], scaler.scale_, atol=1e-10, rtol=1e-10)
    return head


def fit_head(entry, train, labels, query):
    storage = {}
    model = fit(train, labels, VIS, storage, "source")
    head = {k.removeprefix("source_"): v for k, v in storage.items()}
    head["checkpoint_id"] = np.asarray(entry["checkpoint_id"])
    logits = source.source_logits(head, entry, query)
    np.testing.assert_allclose(logits, model.decision_function(query.astype(np.float64)),
                               atol=1e-10, rtol=1e-10)
    np.testing.assert_array_equal(head["classes"][logits.argmax(1)], predict(model, query))
    return head, logits


def main():
    from src.artifacts.store import ArtifactStore, file_digest, write_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", required=True, type=Path)
    parser.add_argument("--processed", required=True, type=Path)
    parser.add_argument("--source-results", required=True, type=Path, help="Original VIS5 head directory")
    parser.add_argument("--reference-predictions", required=True, type=Path, help="All-session predictions.csv.gz")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--joint-only", action="store_true", help="Score the four probes for joint E14")
    mode.add_argument("--joint-e41", action="store_true", help="Refit all four probes for joint E41")
    mode.add_argument("--cross-sources", type=Path, nargs="+", help="JSON encoder -> source -> receipt")
    args = parser.parse_args()
    original = args.source_results / "summary.json"
    check(file_digest(original) == ORIGINAL["summary.json"], "Changed source summary")
    reference = json.loads(original.read_text())
    check(tuple(reference["classes"]) == VIS and reference["probe"] == dict(
        scaler="source-only StandardScaler", class_weight="balanced", C=1.0, penalty="l2",
        solver="newton-cg", max_iter=1000), "Unexpected original classifier")
    expected = reference["conditions"]["Joint"]["source"]["datasets"]
    check(file_digest(args.reference_predictions) == REFERENCE_SHA, "Changed all-session predictions")
    with gzip.open(args.reference_predictions, "rt", newline="") as stream:
        fixed = list(csv.DictReader(stream))

    store = ArtifactStore(args.store)
    spec = json.loads(SPEC.read_text())
    units = load_units(args.processed, file_digest)
    output = Path(os.environ["EDEN_OUTPUT_DIR"])
    output.mkdir(parents=True, exist_ok=True)
    inputs = {(transfer.DATA, DATA_SHA)}
    outputs, rows, predictions, records = [], [], {}, {}
    assignments = {s: expected[s]["assignment_sha256"] for s in SINGLES}
    if args.joint_e41:
        grid, conditions = joint_e41_plan(spec)
    else:
        grid = source_grid(args.cross_sources or [])
        conditions = transfer.conditions(spec)
    for encoder, entry, diagonal, collection, target_id in conditions:
        if args.joint_only and encoder != "Joint":
            continue
        if diagonal is not None:
            saved = reference["conditions"][encoder]
            version = transfer.SOURCES[encoder][1]
            transfer.validate_source(saved["source"], entry, version, diagonal, assignments)
            check(saved["target_id"] == target_id, "Changed target encoder")
        mapping = dict(spec, steinmetz={encoder: target_id})
        query, ids, mice, truth, _ = all_visual(target_data(store, entry, mapping, units, encoder))
        sessions = np.asarray([units[i]["session"] for i in ids])
        check(len(set(sessions)) == 23, "Unexpected session count")
        for key, values in (("id", ids), ("mouse", mice), ("session", sessions), ("area", truth)):
            np.testing.assert_array_equal(values, [r[key] for r in fixed])
            predictions[key] = values
        inputs.add((collection, target_id))
        inputs.update(grid[encoder, s] for s in SINGLES)
        versions = {s: grid[encoder, s][1] for s in SINGLES}
        batches = source_batches(store, entry, versions, expected, joint=encoder == "Joint")
        records[encoder] = dict(**entry, target_id=target_id, sources=versions, probes={},
                                source_sessions={s: batches[s][2] for s in SINGLES})
        for probe, datasets in PROBES.items():
            key = f"{encoder}_{probe}"
            train = np.concatenate([batches[s][0] for s in datasets])
            labels = np.concatenate([batches[s][1] for s in datasets])
            archived = datasets == diagonal
            if archived:
                path = args.source_results / f"heads-{encoder}.npz"
                head = archived_head(path, entry, datasets, version, train, file_digest)
                logits = source.source_logits(head, entry, query)
            else:
                head, logits = fit_head(entry, train, labels, query)
            calls = head["classes"][logits.argmax(axis=1)]
            if archived:
                np.testing.assert_array_equal(calls, [r[encoder] for r in fixed])
            metrics = report(truth, calls, VIS, mice)
            metrics.update(visual_auroc(truth, logits))
            predictions[key], predictions[key + "_logits"] = calls, logits
            records[encoder]["probes"][probe] = dict(datasets=datasets, n_train=len(labels),
                                                    archived=archived, scores=metrics)
            head.update(sources=np.asarray(datasets), source_ids=np.asarray([versions[s] for s in datasets]))
            name = f"heads-{key}.npz"
            np.savez_compressed(output / name, **head)
            outputs.append(dict(kind="heads", path=name, versionId=file_digest(output / name),
                                seed=entry["seed"], epoch=entry["epoch"], step=entry["step"]))
            row = (encoder, probe, entry["seed"], entry["epoch"], entry["step"], len(labels),
                   len(truth), 100 * metrics["macro_f1"], metrics["macro_auroc_ovr"])
            rows.append(row)
            print(*row, flush=True)

    check(len(rows) == (16 if args.cross_sources else 4), "Incomplete matrix")
    np.savez_compressed(output / "predictions.npz", classes=VIS, **predictions)
    with (output / "scores.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("encoder", "probe", "seed", "epoch", "steps", "n_train", "n_test",
                         "macro_f1_pct", "macro_auroc_ovr"))
        writer.writerows(rows)
    write_json(output / "summary.json", dict(
        classes=VIS, conditions=records, training_cohorts=expected, probe=reference["probe"],
        source_split_sha256=file_digest(source.SPLIT), cohort_sha256=ALL_SHA,
        source_hashes={"summary.json": ORIGINAL["summary.json"]} if args.joint_e41 else ORIGINAL,
        reference_predictions_sha256=REFERENCE_SHA, sessions=23, script_sha256=file_digest(__file__),
        protocol="Freeze encoder and source-only probe. Pool all eligible Steinmetz neurons, "
                 "macro F1 and macro one-vs-rest AUROC using softmax log odds."))
    for name, kind in (("predictions.npz", "predictions"), ("scores.csv", "metrics"),
                       ("summary.json", "metrics")):
        outputs.append(dict(path=name, kind=kind, versionId=file_digest(output / name)))
    write_json(output / "eden-artifacts.json", dict(
        inputs=[dict(collectionId=c, versionId=v) for c, v in sorted(inputs)], outputs=outputs))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
