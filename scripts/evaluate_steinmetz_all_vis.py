"""Score four frozen source probes across all Steinmetz sessions with shared visual areas."""
import argparse
import csv
import gzip
import json
import os
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from scripts.evaluate_steinmetz_regions import SPEC, VIS, assignment_hash, report, target_data
from scripts.evaluate_steinmetz_single import DATA
from scripts.evaluate_steinmetz_source_transfer import COHORT_SHA, SOURCES, conditions, validate_source
from scripts.steinmetz_source_probe import source_logits
from scripts.transfer_steinmetz_vis import DATA_SHA, check, load_units


# Reference files for the original three-mouse test. No target labels enter fitting.
ORIGINAL = {
    "summary.json": "a99fd76cc5aee8b7dae4f863ef044e03c0580184e92480204bc98ed3e0e95a62",
    "predictions.csv.gz": "bd0045999f96d4ab10e67f0fdcc114581bba5d42637e2204f43deed49296fb41",
    "heads-VB.npz": "76d94190f6ef44eddbbf98f537c9cfc4f23d82c2ab73751b534518ec64348d9b",
    "heads-VC.npz": "b82071b07d976333eacec355dac0e2cddcb33a59eeffa716f9f43fbbaa1df783",
    "heads-IBL.npz": "9f3ba9b67bf69a6fd037fe0a5b4928683690d45e9a8888333781b7003b259dbc",
    "heads-Joint.npz": "24a6955f1a2b1cfdaff654df1badfb06a2af8c163d8678a5b0de59b63fe2bc7e",
}
ALL_SHA = "c71516e1f6c281a2b396f81fe280d2a0d946ab2f41bf97c3b3958341e1ee6831"


def all_visual(data):
    x, ids, mice, areas, _, split = data
    sel = np.flatnonzero(np.isin(areas, VIS))
    sel = sel[np.argsort(ids[sel])]
    ids, mice, areas, test = ids[sel], mice[sel], areas[sel], split[sel] == "test"
    check(len(ids) == len(set(ids)) == 4746 and len(set(mice)) == 9,
          "Unexpected visual target population")
    check(assignment_hash(zip(ids, mice, areas, strict=True)) == ALL_SHA, "All-mouse cohort changed")
    check(assignment_hash(zip(ids[test], mice[test], areas[test], strict=True)) == COHORT_SHA,
          "Test subset changed")
    return x[sel], ids, mice, areas, test


def visual_auroc(areas, logits):
    """Pool neurons and rank by softmax log-odds, weighting each area equally."""
    check(set(areas) == set(VIS) and logits.shape == (len(areas), len(VIS)),
          "Expected all five visual areas and matching scores")
    by_area = {}
    for i, area in enumerate(VIS):
        odds = logits[:, i] - np.logaddexp.reduce(np.delete(logits, i, axis=1), axis=1)
        by_area[area] = float(roc_auc_score(areas == area, odds))
    return dict(auroc_ovr=by_area, macro_auroc_ovr=float(np.mean(list(by_area.values()))))


def main():
    from src.artifacts.store import ArtifactStore, file_digest, write_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--processed", type=Path, required=True)
    parser.add_argument("--source-results", type=Path, required=True)
    parser.add_argument("--reference-predictions", type=Path,
                        help="Check all calls against the original all-session evaluation")
    args = parser.parse_args()
    source = args.source_results
    for filename, sha in ORIGINAL.items():
        check(file_digest(source / filename) == sha, f"Unexpected source result {filename}")
    baseline = json.loads((source / "summary.json").read_text())
    check(baseline["probe"]["scaler"] == "source-only StandardScaler"
          and baseline["probe"]["class_weight"] == "balanced"
          and baseline["probe"]["C"] == 1 and tuple(baseline["classes"]) == VIS,
          "Unexpected reference probe")
    with gzip.open(source / "predictions.csv.gz", "rt", newline="") as stream:
        fixed = list(csv.DictReader(stream))
    check(len(fixed) == 2026, "Incomplete reference predictions")

    output = Path(os.environ["EDEN_OUTPUT_DIR"])
    output.mkdir(parents=True, exist_ok=True)
    store = ArtifactStore(args.store)
    spec = json.loads(SPEC.read_text())
    units = load_units(args.processed, file_digest)
    inputs = [dict(collectionId=DATA, versionId=DATA_SHA)]
    predictions, records, assignments = {}, {}, {}
    for name, entry, sources, collection, target_id in conditions(spec):
        source_collection, source_id = SOURCES[name]
        saved = baseline["conditions"][name]
        validate_source(saved["source"], entry, source_id, sources, assignments)
        check(saved["target_id"] == target_id, "Changed target encoder")
        mapped = dict(spec, steinmetz={name: target_id})
        x, ids, mice, areas, test = all_visual(target_data(store, entry, mapped, units, name))
        with np.load(source / f"heads-{name}.npz", allow_pickle=False) as head:
            check(head["source_id"].item() == source_id and tuple(head["sources"]) == sources,
                  "Wrong probe source")
            logits = source_logits(head, entry, x)
            calls = head["classes"][logits.argmax(axis=1)]
        for col, values in (("id", ids), ("mouse", mice), ("area", areas), (name, calls)):
            np.testing.assert_array_equal(values[test], [row[col] for row in fixed])
        scores = report(areas, calls, VIS, mice)
        scores.update(visual_auroc(areas, logits))
        records[name] = dict(**entry, source=saved["source"], target_id=target_id, scores=scores)
        predictions[name] = calls
        inputs.extend([dict(collectionId=source_collection, versionId=source_id),
                       dict(collectionId=collection, versionId=target_id)])
        print(name, scores["n"], scores["macro_f1"], scores["balanced_accuracy"],
              scores["macro_auroc_ovr"], flush=True)

    sessions = [units[uid]["session"] for uid in ids]
    check(len(set(sessions)) == 23, "Unexpected session count")
    with gzip.open(output / "predictions.csv.gz", "wt", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("id", "mouse", "session", "area", *predictions))
        writer.writerows(zip(ids, mice, sessions, areas, *predictions.values(), strict=True))
    summary = dict(classes=list(VIS), conditions=records, probe=baseline["probe"], source_hashes=ORIGINAL,
                   cohort_sha256=ALL_SHA, sessions=len(set(sessions)), matched_subset=len(fixed),
                   protocol="Frozen source probes on all eligible Steinmetz neurons, pooled by neuron")
    if args.reference_predictions:
        digest = file_digest(args.reference_predictions)
        check(digest == "59ae7d0d8c4715d11fde655b701120b671d8b1b99cbf7a4c75635c40b2d66fb4",
              "Unexpected all-session reference predictions")
        with gzip.open(args.reference_predictions) as old, gzip.open(output / "predictions.csv.gz") as new:
            check(old.read() == new.read(), "All-session calls changed")
        summary["matched_predictions_sha256"] = digest
    write_json(output / "summary.json", summary)
    outputs = [dict(kind=kind, path=file, versionId=file_digest(output / file))
               for kind, file in (("predictions", "predictions.csv.gz"), ("metrics", "summary.json"))]
    write_json(output / "eden-artifacts.json", dict(inputs=inputs, outputs=outputs))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
