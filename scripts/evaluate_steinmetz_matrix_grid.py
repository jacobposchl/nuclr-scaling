"""Apply the E41 VIS5 probe grid to the four matched seed-42 encoders near 50k steps."""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from scripts import evaluate_steinmetz_grid as grid
from scripts import evaluate_steinmetz_source_transfer as transfer
from scripts.transfer_steinmetz_vis import check


SOURCE_JOB = "1d6d40e75dee4b09bb4a91cf9082074a"
SOURCE_HASHES = {
    "summary.json": "9c3005a1954444b3136ef0376bd830a9a3be4e123ccead0fbf2613b87669d9e9",
    "predictions.npz": "c285640a28dec82692eee4641e73e7901bccd6f31984f2c5a11fc61f85ba25f9",
}
CROSS_COLLECTION = "nuclr-embeddings-steinmetz-cross-sources"
N_TRAIN = sum(transfer.SOURCE_COUNTS.values())


def reference(root, digest):
    """The checked matrix summary pins all source collections, including reduced sessions."""
    for name, expected in SOURCE_HASHES.items():
        check(digest(root / name) == expected, f"Changed matrix {name}")
    meta = json.loads((root / "summary.json").read_text())
    check(meta["source_split_sha256"] == digest(grid.SPLIT)
          and meta["cohort_sha256"] == grid.bias.ALL_SHA and tuple(meta["classes"]) == grid.VIS
          and meta["probe"] == dict(scaler="source-only StandardScaler", class_weight="balanced",
                                    C=1.0, penalty="l2", solver="newton-cg", max_iter=1000),
          "Changed matrix split, cohort or classifier")
    return meta


def evaluate(store, spec, units, meta, saved, condition, workers):
    """Process one encoder at a time. Only aggregate statistics leave this function."""
    encoder, entry, _, _, target_id = condition
    record = meta["conditions"][encoder]
    prior = record["probes"]["Pooled"]
    versions = record["sources"]
    check(all(record[k] == v for k, v in entry.items()) and record["target_id"] == target_id
          and set(versions) == set(grid.SINGLES) and tuple(prior["datasets"]) == grid.SINGLES
          and prior["n_train"] == N_TRAIN and prior["archived"] == (encoder == "Joint"),
          f"Wrong {encoder} matrix baseline")
    mapping = dict(spec, steinmetz={encoder: target_id})
    query, ids, mice, truth, _ = grid.all_visual(grid.target_data(store, entry, mapping, units, encoder))
    for key, values in (("id", ids), ("mouse", mice), ("area", truth),
                        ("session", [units[i]["session"] for i in ids])):
        np.testing.assert_array_equal(values, saved[key])
    batches = grid.source_batches(store, entry, versions, meta["training_cohorts"], joint=encoder == "Joint")
    check({d: b[2] for d, b in batches.items()} == record["source_sessions"],
          f"Changed {encoder} extraction coverage")
    features = np.concatenate([batches[d][0] for d in grid.SINGLES])
    labels = np.concatenate([batches[d][1] for d in grid.SINGLES])
    datasets = np.concatenate([np.repeat(d, len(batches[d][1])) for d in grid.SINGLES])
    check(len(labels) == N_TRAIN, "Unexpected training size")
    _, weights, fits = grid.fit_grid(features, labels, datasets, query, workers)
    check(grid.GRID[0] == (1.0, "pooled") and len(fits) == 16, "Unexpected grid")
    original = fits[0][2]
    baseline = saved[f"{encoder}_Pooled_logits"]
    np.testing.assert_allclose(original, baseline, rtol=1e-7, atol=1e-7)
    np.testing.assert_array_equal(np.asarray(grid.VIS)[original.argmax(1)], saved[f"{encoder}_Pooled"])

    variants = []
    for (c, mode), (_, _, logits, iterations) in zip(grid.GRID, fits, strict=True):
        result, _ = grid.bias.scores(logits, truth, mice)
        result["per_mouse"] = {m: v["macro_auroc_ovr"] for m, v in result["per_mouse"].items()}
        result.pop("mice")
        result.pop("classes")
        variants.append(dict(C=c, weighting=mode, iterations=iterations, **result))
    scores = prior["scores"]
    np.testing.assert_array_equal(variants[0]["confusion"], scores["confusion"])
    for key in ("macro_f1", "balanced_accuracy", "macro_auroc_ovr"):
        np.testing.assert_allclose(variants[0][key], scores[key], rtol=0, atol=1e-12)
    for area in grid.VIS:
        np.testing.assert_allclose(variants[0]["auroc_ovr"][area], scores["auroc_ovr"][area],
                                   rtol=0, atol=1e-12)
    return weights, dict(**entry, target_id=target_id, sources=versions,
                         source_sessions=record["source_sessions"], baseline_matched_calls=len(ids),
                         baseline_max_logit_difference=float(np.abs(original - baseline).max()),
                         variants=variants)


def main():
    from src.artifacts.store import ArtifactStore, file_digest, write_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--processed", type=Path, required=True)
    parser.add_argument("--source-results", type=Path, required=True, help="Original 16-cell matrix output")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=8)
    args = parser.parse_args()
    meta = reference(args.source_results, file_digest)
    store = ArtifactStore(args.store)
    units = grid.load_units(args.processed, file_digest)
    spec = json.loads(grid.SPEC.read_text())
    inputs = {(grid.DATA, grid.DATA_SHA)}
    collections = {aid: collection for collection, aid in transfer.SOURCES.values()}
    records = {}
    weights = None
    with np.load(args.source_results / "predictions.npz", allow_pickle=False) as saved:
        check(tuple(saved["classes"]) == grid.VIS, "Changed class order")
        mice = saved["mouse"]
        mouse_counts = {str(m): int((mice == m).sum()) for m in np.unique(mice)}
        for condition in transfer.conditions(spec):
            encoder, _, _, target_collection, target_id = condition
            current, record = evaluate(store, spec, units, meta, saved, condition, args.workers)
            check(weights is None or current == weights, "Source weights differ between encoders")
            weights = current
            records[encoder] = record
            inputs.add((target_collection, target_id))
            inputs.update((collections.get(aid, CROSS_COLLECTION), aid) for aid in record["sources"].values())
            print(encoder, "completed", len(record["variants"]), "fits, baseline max delta",
                  record["baseline_max_logit_difference"], flush=True)
    check(set(records) == set(transfer.SOURCES), "Incomplete encoder grid")
    output = Path(os.environ["EDEN_OUTPUT_DIR"])
    output.mkdir(parents=True, exist_ok=True)
    summary = dict(
        source_job=SOURCE_JOB, source_hashes=SOURCE_HASHES, source_probe="Pooled",
        grid_job="ad760995e6e243069e721185719b291b", classes=grid.VIS, cohort_sha256=grid.bias.ALL_SHA,
        source_split_sha256=meta["source_split_sha256"], training_cohorts=meta["training_cohorts"],
        n_train=N_TRAIN, weights=weights, test_mice=mouse_counts, sessions=meta["sessions"],
        workers=args.workers, conditions=records,
        protocol="Source-only unweighted StandardScaler, L2 newton-cg, max_iter=1000. "
                 "Pooled weights balance five areas. Equal dataset/class weights balance 15 cells. "
                 "AUROC uses softmax log odds. Within-mouse means omit undefined areas and "
                 "weight eligible mice equally. Confusions have true rows and predicted columns.")
    (output / "summary.json").write_text(json.dumps(summary, allow_nan=False, separators=(",", ":")) + "\n")
    columns = ("C", "weighting", "macro_f1", "macro_auroc_ovr", "within_mouse_macro_auroc_ovr",
               "balanced_accuracy", "log_loss", "iterations")
    with (output / "scores.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("encoder", "epoch", *columns))
        for encoder, record in records.items():
            for row in record["variants"]:
                writer.writerow((encoder, record["epoch"], *(row[k] for k in columns)))
    outputs = [dict(path=p, kind="metrics", versionId=file_digest(output / p))
               for p in ("summary.json", "scores.csv")]
    write_json(output / "eden-artifacts.json", dict(
        inputs=[dict(collectionId=c, versionId=v) for c, v in sorted(inputs)], outputs=outputs))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
