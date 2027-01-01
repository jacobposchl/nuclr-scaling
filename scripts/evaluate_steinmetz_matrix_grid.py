"""Apply the E41 VIS5 probe grid to the four matched seed-42 encoders near 50k steps."""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from scripts import evaluate_steinmetz_grid as grid
from scripts import evaluate_steinmetz_source_transfer as transfer
from scripts.steinmetz_source_probe import source_logits
from scripts.transfer_steinmetz_vis import check


SOURCE_JOB = "1d6d40e75dee4b09bb4a91cf9082074a"
JOINT_HEAD = "heads-Joint_Pooled.npz"
SOURCE_HASHES = {
    "summary.json": "9c3005a1954444b3136ef0376bd830a9a3be4e123ccead0fbf2613b87669d9e9",
    "predictions.npz": "c285640a28dec82692eee4641e73e7901bccd6f31984f2c5a11fc61f85ba25f9",
    JOINT_HEAD: "5c3311d0856ed2f827e34c57bff310b86e04d6f9b1c6e9fd492a00e352824c71",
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


def compact_scores(logits, truth, mice):
    result, _ = grid.bias.scores(logits, truth, mice)
    result["per_mouse"] = {m: v["macro_auroc_ovr"] for m, v in result["per_mouse"].items()}
    result.pop("mice")
    result.pop("classes")
    return result


def source_gradient(train, labels, coef, intercept, tol):
    """Check the newton-cg stopping criterion for the balanced C=1 objective."""
    y = np.searchsorted(grid.VIS, labels)
    weights = len(y) / (len(grid.VIS) * np.bincount(y)[y])
    residual = softmax(train @ coef.T + intercept, axis=1)
    residual[np.arange(len(y)), y] -= 1
    residual *= weights[:, None] / weights.sum()
    gradient = residual.T @ train + coef / weights.sum()
    largest = float(max(np.abs(gradient).max(), np.abs(residual.sum(axis=0)).max()))
    check(largest <= tol + 1e-12, f"Balanced C=1 source gradient {largest} exceeds {tol}")
    return largest


def joint_reference(path, entry, versions, features, labels, query, scaler, refit):
    """Verify the archive on current features and independently reproduce the grid's C=1 fit."""
    from scripts.decode_pretrain_eval_cosmos import fit_logreg

    with np.load(path, allow_pickle=False) as head, threadpool_limits(limits=1):
        version = transfer.SOURCES["Joint"][1]
        check(entry["epoch"] == 14 and entry["seed"] == 42
              and versions == dict.fromkeys(grid.SINGLES, version)
              and head["source_id"].item() == version and tuple(head["sources"]) == grid.SINGLES
              and tuple(head["source_ids"]) == (version,) * len(grid.SINGLES), "Wrong Joint E14 source")
        # source_logits also checks the encoder checkpoint and VIS5 class order.
        archived = source_logits(head, entry, query)
        np.testing.assert_allclose(head["scaler_mean"], scaler.mean_, atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(head["scaler_scale"], scaler.scale_, atol=1e-10, rtol=1e-10)
        canonical = fit_logreg(features, labels, np.asarray(grid.VIS))
        model = canonical.named_steps["classifier"]
        check(model.C == 1 and model.class_weight == "balanced" and model.solver == "newton-cg"
              and model.max_iter == 1000 and model.tol == 1e-4, "Unexpected C=1 classifier")
        coef, intercept, logits, _ = refit
        np.testing.assert_array_equal(coef, model.coef_)
        np.testing.assert_array_equal(intercept, model.intercept_)
        np.testing.assert_array_equal(logits, canonical.decision_function(query.astype(np.float64)))
        archived_train = (features.astype(np.float64) - head["scaler_mean"]) / head["scaler_scale"]
        archive_grad = source_gradient(archived_train, labels, head["coef"], head["intercept"], model.tol)
        train = scaler.transform(features.astype(np.float64))
        diagnostics = dict(
            verified_canonical_refit=True, solver_tolerance=model.tol,
            archive_max_abs_gradient=archive_grad,
            refit_max_abs_gradient=source_gradient(train, labels, coef, intercept, model.tol))
    return archived, diagnostics


def evaluate(store, spec, units, meta, saved, condition, workers, joint_head):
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
    scaler, weights, fits = grid.fit_grid(features, labels, datasets, query, workers)
    check(grid.GRID[0] == (1.0, "pooled") and len(fits) == 16, "Unexpected grid")
    refit = fits[0][2]
    # The original matrix refit the singles but reused an older Joint E14 probe.
    # All 64 reported settings use the same fresh grid fits, including Joint C=1.
    replay, diagnostics = refit, {}
    if encoder == "Joint":
        replay, diagnostics = joint_reference(joint_head, entry, versions, features, labels,
                                              query, scaler, fits[0])
    baseline = saved[f"{encoder}_Pooled_logits"]
    old_calls = saved[f"{encoder}_Pooled"]
    np.testing.assert_array_equal(replay, baseline)
    np.testing.assert_array_equal(np.asarray(grid.VIS)[replay.argmax(1)], old_calls)
    changed = int(np.sum(np.asarray(grid.VIS)[refit.argmax(1)] != old_calls))
    variants = [dict(C=c, weighting=mode, iterations=iterations, **compact_scores(logits, truth, mice))
                for (c, mode), (_, _, logits, iterations) in zip(grid.GRID, fits, strict=True)]
    previous = compact_scores(replay, truth, mice) if encoder == "Joint" else variants[0]
    scores = prior["scores"]
    np.testing.assert_array_equal(previous["confusion"], scores["confusion"])
    for key in ("macro_f1", "balanced_accuracy", "macro_auroc_ovr"):
        np.testing.assert_allclose(previous[key], scores[key], rtol=0, atol=1e-12)
    for area in grid.VIS:
        np.testing.assert_allclose(previous["auroc_ovr"][area], scores["auroc_ovr"][area],
                                   rtol=0, atol=1e-12)
    if encoder == "Joint":
        fields = ("macro_f1", "balanced_accuracy", "macro_auroc_ovr", "within_mouse_macro_auroc_ovr", "log_loss")
        delta = {k: variants[0][k] - previous[k] for k in fields}
        delta["auroc_ovr"] = {a: variants[0]["auroc_ovr"][a] - previous["auroc_ovr"][a] for a in grid.VIS}
        diagnostics.update(archive_matched_calls=len(ids),
                           archive_max_logit_difference=float(np.abs(replay - baseline).max()),
                           archive_scores=previous, refit_minus_archive=delta)
    return weights, dict(**entry, target_id=target_id, sources=versions,
                         source_sessions=record["source_sessions"], baseline_matched_calls=len(ids) - changed,
                         baseline_changed_calls=changed,
                         baseline_max_logit_difference=float(np.abs(refit - baseline).max()),
                         variants=variants, **diagnostics)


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
            current, record = evaluate(store, spec, units, meta, saved, condition, args.workers,
                                       args.source_results / JOINT_HEAD)
            check(weights is None or current == weights, "Source weights differ between encoders")
            weights = current
            records[encoder] = record
            inputs.add((target_collection, target_id))
            inputs.update((collections.get(aid, CROSS_COLLECTION), aid) for aid in record["sources"].values())
            print(encoder, "completed", len(record["variants"]), "fits, changed calls",
                  record["baseline_changed_calls"], "baseline max delta",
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
        protocol="Every variant is a fresh fit. The archived Joint E14 head is a replay check only. "
                 "Source-only unweighted StandardScaler, L2 newton-cg, max_iter=1000. "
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
