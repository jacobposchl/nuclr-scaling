"""Zero-shot VIS5 probe grid on the final seed-42 Joint NuCLR encoder."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts import evaluate_steinmetz_bias as bias
from scripts.evaluate_steinmetz_all_vis import all_visual
from scripts.evaluate_steinmetz_matrix import SINGLES, joint_e41_plan, source_batches
from scripts.evaluate_steinmetz_regions import SPEC, VIS, target_data
from scripts.evaluate_steinmetz_single import DATA
from scripts.steinmetz_source_probe import SPLIT
from scripts.transfer_steinmetz_vis import DATA_SHA, check, load_units


CS = (1.0, 0.1, 0.03, 0.01, 0.003, 0.001, 0.0003, 0.0001)
GRID = tuple((c, mode) for c in CS for mode in ("pooled", "equal_dataset_class"))


def training_weights(datasets, labels):
    """The second weighting gives each of the 15 source cells equal total loss mass."""
    n = len(labels)
    counts = np.array([[np.sum((datasets == d) & (labels == a)) for a in VIS] for d in SINGLES])
    check(counts.sum() == n and counts.min() > 0, "Unknown or empty dataset/area cell")
    pooled = n / (len(VIS) * counts.sum(axis=0))
    equal = n / (counts.size * counts)
    weights = np.empty(n, dtype=np.float64)
    for d, row in zip(SINGLES, equal, strict=True):
        selected = datasets == d
        weights[selected] = row[np.searchsorted(VIS, labels[selected])]
    np.testing.assert_allclose(weights.sum(), n)
    return weights, dict(datasets=SINGLES, counts=counts.tolist(), pooled=pooled.tolist(),
                         equal_dataset_class=equal.tolist())


def fit_grid(features, labels, datasets, query, workers):
    """No target labels enter these fits. Both arms share the same unweighted scaler."""
    weights, evidence = training_weights(datasets, labels)
    scaler = StandardScaler()
    train = scaler.fit_transform(features.astype(np.float64))
    test = scaler.transform(query.astype(np.float64))
    check(scaler.n_samples_seen_ == len(labels), "Wrong training partition")

    def solve(pair):
        c, mode = pair
        pooled = mode == "pooled"
        model = LogisticRegression(C=c, solver="newton-cg", max_iter=1000,
                                   class_weight="balanced" if pooled else None)
        model.fit(train, labels, sample_weight=None if pooled else weights)
        check(tuple(model.classes_) == VIS and model.n_iter_.max() < model.max_iter,
              f"Failed probe for {pair}")
        logits = model.decision_function(test)
        check(np.isfinite(logits).all(), f"Nonfinite predictions for {pair}")
        np.testing.assert_array_equal(np.asarray(VIS)[logits.argmax(1)], model.predict(test))
        return model.coef_, model.intercept_, logits, int(model.n_iter_.max())

    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            fits = list(pool.map(solve, GRID))
    return scaler, evidence, fits


def main():
    from src.artifacts.store import ArtifactStore, file_digest, write_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--processed", type=Path, required=True)
    parser.add_argument("--source-results", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=8)
    args = parser.parse_args()
    rows, prior_logits, prior = bias.load_source(args.source_results, file_digest)
    reference = json.loads((args.source_results / "summary.json").read_text())
    spec = json.loads(SPEC.read_text())
    grid, [(_, entry, _, target_collection, target_id)] = joint_e41_plan(spec)
    source_collection, source_id = grid["Joint", "VB"]
    versions = {s: grid["Joint", s][1] for s in SINGLES}
    saved = reference["conditions"]["Joint"]
    check(saved["checkpoint_id"] == entry["checkpoint_id"] and saved["sources"] == versions
          and saved["target_id"] == target_id and reference["source_split_sha256"] == file_digest(SPLIT),
          "E41 source, target or split differs from the reference")

    store = ArtifactStore(args.store)
    units = load_units(args.processed, file_digest)
    query, ids, mice, truth, _ = all_visual(target_data(store, entry, spec, units, "42-41"))
    for key, values in (("id", ids), ("mouse", mice), ("area", truth),
                        ("session", [units[i]["session"] for i in ids])):
        np.testing.assert_array_equal(values, rows[key])
    cohorts = reference["training_cohorts"]
    batches = source_batches(store, entry, versions, cohorts, joint=True)
    features = np.concatenate([batches[s][0] for s in SINGLES])
    labels = np.concatenate([batches[s][1] for s in SINGLES])
    datasets = np.concatenate([np.repeat(s, len(batches[s][1])) for s in SINGLES])
    scaler, weights, fits = fit_grid(features, labels, datasets, query, args.workers)
    check(GRID[0] == (1.0, "pooled") and len(fits) == 16, "Unexpected grid")
    original = fits[0][2]
    np.testing.assert_array_equal(original.argmax(1), prior_logits.argmax(1))
    np.testing.assert_allclose(original, prior_logits, rtol=1e-7, atol=1e-7)

    variants, calls = [], []
    for (c, mode), (_, _, logits, iterations) in zip(GRID, fits, strict=True):
        result, predicted = bias.scores(logits, truth, mice)
        calls.append(predicted)
        # Counts are common to every variant. Retain each mouse's valid-area mean for verification.
        result["per_mouse"] = {m: v["macro_auroc_ovr"] for m, v in result.pop("per_mouse").items()}
        result.pop("mice")
        variants.append(dict(C=c, weighting=mode, iterations=iterations, **result))
        print(c, mode, result["macro_f1"], result["macro_auroc_ovr"], flush=True)
    np.testing.assert_array_equal(variants[0]["confusion"], prior["confusion"])
    for key in ("macro_f1", "balanced_accuracy", "macro_auroc_ovr"):
        np.testing.assert_allclose(variants[0][key], prior[key], rtol=0, atol=1e-12)

    output = Path(os.environ["EDEN_OUTPUT_DIR"])
    output.mkdir(parents=True, exist_ok=True)
    mouse_counts = {str(m): int((mice == m).sum()) for m in np.unique(mice)}
    summary = dict(
        **entry, target_id=target_id, source_id=source_id, classes=VIS, cohort_sha256=bias.ALL_SHA,
        source_job=bias.SOURCE_JOB, source_hashes=bias.SOURCE_HASHES, source_probe="Joint_Pooled",
        source_split_sha256=reference["source_split_sha256"], training_cohorts=cohorts,
        n_train=len(labels), weights=weights, test_mice=mouse_counts, sessions=reference["sessions"],
        workers=args.workers, baseline_matched_calls=len(truth),
        baseline_max_logit_difference=float(np.abs(original - prior_logits).max()),
        protocol="Train on VB, VC and IBL. Unweighted source-only StandardScaler. L2 multinomial "
                 "logistic regression, newton-cg, max_iter=1000. Pooled weights balance classes. "
                 "Equal dataset/class weights balance all 15 cells. No Steinmetz fitting or selection. "
                 "per_mouse is the mean AUROC over valid classes (null for single-class mice).",
        variants=variants)
    (output / "summary.json").write_text(json.dumps(summary, allow_nan=False, separators=(",", ":")) + "\n")
    index = dict(classes=VIS, C=[c for c, _ in GRID], weighting=[mode for _, mode in GRID])
    np.savez_compressed(output / "predictions.npz", **index, **rows, calls=calls, logits=[f[2] for f in fits])
    np.savez_compressed(output / "heads.npz", **index, scaler_mean=scaler.mean_, scaler_scale=scaler.scale_,
                        coef=[f[0] for f in fits], intercept=[f[1] for f in fits])
    inputs = [dict(collectionId=DATA, versionId=DATA_SHA), dict(collectionId=target_collection, versionId=target_id),
              dict(collectionId=source_collection, versionId=source_id)]
    outputs = [dict(path=p, kind=k, versionId=file_digest(output / p), seed=42, epoch=41, step=149978)
               for p, k in (("summary.json", "metrics"), ("heads.npz", "heads"), ("predictions.npz", "predictions"))]
    write_json(output / "eden-artifacts.json", dict(inputs=inputs, outputs=outputs))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
