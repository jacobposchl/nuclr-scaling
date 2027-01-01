"""Sweep single-source and mouse-held-out VIS5 probes on frozen Joint E41 embeddings."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts import evaluate_steinmetz_grid as grid
from scripts.evaluate_steinmetz_regions import VIS, leave_mouse_out
from scripts.transfer_steinmetz_vis import check


def mouse_folds(rows):
    labels, sessions = rows["area"], rows["session"]
    splits = leave_mouse_out(rows["mouse"], labels, VIS)
    folds = {}
    visits = np.zeros(len(labels), dtype=int)
    for mouse, train, test in splits:
        check(not set(sessions[train]) & set(sessions[test]), "Session crosses mouse folds")
        visits[test] += 1
        folds[mouse] = dict(train_counts=[int((labels[train] == a).sum()) for a in VIS],
                            test_counts=[int((labels[test] == a).sum()) for a in VIS],
                            test_sessions=len(set(sessions[test])))
    check(np.all(visits == 1), "Missing or duplicated held-out rows")
    return splits, folds


def prepare(parts, query):
    """Scale the pooled training rows once, independently of C and weighting."""
    features = np.concatenate([x for x, _ in parts], dtype=np.float64)
    labels = np.concatenate([y for _, y in parts])
    cells = []
    for i, (x, y) in enumerate(parts):
        check(len(x) == len(y) and set(y) == set(VIS), "Missing or unknown dataset/area cell")
        cells.append(i * len(VIS) + np.searchsorted(VIS, y))
    weights = None
    if len(parts) > 1:
        check(len(parts) in (3, 4), "Expected Joint or All training data")
        index = np.concatenate(cells)
        mass = len(labels) / (len(parts) * len(VIS))
        # Match each archived grid's order of operations exactly.
        counts = np.bincount(index)[index]
        weights = len(labels) / (15 * counts) if len(parts) == 3 else mass / counts
        np.testing.assert_allclose(np.bincount(index, weights=weights), mass)
    scaler = StandardScaler()
    train = scaler.fit_transform(features)
    check(scaler.n_samples_seen_ == len(labels), "Wrong scaling partition")
    return train, labels, scaler.transform(query.astype(np.float64)), weights


def solve(train, labels, query, weights, c, mode):
    balanced = mode == "pooled"
    check(balanced or (mode == "equal_dataset_class" and weights is not None), "Wrong weighting")
    model = LogisticRegression(C=c, solver="newton-cg", max_iter=1000,
                               class_weight="balanced" if balanced else None)
    model.fit(train, labels, sample_weight=None if balanced else weights)
    iterations = int(model.n_iter_.max())
    check(tuple(model.classes_) == VIS and iterations < model.max_iter, f"Failed fit at {c}, {mode}")
    logits = model.decision_function(query)
    check(np.isfinite(logits).all(), "Nonfinite test logits")
    np.testing.assert_array_equal(np.asarray(VIS)[logits.argmax(1)], model.predict(query))
    return logits, iterations


def fit_source(source, batches, target, truth, splits, pool, *, cs=grid.CS):
    """Submit independent fits across folds and C, sharing one scaler per training partition."""
    if source in grid.SINGLES:
        external = (source,)
        splits = [(None, None, slice(None))]
    else:
        check(source in ("Steinmetz", "All"), "Unknown probe source")
        external = grid.SINGLES if source == "All" else ()
    settings = grid.GRID if source == "All" else [(c, "pooled") for c in cs]
    pending = []
    for mouse, train, test in splits:
        parts = [batches[s][:2] for s in external]
        if mouse is not None:
            parts.append((target[train], truth[train]))
        data = prepare(parts, target[test])
        pending.append((test, [pool.submit(solve, *data, c, mode) for c, mode in settings]))

    for i, (c, mode) in enumerate(settings):
        logits = np.full((len(target), len(VIS)), np.nan)
        iterations = []
        for test, fits in pending:
            values, n_iter = fits[i].result()
            logits[test] = values
            iterations.append(n_iter)
        check(np.isfinite(logits).all(), "Incomplete test predictions")
        yield c, mode, logits, iterations


def evaluate(batches, target, rows, saved, probes, workers):
    splits, folds = mouse_folds(rows)
    truth, mice = rows["area"], rows["mouse"]
    baselines, variants = {}, []
    with threadpool_limits(limits=1), warnings.catch_warnings(), ThreadPoolExecutor(workers) as pool:
        warnings.simplefilter("error", ConvergenceWarning)
        for source in (*grid.SINGLES, "Steinmetz", "All"):
            for c, mode, logits, iterations in fit_source(source, batches, target, truth, splits, pool):
                metrics, calls = grid.bias.scores(logits, truth, mice)
                if source in grid.SINGLES and c == 1:
                    key = "Joint_" + source
                    prior = saved[key + "_logits"]
                    np.testing.assert_array_equal(calls, saved[key])
                    np.testing.assert_allclose(logits, prior, rtol=1e-7, atol=1e-7)
                    for score in ("confusion", "macro_f1", "macro_auroc_ovr", "balanced_accuracy"):
                        np.testing.assert_allclose(metrics[score], probes[source]["scores"][score],
                                                   rtol=0, atol=1e-12)
                    baselines[source] = dict(matched_calls=len(calls),
                                             max_logit_difference=float(np.abs(logits - prior).max()))
                by_mouse = metrics.pop("per_mouse")
                metrics.pop("classes")
                metrics.pop("mice")
                variants.append(dict(source=source, C=c, weighting=mode, iterations=iterations,
                                     mouse_aurocs=[by_mouse[m]["macro_auroc_ovr"] for m in folds],
                                     **metrics))
            print(source, "complete", flush=True)
    n_fits = sum(len(v["iterations"]) for v in variants)
    check(len(variants) == 48 and n_fits == 240 and set(baselines) == set(grid.SINGLES),
          "Incomplete VIS5 sweep")
    return dict(variants=variants, folds=folds, n_fits=n_fits, baselines=baselines)


def verify_order(target, rows, native_ids, workers):
    """Vary only the row order, then align each mouse's held-out logits to the checked IDs."""
    np.testing.assert_array_equal(np.sort(native_ids), rows["id"])
    comparisons, previous = {}, {}
    fields = ("confusion", "macro_f1", "macro_auroc_ovr", "within_mouse_macro_auroc_ovr")
    with threadpool_limits(limits=1), warnings.catch_warnings(), ThreadPoolExecutor(workers) as pool:
        warnings.simplefilter("error", ConvergenceWarning)
        for name, ids in (("native", native_ids), ("sorted", rows["id"])):
            index = np.searchsorted(rows["id"], ids)
            current = {k: values[index] for k, values in rows.items()}
            splits, _ = mouse_folds(current)
            check(len(splits) == 9, "Expected nine held-out mice")
            fits = fit_source("Steinmetz", {}, target[index], current["area"], splits, pool, cs=(1.0, 0.03))
            for c, _, logits, iterations in fits:
                scores, calls = grid.bias.scores(logits[np.argsort(index)], rows["area"], rows["mouse"])
                pair = comparisons.setdefault(c, dict(C=c))
                pair[name] = dict(iterations=iterations, **{k: scores[k] for k in fields})
                if name == "native":
                    previous[c] = calls
                    if c == 1:
                        pair[name]["calls_sha256"] = hashlib.sha256(("\n".join(calls) + "\n").encode()).hexdigest()
                else:
                    pair["changed_calls"] = int(np.count_nonzero(calls != previous[c]))
    return list(comparisons.values())


def main():
    from src.artifacts.store import ArtifactStore, file_digest

    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--store", "--processed", "--source-results"):
        parser.add_argument(flag, type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=8)
    parser.add_argument("--verify-steinmetz-order", action="store_true",
                        help="Compare native and ID-sorted Steinmetz-only holdouts at C=1 and C=0.03")
    args = parser.parse_args()

    rows, _, _ = grid.bias.load_source(args.source_results, file_digest)
    reference = json.loads((args.source_results / "summary.json").read_text())
    spec = json.loads(grid.SPEC.read_text())
    sources, [(_, entry, _, target_collection, target_id)] = grid.joint_e41_plan(spec)
    source_collection, source_id = sources["Joint", "VB"]
    versions = {s: sources["Joint", s][1] for s in grid.SINGLES}
    joint = reference["conditions"]["Joint"]
    check(joint["checkpoint_id"] == entry["checkpoint_id"] and joint["sources"] == versions
          and joint["target_id"] == target_id and reference["source_split_sha256"] == file_digest(grid.SPLIT)
          and reference["probe"] == dict(scaler="source-only StandardScaler", class_weight="balanced",
                                         C=1, penalty="l2", solver="newton-cg", max_iter=1000),
          "E41 inputs or classifier differ from reference")

    store = ArtifactStore(args.store)
    units = grid.load_units(args.processed, file_digest)
    data = grid.target_data(store, entry, spec, units, "42-41")
    target, ids, mice, truth, _ = grid.all_visual(data)
    for key, values in (("id", ids), ("mouse", mice), ("area", truth),
                        ("session", [units[i]["session"] for i in ids])):
        np.testing.assert_array_equal(values, rows[key])
    inputs = [dict(collectionId=grid.DATA, versionId=grid.DATA_SHA),
              dict(collectionId=target_collection, versionId=target_id)]
    if args.verify_steinmetz_order:
        native_ids = data[1][np.isin(data[3], VIS)]
        comparisons = verify_order(target, rows, native_ids, args.workers)
        summary = dict(**entry, target_id=target_id, classes=VIS, cohort_sha256=grid.bias.ALL_SHA,
                       source_job=grid.bias.SOURCE_JOB, source_hashes=grid.bias.SOURCE_HASHES,
                       workers=args.workers, n=len(ids), comparisons=comparisons)
        return write_results(summary, inputs)

    cohorts = reference["training_cohorts"]
    batches = grid.source_batches(store, entry, versions, cohorts, joint=True)
    with np.load(args.source_results / "predictions.npz", allow_pickle=False) as saved:
        results = evaluate(batches, target, rows, saved, joint["probes"], args.workers)

    summary = dict(
        **entry, target_id=target_id, source_id=source_id, classes=VIS, cohort_sha256=grid.bias.ALL_SHA,
        source_job=grid.bias.SOURCE_JOB, source_hashes=grid.bias.SOURCE_HASHES,
        source_split_sha256=reference["source_split_sha256"], training_cohorts=cohorts,
        sessions=reference["sessions"], workers=args.workers, **results,
        protocol="VB, VC and IBL each fit once per C. Steinmetz holds one mouse out at a time. "
                 "All adds VB, VC and IBL to each Steinmetz training fold. Unweighted training-only "
                 "StandardScaler, L2 multinomial newton-cg, max_iter=1000. Pooled balances areas. "
                 "Equal dataset/class gives each of 20 training cells mass n_train/20. Confusions "
                 "have true rows and predicted columns. AUROC uses softmax log-odds. Within-mouse "
                 "AUROC averages valid areas then eligible mice equally. Mouse AUROCs and fold "
                 "iterations follow sorted mouse order. Fold counts describe Steinmetz alone.")
    inputs.append(dict(collectionId=source_collection, versionId=source_id))
    write_results(summary, inputs)


def write_results(summary, inputs):
    from src.artifacts.store import file_digest, write_json

    output = Path(os.environ["EDEN_OUTPUT_DIR"])
    output.mkdir(parents=True, exist_ok=True)
    path = output / "summary.json"
    path.write_text(json.dumps(summary, allow_nan=False, separators=(",", ":")) + "\n")
    outputs = [dict(path=path.name, kind="metrics", versionId=file_digest(path), seed=42, epoch=41, step=149978)]
    write_json(output / "eden-artifacts.json", dict(inputs=inputs, outputs=outputs))


if __name__ == "__main__":
    main()
