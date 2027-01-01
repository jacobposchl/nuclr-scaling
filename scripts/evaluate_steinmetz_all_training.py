"""Joint E41 VIS5 readout trained on VB, VC, IBL and all other Steinmetz mice."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from scripts import evaluate_steinmetz_bias as bias
from scripts.evaluate_steinmetz_all_vis import all_visual
from scripts.evaluate_steinmetz_matrix import SINGLES, joint_e41_plan, source_batches
from scripts.evaluate_steinmetz_regions import SPEC, VIS, fit, leave_mouse_out, predict, target_data
from scripts.evaluate_steinmetz_single import DATA
from scripts.steinmetz_source_probe import SPLIT
from scripts.transfer_steinmetz_vis import DATA_SHA, check, load_units


def combined_logits(source, labels, target, rows, workers):
    """Each fit pools source and eligible target rows before scaling and class balancing."""
    mice, truth, sessions = rows["mouse"], rows["area"], rows["session"]
    splits = leave_mouse_out(mice, truth, VIS)

    def solve(fold):
        mouse, train, test = fold
        check(not set(sessions[train]) & set(sessions[test]), "Session crosses mouse folds")
        x = np.concatenate((source, target[train]))
        y = np.concatenate((labels, truth[train]))
        head = {}
        model = fit(x, y, VIS, head, "all")
        classifier = model.named_steps["classifier"]
        logits = model.decision_function(target[test].astype(np.float64))
        check(np.isfinite(logits).all(), f"Nonfinite predictions for {mouse}")
        np.testing.assert_array_equal(np.asarray(VIS)[logits.argmax(1)], predict(model, target[test]))
        info = dict(n_train=len(y), n_steinmetz_train=int(train.sum()), n_test=int(test.sum()),
                    test_sessions=len(set(sessions[test])), iterations=int(classifier.n_iter_.max()),
                    train_counts=[int((y == c).sum()) for c in VIS],
                    test_counts=[int((truth[test] == c).sum()) for c in VIS])
        return mouse, test, logits, info, head

    logits = np.empty((len(target), len(VIS)), dtype=np.float64)
    counts = np.zeros(len(target), dtype=int)
    folds, heads = {}, {}
    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=workers) as pool:
        for mouse, test, scores, info, head in pool.map(solve, splits):
            counts[test] += 1
            logits[test] = scores
            folds[mouse] = info
            for name, array in head.items():
                heads.setdefault(name, []).append(array)
            print(mouse, info["n_train"], info["n_test"], info["iterations"], flush=True)
    check(np.all(counts == 1), "Incomplete or repeated held-out predictions")
    return logits, folds, heads


def main():
    from src.artifacts.store import ArtifactStore, file_digest, write_json

    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--store", "--processed", "--source-results"):
        parser.add_argument(flag, type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 10), default=5)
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
          "Source, target or split differs from E41 reference")

    store = ArtifactStore(args.store)
    units = load_units(args.processed, file_digest)
    target, ids, mice, truth, _ = all_visual(target_data(store, entry, spec, units, "42-41"))
    for key, values in (("id", ids), ("mouse", mice), ("area", truth),
                        ("session", [units[i]["session"] for i in ids])):
        np.testing.assert_array_equal(values, rows[key])
    baseline, _ = bias.scores(prior_logits, truth, mice)
    np.testing.assert_array_equal(baseline["confusion"], prior["confusion"])
    for key in ("macro_f1", "macro_auroc_ovr"):
        np.testing.assert_allclose(baseline[key], prior[key], rtol=0, atol=1e-12)

    cohorts = reference["training_cohorts"]
    batches = source_batches(store, entry, versions, cohorts, joint=True)
    source = np.concatenate([batches[s][0] for s in SINGLES])
    labels = np.concatenate([batches[s][1] for s in SINGLES])
    check(len(labels) == saved["probes"]["Pooled"]["n_train"], "Wrong source training size")
    logits, folds, heads = combined_logits(source, labels, target, rows, args.workers)
    metrics, calls = bias.scores(logits, truth, mice)
    summary = dict(
        **entry, classes=VIS, target_id=target_id, source_id=source_id, cohort_sha256=bias.ALL_SHA,
        source_job=bias.SOURCE_JOB, source_hashes=bias.SOURCE_HASHES,
        source_split_sha256=reference["source_split_sha256"], training_cohorts=cohorts,
        n_source=len(labels), sessions=reference["sessions"], workers=args.workers, folds=folds,
        verified_source_only={k: baseline[k] for k in ("macro_f1", "macro_auroc_ovr")},
        protocol="Leave one Steinmetz mouse out. Combine VB, VC, IBL pretraining rows with all other "
                 "Steinmetz mice. Fit an unweighted StandardScaler on each combined training fold, then "
                 "class-balanced L2 multinomial logistic regression (C=1, newton-cg, max_iter=1000). "
                 "Pool held-out neurons once each. Macro AUROC averages five OvR softmax log-odds AUCs.",
        scores=metrics)
    out = Path(os.environ["EDEN_OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "summary.json", summary)
    np.savez_compressed(out / "predictions.npz", **rows, classes=VIS, logits=logits, calls=calls)
    np.savez_compressed(out / "heads.npz", fold_mice=list(folds), **heads)
    inputs = [dict(collectionId=DATA, versionId=DATA_SHA), dict(collectionId=target_collection, versionId=target_id),
              dict(collectionId=source_collection, versionId=source_id)]
    outputs = [dict(path=p, kind=k, versionId=file_digest(out / p), seed=42, epoch=41, step=149978)
               for p, k in (("summary.json", "metrics"), ("heads.npz", "heads"), ("predictions.npz", "predictions"))]
    write_json(out / "eden-artifacts.json", dict(inputs=inputs, outputs=outputs))
    print("All", metrics["n"], metrics["macro_f1"], metrics["macro_auroc_ovr"], flush=True)


if __name__ == "__main__":
    main()
