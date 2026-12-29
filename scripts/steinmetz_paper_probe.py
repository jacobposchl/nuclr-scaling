"""Steinmetz inductive subject 1 probe from NuCLR v0.1.0, eval_scripts/multi_split_eval.py."""

import csv
import gzip
import platform

import numpy as np
import scipy
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from scripts.evaluate_steinmetz_regions import FOUR, assignment_hash, report
from scripts.transfer_steinmetz_vis import check


# Validation mice from the four train_cv folds in inductive_zs_subject1.pkl.
VALIDATION_MICE = (("lederberg", "moniz"), ("muller", "radnitz"),
                   ("richards", "tatum"), ("theiler",))
# assignment_hash on (id, subject_id, brain_area, label, split, cv_fold), test = -1.
CV_SHA256 = "cc215f60839bd1d66dc07711c1f034b453abb51146560f85dde77e1e2641aef5"


def ordered_data(data):
    """Match the original collector's lexicographic raw ID order before drawing duplicates."""
    order = np.argsort(data[1])
    x, ids, mice, areas, labels, split = (column[order] for column in data)
    check(len(np.unique(ids)) == len(ids), "Duplicate unit IDs")
    check(x.dtype == np.float32 and x.ndim == 2 and np.isfinite(x).all(), "Expected finite float32 means")
    folds = np.full(len(ids), -1, dtype=int)
    for fold, group in enumerate(VALIDATION_MICE):
        folds[np.isin(mice, group)] = fold
    check(np.array_equal(folds == -1, split == "test"), "Unexpected held-out mice")
    rows = zip(ids, mice, areas, labels, split, folds.astype(str), strict=True)
    check(assignment_hash(rows) == CV_SHA256, "Published CV assignment mismatch")
    return x, ids, mice, areas, labels, split, folds


def resample_indices(y):
    """Match imbalanced-learn 0.13.0 RandomOverSampler(auto, random_state=42) without imblearn."""
    classes, counts = np.unique(y, return_counts=True)
    check(tuple(classes) == FOUR, "Missing training class")
    # Reset the legacy NumPy RNG on every fit. Keep originals first, then sorted class blocks.
    rng = np.random.RandomState(42)
    parts = [np.arange(len(y))]
    for label, deficit in zip(classes, counts.max() - counts, strict=True):
        if deficit:
            parts.append(rng.choice(np.flatnonzero(y == label), size=deficit, replace=True))
    return np.concatenate(parts)


def _fit(x, labels, train, query, heads, key):
    rows = np.flatnonzero(train)[resample_indices(labels[train])]
    scaler = StandardScaler()
    head = LogisticRegression(C=1.0, class_weight=None, solver="newton-cg", max_iter=1000, tol=1e-4)
    head.fit(scaler.fit_transform(x[rows]), labels[rows])
    for name, values in dict(rows=rows, scaler_mean=scaler.mean_, scaler_scale=scaler.scale_,
                             classes=head.classes_, coef=head.coef_, intercept=head.intercept_).items():
        heads[f"{key}_{name}"] = values
    return head.predict(scaler.transform(x[query]))


def evaluate_epochs(datasets, output):
    """Select on pooled validation predictions, then score the selected and fixed E424 probes."""
    epochs = [entry["epoch"] for entry, _ in datasets]
    check(epochs == sorted(set(epochs)) and 424 in epochs, "Expected increasing epochs including E424")
    cv, heads, predictions = [], {}, {}
    for entry, data in datasets:
        epoch = entry["epoch"]
        x, ids, mice, areas, labels, split, folds = ordered_data(data)
        train = folds >= 0
        calls = np.full(len(ids), "", dtype="<U3")
        for fold in range(len(VALIDATION_MICE)):
            val = folds == fold
            calls[val] = _fit(x, labels, train & ~val, val, heads, f"e{epoch}_cv{fold}")
        scores = report(labels[train], calls[train], FOUR, mice[train])
        cv.append(dict(**entry, scores=scores))
        predictions[epoch] = calls
        print(f"E{epoch} pooled validation macro F1: {scores['macro_f1']:.6f}", flush=True)

    # The first maximum wins ties because the published loader processes epochs in order.
    winner = max(cv, key=lambda row: row["scores"]["macro_f1"])["epoch"]
    held_out = {}
    with gzip.open(output / "predictions.csv.gz", "wt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("epoch", "id", "mouse", "area", "label", "split", "cv_fold", "prediction"))
        for entry, data in datasets:
            epoch = entry["epoch"]
            x, ids, mice, areas, labels, split, folds = ordered_data(data)
            test = folds == -1
            calls = predictions[epoch]
            calls[test] = _fit(x, labels, ~test, test, heads, f"e{epoch}_test")
            if epoch in (winner, 424):
                held_out[epoch] = report(labels[test], calls[test], FOUR, mice[test])
            for row in zip(ids, mice, areas, labels, split, folds, calls, strict=True):
                writer.writerow((epoch, *row))
    np.savez_compressed(output / "heads.npz", **heads)
    return dict(cv=cv, winning_epoch=winner, scores=held_out[winner], e424_scores=held_out[424],
                cv_assignment_sha256=CV_SHA256, validation_mice=[list(g) for g in VALIDATION_MICE],
                probe=dict(sampler="NumPy equivalent of RandomOverSampler", random_state=42,
                           scaler="StandardScaler on resampled training units", class_weight=None,
                           C=1.0, solver="newton-cg", max_iter=1000, tol=1e-4, input_dtype="float32"),
                versions=dict(python=platform.python_version(), numpy=np.__version__,
                              scipy=scipy.__version__, sklearn=sklearn.__version__))
