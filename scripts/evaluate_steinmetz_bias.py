"""Calibrate the frozen Joint E41 pooled VIS5 probe with offsets or diagonal vector scaling."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from scripts.evaluate_steinmetz_all_vis import ALL_SHA, visual_auroc
from scripts.evaluate_steinmetz_regions import VIS, assignment_hash, leave_mouse_out, report
from scripts.transfer_steinmetz_vis import check


SOURCE_JOB = "d337a45f554a4158b6a028e3d22700d2"
SOURCE_HASHES = {
    "predictions.npz": "a47eeef524892fffc4d92a56bfc247f252f62461981b96d3a54595472667f766",
    "summary.json": "b5992fe508f3199a2392e26839245e9c8ed0104d6c51e67af84df8bacc2e4495",
}


def load_source(root, digest):
    for name, expected in SOURCE_HASHES.items():
        check(digest(root / name) == expected, f"Changed source {name}")
    meta = json.loads((root / "summary.json").read_text())
    entry = meta["conditions"]["Joint"]
    probe = entry["probes"]["Pooled"]
    check((entry["seed"], entry["epoch"], entry["step"]) == (42, 41, 149978)
          and entry["run_id"] == "gy8rikh7" and probe["datasets"] == ["VB", "VC", "IBL"]
          and probe["n_train"] == 30955 and not probe["archived"]
          and meta["probe"]["class_weight"] == "balanced"
          and meta["probe"]["scaler"] == "source-only StandardScaler"
          and meta["probe"]["C"] == 1 and tuple(meta["classes"]) == VIS,
          "Unexpected Joint E41 pooled probe")
    with np.load(root / "predictions.npz", allow_pickle=False) as data:
        check(tuple(data["classes"]) == VIS, "Changed class order")
        rows = {key: data[key] for key in ("id", "mouse", "session", "area")}
        logits = data["Joint_Pooled_logits"].astype(np.float64)
        check(logits.shape == (4746, len(VIS)) and np.isfinite(logits).all(), "Invalid source logits")
        np.testing.assert_array_equal(np.asarray(VIS)[logits.argmax(1)], data["Joint_Pooled"])
    check(len(set(rows["id"])) == 4746 and len(set(rows["mouse"])) == 9
          and len(set(rows["session"])) == meta["sessions"] == 23
          and all(v.shape == (4746,) for v in rows.values())
          and assignment_hash(zip(rows["id"], rows["mouse"], rows["area"], strict=True))
          == meta["cohort_sha256"] == ALL_SHA, "Changed Steinmetz cohort")
    return rows, logits, probe["scores"]


def fit_affine(logits, labels, *, vector_scaling, balanced=False):
    """Fit four free intercept contrasts and, optionally, five unconstrained diagonal scales."""
    counts = np.array([(labels == area).sum() for area in VIS])
    check(counts.sum() == len(labels) and counts.min() > 0, "Incomplete calibration labels")
    true = np.arange(len(labels)), np.searchsorted(VIS, labels)
    # Each class contributes the same total weight, estimated solely from this training fold.
    class_weights = len(labels) / (len(VIS) * counts) if balanced else None
    weights = class_weights[true[1]] if balanced else None
    target = np.full(len(VIS), 1.0 / len(VIS)) if balanced else counts / len(labels)
    ones = np.ones(len(VIS))
    contrasts = len(VIS) - 1

    def unpack(params):
        return (params[contrasts:] if vector_scaling else ones), np.r_[params[:contrasts], 0.0]

    def scale_gradient(probs):
        errors = probs.copy()
        errors[true] -= 1
        return np.average(errors * logits, axis=0, weights=weights)

    def objective(params):
        scales, offsets = unpack(params)
        log_p = log_softmax(logits * scales + offsets, axis=1)
        probs = np.exp(log_p)
        grad = (np.average(probs, axis=0, weights=weights) - target)[:-1]
        if vector_scaling:
            grad = np.r_[grad, scale_gradient(probs)]
        return -np.average(log_p[true], weights=weights), grad

    initial = np.zeros(contrasts)
    if vector_scaling:
        initial = np.r_[initial, ones]
    result = minimize(objective, initial, jac=True, method="L-BFGS-B",
                      options=dict(gtol=1e-10, ftol=1e-15 if vector_scaling else 1e-14,
                                   maxls=50, maxiter=500))
    scales, offsets = unpack(result.x)
    offsets -= offsets.mean()
    probs = softmax(logits * scales + offsets, axis=1)
    residual = np.max(np.abs(np.average(probs, axis=0, weights=weights) - target))
    check(result.success and np.isfinite(result.fun) and np.isfinite(result.x).all()
          and abs(offsets.sum()) < 1e-10 and residual < 1e-7,
          f"Calibration failed: {result.message}, marginal error {residual}")
    diagnostics = dict(iterations=int(result.nit), max_marginal_error=float(residual))
    if balanced:
        diagnostics["class_weights"] = class_weights.tolist()
    if vector_scaling:
        error = float(np.max(np.abs(scale_gradient(probs))))
        check(error < 1e-6, f"Scale gradient too large: {error}")
        diagnostics.update(scales=scales.tolist(), max_scale_gradient=error)
    return scales, offsets, diagnostics


def fit_offsets(logits, labels):
    _, offsets, diagnostics = fit_affine(logits, labels, vector_scaling=False)
    return offsets, diagnostics


def calibrate(logits, labels, mice, *, vector_scaling=False):
    adjusted = np.empty_like(logits, dtype=np.float64)
    visits = np.zeros(len(labels), dtype=int)
    folds = {}
    for mouse, train, test in leave_mouse_out(mice, labels, VIS):
        scales, offsets, diagnostics = fit_affine(logits[train], labels[train], vector_scaling=vector_scaling)
        adjusted[test] = logits[test] * scales + offsets
        visits[test] += 1
        folds[str(mouse)] = dict(
            train_support={a: int((labels[train] == a).sum()) for a in VIS},
            test_support={a: int((labels[test] == a).sum()) for a in VIS},
            offsets=offsets.tolist(), **diagnostics)
    check(np.all(visits == 1) and np.isfinite(adjusted).all(), "Invalid held-out predictions")
    return adjusted, folds


def scores(logits, labels, mice):
    calls = np.asarray(VIS)[logits.argmax(axis=1)]
    metrics = report(labels, calls, VIS, mice)
    metrics.update(visual_auroc(labels, logits))
    log_p = log_softmax(logits, axis=1)
    metrics["log_loss"] = float(-log_p[np.arange(len(labels)), np.searchsorted(VIS, labels)].mean())
    # Pooled rankings compare neurons calibrated by different folds. Also rank within mouse.
    mouse_scores = []
    for mouse, item in metrics["per_mouse"].items():
        selected = mice == mouse
        x = logits[selected]
        by_area = {}
        for i, area in enumerate(VIS):
            y = labels[selected] == area
            odds = x[:, i] - np.logaddexp.reduce(np.delete(x, i, axis=1), axis=1)
            by_area[area] = float(roc_auc_score(y, odds)) if y.any() and not y.all() else None
        valid = [v for v in by_area.values() if v is not None]
        item.update(auroc_ovr=by_area, macro_auroc_ovr=float(np.mean(valid)) if valid else None)
        if valid:
            mouse_scores.append(item["macro_auroc_ovr"])
    check(mouse_scores, "No valid within-mouse AUROC")
    metrics.update(within_mouse_macro_auroc_ovr=float(np.mean(mouse_scores)),
                   within_mouse_auroc_n=len(mouse_scores))
    return metrics, calls


def main():
    from src.artifacts.store import file_digest, write_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-results", type=Path, required=True)
    parser.add_argument("--vector-scaling", action="store_true",
                        help="Fit a diagonal logit scale per class in addition to the offsets")
    args = parser.parse_args()
    rows, logits, original = load_source(args.source_results, file_digest)
    labels, mice = rows["area"], rows["mouse"]
    before, baseline = scores(logits, labels, mice)
    np.testing.assert_array_equal(before["confusion"], original["confusion"])
    for key in ("macro_f1", "macro_auroc_ovr"):
        np.testing.assert_allclose(before[key], original[key], atol=1e-12, rtol=0)
    adjusted, folds = calibrate(logits, labels, mice, vector_scaling=args.vector_scaling)
    after, calibrated = scores(adjusted, labels, mice)
    output = Path(os.environ["EDEN_OUTPUT_DIR"])
    output.mkdir(parents=True, exist_ok=True)
    parameters = "sum-zero class offsets"
    extra = {}
    if args.vector_scaling:
        parameters = "one unconstrained scale per logit (initialized at 1) and sum-zero class offsets"
        extra["scales"] = [f["scales"] for f in folds.values()]
    write_json(output / "summary.json", dict(
        method="vector_scaling" if args.vector_scaling else "bias_only",
        source_job=SOURCE_JOB, source_hashes=SOURCE_HASHES, source_probe="Joint_Pooled",
        cohort_sha256=ALL_SHA, classes=VIS, seed=42, epoch=41, step=149978,
        protocol=f"Fit {parameters} on the other eight mice with unweighted mean "
                 "multinomial log loss and no regularization. Pool held-out predictions. "
                 "Within-mouse AUROC omits undefined comparisons (null) and weights mice equally.",
        before=before, after=after, folds=folds))
    np.savez_compressed(output / "predictions.npz", **rows, classes=VIS, baseline=baseline,
                        calibrated=calibrated, calibrated_logits=adjusted,
                        fold_mice=list(folds), offsets=[f["offsets"] for f in folds.values()], **extra)
    outputs = [dict(path=p, kind=k, versionId=file_digest(output / p), seed=42, epoch=41, step=149978)
               for p, k in (("summary.json", "metrics"), ("predictions.npz", "predictions"))]
    write_json(output / "eden-artifacts.json", dict(inputs=[], outputs=outputs))
    for stage, result in (("before", before), ("after", after)):
        print(stage, result["macro_f1"], result["macro_auroc_ovr"], result["log_loss"],
              result["within_mouse_macro_auroc_ovr"], flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
