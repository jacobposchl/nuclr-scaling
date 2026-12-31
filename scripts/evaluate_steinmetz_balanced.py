"""Compare balanced Joint E41 calibration and Allen probes on identical held-out mice."""
import argparse
import csv
import gzip
import json
import os
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts import evaluate_steinmetz_bias as bias
from scripts.evaluate_steinmetz_all_vis import all_visual
from scripts.evaluate_steinmetz_matrix import joint_e41_plan
from scripts.evaluate_steinmetz_only import JOINT_JOB
from scripts.evaluate_steinmetz_regions import SPEC, VIS, fit, leave_mouse_out, target_data
from scripts.evaluate_steinmetz_single import DATA
from scripts.transfer_steinmetz_vis import DATA_SHA, check, load_units


REFERENCE_HASHES = {
    "summary.json": "56ed4a575918dbb28bba8130db25c0e176e58e4ab1afb06aebc1d5d7d2987e68",
    "heads-42-41.npz": "5bf58627b3c3e8ce32ca4625782cefa76de494f664d83696a5a566584d0d973f",
    "predictions-42-41.csv.gz": "7205f37dc2dc95032ff5484f5694fef3ca6acdd9cef9e8659a343e7933ffa68c",
}


def reference(root, rows, entry, target_id, digest):
    for name, expected in REFERENCE_HASHES.items():
        check(digest(root / name) == expected, f"Changed reference {name}")
    records = json.loads((root / "summary.json").read_text())["conditions"]
    saved, = [r for r in records if r["seed"] == 42 and r["epoch"] == 41]
    check(saved["checkpoint_id"] == entry["checkpoint_id"] and saved["target_id"] == target_id,
          "Unexpected reference encoder")
    with gzip.open(root / "predictions-42-41.csv.gz", "rt", newline="") as stream:
        records = sorted((r for r in csv.DictReader(stream) if r["vis_lomo"]), key=lambda r: r["id"])
    for key in ("id", "mouse", "area"):
        np.testing.assert_array_equal([r[key] for r in records], rows[key])
    return [r["vis_lomo"] for r in records], saved["scores"]["visual_lomo"]


def replay(embeddings, train, test, heads, mouse):
    """Check the original fold's training-only standardizer, then replay its frozen head."""
    prefix = f"vis_exclude_{mouse}_"
    mean, scale, classes, coef, intercept = (
        heads[prefix + k] for k in ("scaler_mean", "scaler_scale", "classes", "coef", "intercept"))
    check(tuple(classes) == VIS and coef.shape == (len(VIS), 256) and intercept.shape == (len(VIS),)
          and np.all(scale > 0), "Invalid full-embedding probe")
    fitted = StandardScaler().fit(embeddings[train].astype(np.float64))
    np.testing.assert_allclose(mean, fitted.mean_, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(scale, fitted.scale_, atol=1e-10, rtol=1e-10)
    return ((embeddings[test].astype(np.float64) - mean) / scale) @ coef.T + intercept


def compare(logits, embeddings, labels, mice, heads):
    outputs = {k: np.empty_like(logits, dtype=np.float64)
               for k in ("vector_balanced", "allen_logits", "allen_embeddings")}
    folds, fitted = {}, {}
    visits = np.zeros(len(labels), dtype=int)
    for mouse, train, test in leave_mouse_out(mice, labels, VIS):
        scales, offsets, diagnostics = bias.fit_affine(
            logits[train], labels[train], vector_scaling=True, balanced=True)
        outputs["vector_balanced"][test] = logits[test] * scales + offsets
        model = fit(logits[train], labels[train], VIS, fitted, f"allen_logits_{mouse}")
        outputs["allen_logits"][test] = model.decision_function(logits[test])
        outputs["allen_embeddings"][test] = replay(embeddings, train, test, heads, mouse)
        visits[test] += 1
        folds[mouse] = dict(train_support={a: int((labels[train] == a).sum()) for a in VIS},
                            test_support={a: int((labels[test] == a).sum()) for a in VIS},
                            allen_logits_iterations=int(model.named_steps["classifier"].n_iter_.max()),
                            offsets=offsets.tolist(), **diagnostics)
    check(np.all(visits == 1) and all(np.isfinite(x).all() for x in outputs.values()),
          "Invalid held-out predictions")
    return outputs, folds, fitted


def main():
    from src.artifacts.store import ArtifactStore, file_digest, write_json

    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--store", "--processed", "--source-results", "--reference-results"):
        parser.add_argument(flag, type=Path, required=True)
    args = parser.parse_args()
    rows, logits, original = bias.load_source(args.source_results, file_digest)
    spec = json.loads(SPEC.read_text())
    _, [(_, entry, _, collection, target_id)] = joint_e41_plan(spec)
    units = load_units(args.processed, file_digest)
    target = target_data(ArtifactStore(args.store), entry, spec, units, "42-41")
    embeddings, ids, mice, labels, _ = all_visual(target)
    for key, values in (("id", ids), ("mouse", mice), ("area", labels),
                        ("session", [units[i]["session"] for i in ids])):
        np.testing.assert_array_equal(values, rows[key])

    calls, full = reference(args.reference_results, rows, entry, target_id, file_digest)
    with np.load(args.reference_results / "heads-42-41.npz", allow_pickle=False) as heads:
        outputs, folds, fitted = compare(logits, embeddings, labels, mice, heads)
    methods, predictions = {}, {}
    for method, values in dict(frozen=logits, **outputs).items():
        result, predicted = bias.scores(values, labels, mice)
        methods[method] = result
        predictions[method] = predicted
        predictions[method + "_logits"] = values
        print(method, result["macro_f1"], result["macro_auroc_ovr"], result["log_loss"],
              result["within_mouse_macro_auroc_ovr"], flush=True)
    np.testing.assert_array_equal(predictions["allen_embeddings"], calls)
    for method, prior in (("frozen", original), ("allen_embeddings", full)):
        np.testing.assert_array_equal(methods[method]["confusion"], prior["confusion"])
        np.testing.assert_allclose(methods[method]["macro_f1"], prior["macro_f1"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(methods["frozen"]["macro_auroc_ovr"], original["macro_auroc_ovr"],
                               rtol=0, atol=1e-12)
    output = Path(os.environ["EDEN_OUTPUT_DIR"])
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "summary.json", dict(
        **entry, target_id=target_id, classes=VIS, cohort_sha256=bias.ALL_SHA,
        source_job=bias.SOURCE_JOB, source_hashes=bias.SOURCE_HASHES, source_probe="Joint_Pooled",
        reference_job=JOINT_JOB, reference_hashes=REFERENCE_HASHES, matched_full_calls=len(calls),
        protocol="Leave one mouse out. Training weights n/(5 * class count). Diagonal scales and "
                 "sum-zero offsets on frozen logits, no penalty. Balanced Allen logistic probes "
                 "with training-fold standardization and C=1 on five logits or 256 embeddings. "
                 "Replay archived 256D probes. Scores pool unweighted held-out neurons. Within-mouse "
                 "AUROC averages valid classes per mouse, then valid mice equally.",
        methods=methods, folds=folds))
    np.savez_compressed(output / "predictions.npz", **rows, classes=VIS, **predictions, **fitted,
                        fold_mice=list(folds), scales=[f["scales"] for f in folds.values()],
                        offsets=[f["offsets"] for f in folds.values()])
    inputs = [dict(collectionId=DATA, versionId=DATA_SHA), dict(collectionId=collection, versionId=target_id)]
    artifacts = [dict(path=p, kind=k, versionId=file_digest(output / p), seed=42, epoch=41, step=149978)
                 for p, k in (("summary.json", "metrics"), ("predictions.npz", "predictions"))]
    write_json(output / "eden-artifacts.json", dict(inputs=inputs, outputs=artifacts))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
