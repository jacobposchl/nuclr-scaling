"""Tests for the matched balanced Joint E41 comparisons."""
import csv
import gzip
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import softmax
from sklearn.preprocessing import StandardScaler

from scripts import evaluate_steinmetz_balanced as run


class BalancedTest(unittest.TestCase):
    def test_inverse_frequency_optimum_and_gradients(self):
        # Five logit groups plus a zero group. Weighting changes the optimal
        # intercepts by log(weight), leaving these group-specific slopes intact.
        counts = np.array([2, 4, 6, 8, 10])
        ratios = np.array([2, .5, 1.5, .25, 3])
        groups = np.tile(counts, (6, 1))
        np.fill_diagonal(groups[1:], counts * ratios)
        logits = np.repeat(np.vstack([np.zeros(5), np.eye(5)]), groups.sum(1), axis=0)
        labels = np.concatenate([np.repeat(run.VIS, row) for row in groups])
        scale, delta, diag = run.bias.fit_affine(logits, labels, vector_scaling=True, balanced=True)
        weights = len(labels) / (5 * groups.sum(0))
        expected = np.log(counts * weights)
        np.testing.assert_allclose(diag["class_weights"], weights)
        np.testing.assert_allclose(scale, np.log(ratios), atol=2e-6)
        np.testing.assert_allclose(delta, expected - expected.mean(), atol=2e-6)
        errors = softmax(logits * scale + delta, axis=1) - (labels[:, None] == run.VIS)
        weighted = errors * weights[np.searchsorted(run.VIS, labels), None]
        np.testing.assert_allclose(weighted.mean(0), 0, atol=1e-7)
        np.testing.assert_allclose((weighted * logits).mean(0), 0, atol=1e-6)

    def test_balanced_cli_matching_and_training_only(self):
        with tempfile.TemporaryDirectory() as temp:
            if sys.platform == "win32":
                with patch.dict(sys.modules, {"fcntl": ModuleType("fcntl")}):
                    self.exercise(Path(temp))
            else:
                self.exercise(Path(temp))

    def exercise(self, root):
        from src.artifacts.store import file_digest, write_json

        rng = np.random.default_rng(25)
        n = 225
        ids = np.array([f"id{i:03d}" for i in range(n)])
        mice = (np.arange(n) % 9).astype(str)
        labels = np.resize(run.VIS, n)
        labels[mice == "0"] = "VISam"
        labels[mice == "1"] = "VISp"
        units = {i: {"session": "s" + m} for i, m in zip(ids, mice, strict=True)}
        rows = dict(id=ids, mouse=mice, area=labels, session=np.char.add("s", mice))
        logits = rng.normal(size=(n, 5)) + np.arange(5)
        embeddings = rng.normal(size=(n, 256))
        heads, calls = {}, np.empty_like(labels)
        for mouse, train, test in run.leave_mouse_out(mice, labels, run.VIS):
            scaler = StandardScaler().fit(embeddings[train])
            coef, intercept = rng.normal(size=(5, 256)), rng.normal(size=5)
            q = scaler.transform(embeddings[test]) @ coef.T + intercept
            calls[test] = np.asarray(run.VIS)[q.argmax(1)]
            params = dict(scaler_mean=scaler.mean_, scaler_scale=scaler.scale_,
                          classes=run.VIS, coef=coef, intercept=intercept)
            heads.update({f"vis_exclude_{mouse}_{k}": v for k, v in params.items()})
        np.savez(root / "heads-42-41.npz", **heads)
        with gzip.open(root / "predictions-42-41.csv.gz", "wt", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["id", "mouse", "area", "vis_lomo"])
            writer.writerows(zip(ids[::-1], mice[::-1], labels[::-1], calls[::-1], strict=True))
            writer.writerow(["extra", "other", "CA1", ""])
        _, [(_, entry, _, _, target_id)] = run.joint_e41_plan(json.loads(run.SPEC.read_text()))
        full = run.bias.report(labels, calls, run.VIS, mice)
        record = dict(**entry, target_id=target_id, scores=dict(visual_lomo=full))
        write_json(root / "summary.json", dict(conditions=[record]))
        hashes = {name: file_digest(root / name) for name in run.REFERENCE_HASHES}
        args = ["run", "--store", str(root), "--processed", str(root), "--reference-results", str(root),
                "--source-results", str(root)]
        frozen, _ = run.bias.scores(logits, labels, mice)
        target = embeddings, ids, mice, labels, None
        output = root / "out"
        with (patch.object(run, "REFERENCE_HASHES", hashes), patch.object(sys, "argv", args),
              patch.object(run, "load_units", return_value=units), patch.object(run, "target_data"),
              patch.object(run, "all_visual", return_value=target),
              patch.object(run.bias, "load_source", return_value=(rows, logits, frozen)),
              patch.dict(os.environ, EDEN_OUTPUT_DIR=str(output))):
            run.main()
        summary = json.loads((output / "summary.json").read_text())
        self.assertEqual(summary["methods"]["allen_embeddings"]["confusion"], full["confusion"])
        self.assertEqual(summary["methods"]["frozen"], frozen)
        with np.load(output / "predictions.npz", allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["allen_embeddings"], calls)
            for mouse, train, test in run.leave_mouse_out(mice, labels, run.VIS):
                fold = summary["folds"][mouse]
                counts = np.array([(labels[train] == a).sum() for a in run.VIS])
                np.testing.assert_allclose(fold["class_weights"], train.sum() / (5 * counts))
                np.testing.assert_allclose(saved[f"allen_logits_{mouse}_scaler_mean"], logits[train].mean(0))
                z = logits[test] * fold["scales"] + fold["offsets"]
                np.testing.assert_allclose(saved["vector_balanced_logits"][test], z)
        receipts = json.loads((output / "eden-artifacts.json").read_text())
        self.assertEqual({r["versionId"] for r in receipts["inputs"]}, {run.DATA_SHA, target_id})
        for item in receipts["outputs"]:
            self.assertEqual(item["versionId"], file_digest(output / item["path"]))
        heads["vis_exclude_0_scaler_mean"] = embeddings.mean(0)
        with self.assertRaises(AssertionError):
            run.replay(embeddings, mice != "0", mice == "0", heads, "0")
