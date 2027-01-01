"""Synthetic checks of matched source-only fitting, weighting and E41 grid receipts."""
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from scripts import evaluate_steinmetz_grid as grid


class GridTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(186)
        self.datasets = np.repeat(grid.SINGLES, [55, 40, 25])
        self.classes = np.concatenate([np.repeat(grid.VIS, np.arange(5) + n) for n in (9, 6, 3)])
        self.x = rng.normal(size=(120, 16))
        self.query = rng.normal(size=(90, 16)) + 3

    def test_weights_equalize_all_cells_and_preserve_total_mass(self):
        weights, info = grid.training_weights(self.datasets, self.classes)
        n = len(weights)
        for i, d in enumerate(grid.SINGLES):
            for j, a in enumerate(grid.VIS):
                idx = (self.datasets == d) & (self.classes == a)
                self.assertAlmostEqual(weights[idx].sum(), n / 15)
                self.assertEqual(info["counts"][i][j], idx.sum())
                self.assertAlmostEqual(info["pooled"][j] * (self.classes == a).sum(), n / 5)
        keep = (self.datasets != "IBL") | (self.classes != "VISp")
        with self.assertRaisesRegex(ValueError, "empty"):
            grid.training_weights(self.datasets[keep], self.classes[keep])

    def test_cli_matches_original_and_source_only_models(self):
        with tempfile.TemporaryDirectory() as temp:
            if sys.platform == "win32":
                with patch.dict(sys.modules, {"fcntl": ModuleType("fcntl")}):
                    self.exercise(Path(temp))
            else:
                self.exercise(Path(temp))

    def exercise(self, root):
        from scripts.decode_pretrain_eval_cosmos import fit_logreg
        from src.artifacts.store import file_digest, write_json

        original = fit_logreg(self.x, self.classes, np.asarray(grid.VIS))
        prior_logits = original.decision_function(self.query)
        ids = np.arange(len(self.query)).astype(str)
        mice = (np.arange(len(ids)) % 9).astype(str)
        truth = np.resize(grid.VIS, len(ids))
        truth[mice == "1"] = "VISp"
        units = {i: dict(session="s" + m) for i, m in zip(ids, mice, strict=True)}
        rows = dict(id=ids, mouse=mice, area=truth, session=np.char.add("s", mice))
        target = self.query, ids, mice, truth, None
        prior, _ = grid.bias.scores(prior_logits, truth, mice)
        batches = {d: (self.x[self.datasets == d], self.classes[self.datasets == d], 1)
                   for d in grid.SINGLES}
        spec = json.loads(grid.SPEC.read_text())
        refs, [(_, entry, _, _, target_id)] = grid.joint_e41_plan(spec)
        source_id = refs["Joint", "VB"][1]
        record = dict(**entry, target_id=target_id, sources=dict.fromkeys(grid.SINGLES, source_id))
        write_json(root / "summary.json", dict(conditions=dict(Joint=record), training_cohorts={},
                                              sessions=9, source_split_sha256=file_digest(grid.SPLIT)))
        out = root / "out"
        args = ["run", "--store", str(root), "--processed", str(root), "--source-results", str(root),
                "--workers", "8"]
        with (patch.object(sys, "argv", args), patch.dict(os.environ, EDEN_OUTPUT_DIR=str(out)),
              patch.object(grid.bias, "load_source", return_value=(rows, prior_logits, prior)),
              patch.object(grid, "load_units", return_value=units), patch.object(grid, "target_data"),
              patch.object(grid, "all_visual", return_value=target),
              patch.object(grid, "source_batches", return_value=batches) as read):
            grid.main()
            self.assertEqual(read.call_count, 1)
            self.assertTrue(read.call_args.kwargs["joint"])

        summary = json.loads((out / "summary.json").read_text())
        variants = summary["variants"]
        self.assertEqual(len(variants), 16)
        self.assertEqual([(r["C"], r["weighting"]) for r in variants], list(grid.GRID))
        self.assertEqual(variants[0]["confusion"], prior["confusion"])
        self.assertIsNone(variants[0]["per_mouse"]["1"])
        with np.load(out / "heads.npz") as heads, np.load(out / "predictions.npz") as pred:
            scaler = StandardScaler().fit(self.x)
            np.testing.assert_allclose(heads["scaler_mean"], scaler.mean_)
            np.testing.assert_allclose(heads["scaler_scale"], scaler.scale_)
            for i, (c, mode) in enumerate(grid.GRID):
                self.assertEqual((pred["C"][i], pred["weighting"][i]), (c, mode))
                logits = scaler.transform(self.query) @ heads["coef"][i].T + heads["intercept"][i]
                np.testing.assert_allclose(logits, pred["logits"][i])
                np.testing.assert_array_equal(pred["calls"][i], pred["classes"][logits.argmax(1)])
            np.testing.assert_allclose(pred["logits"][0], prior_logits)
            # An independent fit checks that dataset weights are not multiplied by class weights.
            pairs = list(zip(self.datasets, self.classes, strict=True))
            w = [len(pairs) / (15 * pairs.count(pair)) for pair in pairs]
            model = LogisticRegression(C=0.0001, solver="newton-cg", max_iter=1000)
            model.fit(scaler.transform(self.x), self.classes, sample_weight=np.asarray(w))
            np.testing.assert_allclose(pred["logits"][-1], model.decision_function(scaler.transform(self.query)))
        receipts = json.loads((out / "eden-artifacts.json").read_text())
        self.assertEqual({a["versionId"] for a in receipts["inputs"]}, {source_id, target_id, grid.DATA_SHA})
        self.assertEqual(len(receipts["outputs"]), 3)
        for item in receipts["outputs"]:
            self.assertEqual(file_digest(out / item["path"]), item["versionId"])
