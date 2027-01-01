"""Verify the pooled source + eight Steinmetz mice readout against independent folds."""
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
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from scripts import evaluate_steinmetz_all_training as study


class AllTrainingTest(unittest.TestCase):
    def setUp(self):
        if sys.platform == "win32":
            self.enterContext(patch.dict(sys.modules, {"fcntl": ModuleType("fcntl")}))
        rng = np.random.default_rng(89)
        self.x = rng.normal(size=(105, 12))
        self.y = np.repeat(study.VIS, [10, 15, 20, 25, 35])
        self.query = rng.normal(size=(90, 12)) + 1.5
        mouse = (np.arange(90) % 9).astype(str)
        truth = np.resize(study.VIS, 90)
        truth[mouse == "2"] = "VISp"
        self.rows = dict(mouse=mouse, session=np.char.add("s", mouse),
                         area=truth, id=np.arange(90).astype(str))

    def test_excluded_mouse_has_no_effect_on_its_probe(self):
        def run():
            return study.combined_logits(self.x, self.y, self.query, self.rows, workers=2)
        _, folds, before = run()
        test = self.rows["mouse"] == "2"
        self.query[test] += 10000
        self.rows["area"][test] = "VISpm"
        _, _, after = run()
        i = list(folds).index("2")
        for name in before:
            np.testing.assert_array_equal(before[name][i], after[name][i])
        self.rows["session"][test] = "s0"
        with self.assertRaisesRegex(ValueError, "Session crosses"):
            run()

    def test_end_to_end_scores_and_receipts(self):
        with tempfile.TemporaryDirectory() as temp:
            self.exercise(Path(temp))

    def exercise(self, root):
        from src.artifacts.store import file_digest, write_json

        mouse, truth, ids = (self.rows[k] for k in ("mouse", "area", "id"))
        orig = self.query[:, :5]
        previous, _ = study.bias.scores(orig, truth, mouse)
        units = {k: dict(session=s) for k, s in zip(ids, self.rows["session"], strict=True)}
        target = self.query, ids, mouse, truth, None
        batches = {s: (self.x[i:i+35], self.y[i:i+35], 1)
                   for s, i in zip(study.SINGLES, (0, 35, 70), strict=True)}
        grid, [(_, entry, _, _, target_id)] = study.joint_e41_plan(json.loads(study.SPEC.read_text()))
        source_id = grid["Joint", "VB"][1]
        joint = dict(**entry, target_id=target_id, sources=dict.fromkeys(study.SINGLES, source_id),
                     probes={"Pooled": dict(n_train=len(self.y))})
        write_json(root / "summary.json", dict(conditions=dict(Joint=joint), training_cohorts={},
                                              sessions=9, source_split_sha256=file_digest(study.SPLIT)))
        args = ["run", "--store", str(root), "--processed", str(root), "--source-results", str(root),
                "--workers", "3"]
        out = root / "out"
        with (patch.object(sys, "argv", args), patch.dict(os.environ, EDEN_OUTPUT_DIR=str(out)),
              patch.object(study.bias, "load_source", return_value=(self.rows, orig, previous)),
              patch.object(study, "load_units", return_value=units), patch.object(study, "target_data"),
              patch.object(study, "all_visual", return_value=target),
              patch.object(study, "source_batches", return_value=batches) as read):
            study.main()
            self.assertTrue(read.call_args.kwargs["joint"])

        summary = json.loads((out / "summary.json").read_text())
        probabilities = np.empty_like(orig)
        with np.load(out / "heads.npz") as heads, np.load(out / "predictions.npz") as pred:
            np.testing.assert_array_equal(pred["id"], ids)
            np.testing.assert_array_equal(heads["fold_mice"], np.unique(mouse))
            for i, m in enumerate(heads["fold_mice"]):
                test = mouse == m
                x = np.concatenate((self.x, self.query[~test]))
                y = np.concatenate((self.y, truth[~test]))
                scaler = StandardScaler().fit(x)
                model = LogisticRegression(solver="newton-cg", C=1, max_iter=1000,
                                           class_weight="balanced").fit(scaler.transform(x), y)
                probabilities[test] = model.predict_proba(scaler.transform(self.query[test]))
                np.testing.assert_allclose(heads["all_scaler_mean"][i], scaler.mean_)
                np.testing.assert_allclose(heads["all_scaler_scale"][i], scaler.scale_)
                np.testing.assert_allclose(heads["all_coef"][i], model.coef_)
                np.testing.assert_allclose(heads["all_intercept"][i], model.intercept_)
                self.assertEqual(summary["folds"][m]["n_train"], len(y))
                self.assertLess(summary["folds"][m]["iterations"], 1000)
            calls = np.asarray(study.VIS)[probabilities.argmax(1)]
            np.testing.assert_array_equal(pred["calls"], calls)
        scores = summary["scores"]
        self.assertAlmostEqual(scores["macro_f1"], f1_score(truth, calls, average="macro"))
        self.assertAlmostEqual(scores["macro_auroc_ovr"], roc_auc_score(truth, probabilities, multi_class="ovr"))
        self.assertEqual(np.sum(scores["confusion"]), len(truth))
        self.assertEqual(scores["within_mouse_auroc_n"], 8)
        receipts = json.loads((out / "eden-artifacts.json").read_text())
        self.assertEqual({a["versionId"] for a in receipts["inputs"]}, {source_id, target_id, study.DATA_SHA})
        self.assertEqual(len(receipts["outputs"]), 3)
        for item in receipts["outputs"]:
            self.assertEqual(file_digest(out / item["path"]), item["versionId"])
