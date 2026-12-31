"""Synthetic coverage of the Joint E41 calibration and leakage boundaries."""
from contextlib import nullcontext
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

from scripts import evaluate_steinmetz_bias as bias


class BiasTest(unittest.TestCase):
    def test_intercepts_match_unweighted_prevalence_and_are_centered(self):
        counts = np.array([20, 10, 5, 3, 1])
        labels = np.repeat(bias.VIS, counts)
        start = np.array([18., -4., 1., 6., 0.])
        logits = np.tile(start, (len(labels), 1))
        offsets, diagnostics = bias.fit_offsets(logits, labels)
        expected = np.log(counts) - start
        np.testing.assert_allclose(offsets, expected - expected.mean(), atol=1e-6)
        self.assertAlmostEqual(offsets.sum(), 0)
        self.assertLess(diagnostics["max_marginal_error"], 1e-7)

    def test_vector_scaling_recovers_known_positive_and_negative_scales(self):
        # Each group shares a logit vector. Multiplying just its active class count by r
        # gives that logit a known optimal scale of log(r).
        counts = np.array([2, 4, 6, 8, 10])
        ratios = np.array([2, 0.5, 1.5, 0.25, 3])
        samples = np.vstack([counts, np.tile(counts, (5, 1))])
        np.fill_diagonal(samples[1:], counts * ratios)
        logits = np.repeat(np.vstack([np.zeros(5), np.eye(5)]), samples.sum(axis=1), axis=0)
        labels = np.concatenate([np.repeat(bias.VIS, row) for row in samples])
        scale, offset, diagnostics = bias.fit_affine(logits, labels, vector_scaling=True)
        np.testing.assert_allclose(scale, np.log(ratios), atol=2e-6)
        np.testing.assert_allclose(offset, np.log(counts) - np.log(counts).mean(), atol=2e-6)
        self.assertLess(diagnostics["max_scale_gradient"], 1e-6)

    def test_vector_scaling_uses_only_the_other_mice(self):
        mice = np.repeat(["a", "b", "c"], 50)
        labels = np.resize(bias.VIS, len(mice))
        logits = np.random.default_rng(5).normal(size=(len(mice), 5))
        _, folds = bias.calibrate(logits, labels, mice, vector_scaling=True)
        held = mice == "a"
        labels[held] = "VISam"
        logits[held] += np.arange(5)
        updated, new = bias.calibrate(logits, labels, mice, vector_scaling=True)
        for key in ("scales", "offsets"):
            np.testing.assert_array_equal(folds["a"][key], new["a"][key])
        expected = logits[held] * folds["a"]["scales"] + folds["a"]["offsets"]
        np.testing.assert_allclose(updated[held], expected)

    def test_held_out_labels_and_scores_cannot_influence_offsets(self):
        mice = np.repeat(["a", "b", "c"], 50)
        labels = np.resize(bias.VIS, len(mice))
        logits = np.random.default_rng(5).normal(size=(len(mice), 5))
        first, folds = bias.calibrate(logits, labels, mice)
        held = mice == "a"
        labels[held] = "VISam"
        logits[held] += np.arange(5)
        second, new = bias.calibrate(logits, labels, mice)
        np.testing.assert_array_equal(folds["a"]["offsets"], new["a"]["offsets"])
        np.testing.assert_allclose((second - first)[held], np.tile(np.arange(5), (50, 1)), atol=1e-12)
        labels[~held] = "VISp"
        with self.assertRaisesRegex(ValueError, "Missing training support"):
            bias.calibrate(logits, labels, mice)

    def test_cli_verifies_inputs_and_scores_every_neuron_once(self):
        stub = patch.dict(sys.modules, {"fcntl": ModuleType("fcntl")}) if sys.platform == "win32" else nullcontext()
        with stub, tempfile.TemporaryDirectory() as temp:
            from src.artifacts.store import file_digest

            root = Path(temp)
            output = root / "out"
            n = 4746
            ids = np.arange(n).astype(str)
            mice = (np.arange(n) % 9).astype(str)
            labels = np.resize(bias.VIS, n)
            labels[mice == "0"] = "VISam"
            labels[mice == "1"] = "VISp"
            labels[(mice == "2") & (labels == "VISrl")] = "VISam"
            logits = np.random.default_rng(32).normal(size=(n, 5)) + np.arange(5)
            calls = np.asarray(bias.VIS)[logits.argmax(1)]
            np.savez(root / "predictions.npz", id=ids, mouse=mice, area=labels, classes=bias.VIS,
                     session=(np.arange(n) % 23).astype(str), Joint_Pooled=calls, Joint_Pooled_logits=logits)
            original = bias.report(labels, calls, bias.VIS, mice)
            original.update(bias.visual_auroc(labels, logits))
            pooled = dict(datasets=["VB", "VC", "IBL"], n_train=30955, archived=False, scores=original)
            joint = dict(seed=42, epoch=41, step=149978, run_id="gy8rikh7", probes=dict(Pooled=pooled))
            cohort = bias.assignment_hash(zip(ids, mice, labels, strict=True))
            meta = dict(classes=bias.VIS, sessions=23, conditions=dict(Joint=joint), cohort_sha256=cohort,
                        probe=dict(class_weight="balanced", scaler="source-only StandardScaler", C=1))
            (root / "summary.json").write_text(json.dumps(meta))
            hashes = {p: file_digest(root / p) for p in bias.SOURCE_HASHES}
            with (patch.object(bias, "SOURCE_HASHES", hashes), patch.object(bias, "ALL_SHA", cohort),
                  patch.object(sys, "argv", ["run", "--source-results", str(root)]),
                  patch.dict(os.environ, EDEN_OUTPUT_DIR=str(output))):
                bias.main()
                vector = root / "vector"
                with (patch.dict(os.environ, EDEN_OUTPUT_DIR=str(vector)),
                      patch.object(sys, "argv", sys.argv + ["--vector-scaling"])):
                    bias.main()
                (root / "summary.json").write_text("{}")
                with self.assertRaisesRegex(ValueError, "Changed source"):
                    bias.load_source(root, file_digest)

            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual(summary["before"]["macro_f1"], original["macro_f1"])
            self.assertEqual(summary["before"]["macro_auroc_ovr"], original["macro_auroc_ovr"])
            self.assertEqual(summary["after"]["n"], n)
            self.assertEqual(summary["after"]["within_mouse_auroc_n"], 7)
            self.assertIsNone(summary["after"]["per_mouse"]["0"]["macro_auroc_ovr"])
            self.assertIsNone(summary["after"]["per_mouse"]["2"]["auroc_ovr"]["VISrl"])
            with np.load(output / "predictions.npz", allow_pickle=False) as saved:
                self.assertEqual(set(saved["fold_mice"]), set(mice))
                self.assertEqual(saved["offsets"].shape, (9, 5))
                for mouse, delta in zip(saved["fold_mice"], saved["offsets"], strict=True):
                    test = mice == mouse
                    np.testing.assert_allclose(saved["calibrated_logits"][test], logits[test] + delta)
                    freq = [(labels[~test] == a).mean() for a in bias.VIS]
                    np.testing.assert_allclose(softmax(logits[~test] + delta, axis=1).mean(0), freq, atol=1e-7)
            scaled = json.loads((vector / "summary.json").read_text())
            self.assertEqual(summary["method"], "bias_only")
            self.assertEqual(scaled["method"], "vector_scaling")
            self.assertEqual(scaled["before"], summary["before"])
            self.assertEqual(scaled["after"]["n"], n)
            with np.load(vector / "predictions.npz", allow_pickle=False) as saved:
                self.assertEqual(saved["scales"].shape, (9, 5))
                for mouse, delta, scale in zip(saved["fold_mice"], saved["offsets"], saved["scales"], strict=True):
                    test = mice == mouse
                    np.testing.assert_allclose(saved["calibrated_logits"][test], logits[test] * scale + delta)
                    train_probs = softmax(logits[~test] * scale + delta, axis=1)
                    errors = train_probs - (labels[~test, None] == bias.VIS)
                    np.testing.assert_allclose(errors.mean(0), 0, atol=1e-7)
                    np.testing.assert_allclose((errors * logits[~test]).mean(0), 0, atol=1e-6)
                    np.testing.assert_array_equal(scaled["folds"][mouse]["scales"], scale)
            for directory in (output, vector):
                receipts = json.loads((directory / "eden-artifacts.json").read_text())
                self.assertEqual(receipts["inputs"], [])
                for item in receipts["outputs"]:
                    self.assertEqual(item["versionId"], file_digest(directory / item["path"]))
