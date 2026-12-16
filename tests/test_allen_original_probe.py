"""Confirm the v0.1.0 Allen classifier and held-out split on small, skewed examples."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

from scripts.decode_allen_original_probe import evaluate


class OriginalProbeTests(unittest.TestCase):
    def test_binary_and_multiclass(self):
        for counts in ([59, 7], [33, 18, 5]):
            with self.subTest(counts=counts), tempfile.TemporaryDirectory() as tmp:
                rng = np.random.default_rng(7)
                labels = np.repeat(["a", "b", "c"][:len(counts)], counts)
                test = np.array([i < 3 for n in counts for i in range(n)])
                animals = np.where(test, "held-out", "fit")
                x = rng.normal(size=(len(test), 12)) * np.arange(1, 13)
                x[test] += 5
                scaler = StandardScaler()
                model = LogisticRegression(C=1., class_weight="balanced", solver="newton-cg",
                                           tol=1e-4, max_iter=1000)
                model.fit(scaler.fit_transform(x[~test]), labels[~test])
                expected = model.predict(scaler.transform(x[test]))
                dest = Path(tmp) / "pred.npz"
                stats, matrix = evaluate(x, labels, animals, test, dest)
                with np.load(dest) as saved:
                    np.testing.assert_array_equal(saved["predictions"], expected)
                    np.testing.assert_allclose(saved["mean"], x[~test].mean(0))
                    np.testing.assert_allclose(saved["scale"], x[~test].std(0))
                np.testing.assert_array_equal(matrix, confusion_matrix(labels[test], expected))
                self.assertAlmostEqual(stats["macro_f1"], f1_score(labels[test], expected, average="macro"))
                self.assertAlmostEqual(stats["balanced_accuracy"], balanced_accuracy_score(labels[test], expected))

    def test_rejects_overlap(self):
        with self.assertRaisesRegex(ValueError, "Animal overlap"):
            evaluate(np.ones((4, 2)), np.array(["a", "b"]*2), np.array([1, 2, 1, 3]),
                     np.array([False, False, True, True]), None)
