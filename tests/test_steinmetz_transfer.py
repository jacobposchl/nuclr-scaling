"""Synthetic checks of frozen six-area probes on a five-area target."""

import unittest

import numpy as np

from scripts.transfer_steinmetz_vis import REGIONS, predict, stats


def archive():
    mean, scale = np.zeros(256), np.ones(256)
    mean[0], scale[0] = 10.0, 4.0
    coef, intercept = np.zeros((6, 256)), np.zeros(6)
    coef[0, 0], coef[5, 0] = 1.0, -1.0
    intercept[3] = 0.8
    return {
        "E41_VC_scaler_mean": mean,
        "E41_VC_scaler_scale": scale,
        "E41_VC_coef": coef,
        "E41_VC_intercept": intercept,
        "E41_VC_classes": np.array(REGIONS),
    }


class SteinmetzTransferTest(unittest.TestCase):
    def test_frozen_scaler_intercept_and_six_way_argmax(self):
        features = np.zeros((3, 256), dtype=np.float32)
        features[:, 0] = [2, 8, 14]  # Source-standardized values are -2, -0.5 and 1.
        calls = predict(archive(), 41, "VC", features)
        np.testing.assert_array_equal(calls, ["VISrl", "VISp", "VISal"])

    def test_reordered_classes_rejected(self):
        heads = archive()
        heads["E41_VC_classes"] = np.array(REGIONS[::-1])
        with self.assertRaises(ValueError):
            predict(heads, 41, "VC", np.zeros((1, 256)))

    def test_visal_call_counts_as_error(self):
        matrix = np.diag([0, 0, 1, 1, 1, 1])
        matrix[1, 0] = 1
        result = stats(matrix)
        self.assertAlmostEqual(result["balanced_accuracy"], 4 / 5)
        self.assertAlmostEqual(result["macro_f1"], 4 / 5)

    def test_macro_f1_includes_false_positives_and_negatives(self):
        matrix = np.diag([0, 3, 1, 1, 1, 1])
        matrix[1, 2] = 1
        result = stats(matrix)
        self.assertAlmostEqual(result["balanced_accuracy"], (3 / 4 + 4) / 5)
        self.assertAlmostEqual(result["macro_f1"], (6 / 7 + 2 / 3 + 3) / 5)

    def test_resamples_missing_any_observed_area_are_undefined(self):
        draws = np.repeat(np.diag([0, 1, 1, 1, 1, 1])[None], 6, axis=0)
        for i in range(1, 6):
            draws[i, i, i] = 0
            draws[i, 1 + i % 5, i] = 1  # Predicted, but no true examples.
        result = stats(draws)
        for metric in ("balanced_accuracy", "macro_f1"):
            np.testing.assert_allclose(result[metric], [1.0] + [np.nan] * 5, equal_nan=True)
