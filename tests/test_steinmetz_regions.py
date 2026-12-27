"""Synthetic checks of animal splits, pooled region scores and assignment identity."""

import unittest

import numpy as np

from scripts.evaluate_steinmetz_regions import aggregate, assignment_hash, leave_mouse_out


CLASSES = ("HPF", "MB", "TH", "VIS")


class SteinmetzRegionsTest(unittest.TestCase):
    def test_each_mouse_held_out_once_even_with_partial_test_support(self):
        mice = np.array(["Z", "B", "A", "Z", "A", "B", "Z", "A"])
        labels = np.array(["HPF", "MB", "TH", "VIS", "HPF", "VIS", "TH", "MB"])
        folds = leave_mouse_out(mice, labels, CLASSES)
        self.assertEqual([mouse for mouse, _, _ in folds], ["A", "B", "Z"])
        for mouse, train, test in folds:
            self.assertEqual(train.dtype, np.dtype(bool))
            self.assertEqual(test.dtype, np.dtype(bool))
            np.testing.assert_array_equal(train, mice != mouse)
            np.testing.assert_array_equal(test, mice == mouse)

    def test_reject_class_seen_in_only_one_mouse(self):
        mice = np.array(["A"] * 4 + ["B"] * 3)
        labels = np.array(CLASSES + CLASSES[:3])
        with self.assertRaises(ValueError):
            leave_mouse_out(mice, labels, CLASSES)

    def test_pooled_scores_include_class_with_no_predictions(self):
        truth = np.array(["HPF", "HPF", "HPF", "MB", "MB", "TH", "VIS"])
        calls = np.array(["HPF", "MB", "MB", "MB", "MB", "HPF", "VIS"])
        result = aggregate(truth, calls, CLASSES)
        self.assertEqual(result["confusion"], [[1, 2, 0, 0], [0, 2, 0, 0],
                                               [1, 0, 0, 0], [0, 0, 0, 1]])
        self.assertAlmostEqual(result["balanced_accuracy"], (1 / 3 + 1 + 0 + 1) / 4)
        self.assertAlmostEqual(result["macro_f1"], (2 / 5 + 4 / 6 + 0 + 1) / 4)

    def test_reject_incomplete_truth_or_unknown_labels(self):
        unknown = CLASSES + ("other",)
        for truth, calls in [(CLASSES[:3], CLASSES[:3]), (unknown, CLASSES + ("MB",)),
                             (CLASSES, CLASSES[:3] + ("other",))]:
            with self.subTest(truth=truth, calls=calls), self.assertRaises(ValueError):
                aggregate(np.array(truth), np.array(calls), CLASSES)

    def test_hash_uses_canonical_records_and_includes_label(self):
        rows = [("u1", "Cori", "DG", "HPF", "eval"), ("u2", "Hench", "VISp", "VIS", "pretrain")]
        expected = "b9ada9cc9bea25fefbdd86f68aefbcd7135f1934d42c8ca23f94cdabfe321662"
        self.assertEqual(assignment_hash(rows), expected)
        self.assertEqual(assignment_hash(reversed(rows)), expected)
        rows[0] = ("u1", "Cori", "DG", "TH", "eval")
        self.assertNotEqual(assignment_hash(rows), expected)
