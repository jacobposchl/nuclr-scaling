"""NumPy-only checks of binary transfer sampling and scoring."""
import unittest
import numpy as np

from scripts.transfer_joint_label_budget import COUNTS, draw, measure


class BudgetTests(unittest.TestCase):
    def test_sampling(self):
        y = np.repeat([0, 1], [64, 7])
        folds = np.repeat([0, 1, 0, 1], [31, 33, 5, 2])
        rng = np.random.default_rng(1)
        for counts in COUNTS:
            for _ in range(100):
                idx = draw(y, folds, counts, rng)
                np.testing.assert_array_equal(np.bincount(y[idx]), counts)
                self.assertEqual(len(set(idx)), sum(counts))
                for f in (0, 1):
                    self.assertEqual(set(y[idx][folds[idx] == f]), {0, 1})
        np.testing.assert_array_equal(idx, np.arange(71))
        with self.assertRaises(ValueError):
            draw(y, folds, (10, 1), rng)
        with self.assertRaises(ValueError):
            draw(y, y, (10, 2), rng)

    def test_margin_shift_can_change_ba_without_changing_order(self):
        y = np.array([0, 0, 0, 1])
        a = np.array([-2., -1., 0., 1.])
        self.assertEqual(measure(y, a)["balanced_accuracy"], 1.)
        self.assertEqual(measure(y, a-1)["balanced_accuracy"], .5)
        self.assertEqual(measure(y, a-1)["auc"], 1.)
        self.assertEqual(measure(y, a*0)["auc"], .5)
        self.assertEqual(measure(y, -a)["auc"], 0.)
        self.assertAlmostEqual(measure(y, a+1)["balanced_accuracy"], 5/6)
