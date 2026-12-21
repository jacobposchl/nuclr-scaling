import unittest

import numpy as np

from scripts.replicate_sst_vip_transfer import GRID, OPTIONS, binary_counts, check_folds, margin, train, weighted_auc
from scripts.tune_transfer_inductive_vis_regions import choice


class ReplicationHelperTests(unittest.TestCase):
    def test_reject_animal_leakage(self):
        y, animals, folds = np.array([0, 1, 0, 1]), np.arange(4), np.array([0, 0, 1, 1])
        check_folds(y, animals, folds, [4])
        with self.assertRaises(ValueError):
            check_folds(y, animals, folds, [1])
        with self.assertRaises(ValueError):
            check_folds(y, np.array([0, 1, 0, 2]), folds, [4])

    def test_binary_selection_and_raw_cutoff(self):
        try:
            from sklearn.metrics import f1_score
        except ImportError:
            self.skipTest('sklearn unavailable')
        x = np.random.default_rng(7).normal(size=(24, 4))
        y = np.arange(len(x)) % 2
        heads, grid = train(x, y, np.arange(len(x)) // 8)
        for h in heads.values():
            np.testing.assert_allclose(h['mean'], x.mean(axis=0))
            z = grid['oof'][GRID.index(h['C'])]
            self.assertEqual(h['offsets'][0], 0)
            calls = (z[:, 1] > -h['offsets'][1]).astype(int)
            self.assertAlmostEqual(f1_score(y, calls, average='macro'), h['validation_f1'])
        self.assertEqual(heads['original']['C'], 1.)
        self.assertEqual(heads['original']['offsets'][1], 0.)

    def test_auc_missing_class_and_tied_scores(self):
        a = weighted_auc(np.array([0, 1]), np.array([.2, .2]), np.array([[1, 1], [0, 2]]))
        np.testing.assert_allclose(a, [.5, np.nan])

    def test_weighted_auc_matches_brute_force(self):
        rng = np.random.default_rng(0)
        truth = np.array([0] * 7 + [1] * 5)
        score = np.round(rng.normal(size=12), 1)  # includes ties
        w = rng.integers(0, 3, size=(4, 12)).astype(float)
        got = weighted_auc(truth, score, w)
        for d in range(4):
            num = den = 0.
            for i in np.flatnonzero(truth == 1):
                for j in np.flatnonzero(truth == 0):
                    pair = w[d, i] * w[d, j]
                    num += pair * ((score[i] > score[j]) + .5 * (score[i] == score[j]))
                    den += pair
            if den:
                self.assertAlmostEqual(got[d], num / den)
            else:
                self.assertTrue(np.isnan(got[d]))

    def test_unit_weights_match_sklearn(self):
        try:
            from sklearn.metrics import roc_auc_score
        except ImportError:
            self.skipTest('sklearn unavailable')
        rng = np.random.default_rng(1)
        truth, score = rng.integers(0, 2, 40), rng.normal(size=40)
        self.assertAlmostEqual(float(weighted_auc(truth, score, np.ones((1, 40)))[0]), roc_auc_score(truth, score))

    def test_margin_uses_scaler_and_vip_offset(self):
        h = dict(mean=np.array([1., 0.]), scale=np.array([2., 1.]), coef=np.array([[1., 0.]]),
                 intercept=np.array([0.]), offsets=np.array([0., -1.]))
        np.testing.assert_allclose(margin(h, np.array([[5., 0.], [1., 0.]])), [1., -1.])

    def test_counts_and_settings(self):
        m = binary_counts(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]))
        np.testing.assert_array_equal(m, [[1, 1], [0, 2]])
        self.assertEqual(choice([.3, .5, .5]), 1)
        self.assertEqual((GRID[0], GRID[-1], OPTIONS['class_weight']), (1e-6, 1e3, 'balanced'))


if __name__ == '__main__':
    unittest.main()
