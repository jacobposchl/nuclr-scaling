import itertools
import unittest

import numpy as np

from scripts.tune_transfer_inductive_vis_regions import (
    GRID, NFOLDS, choice, fold_problems, macro, predict, tune,
)

try:
    import sklearn  # noqa: F401
    HAVE_SKLEARN = True
except ImportError:
    HAVE_SKLEARN = False


class OffsetTests(unittest.TestCase):
    def test_tuned_offsets_reproduce_reported_score(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            y = rng.integers(0, 4, 120)
            s = rng.normal(size=(120, 4)) + np.eye(4)[y] * .8
            shift, raw, best = tune(s, y)
            self.assertAlmostEqual(raw, macro(y, s.argmax(1), 4))
            self.assertAlmostEqual(best, macro(y, (s + shift).argmax(1), 4))
            self.assertGreaterEqual(best, raw - 1e-12)

    def test_single_coordinate_matches_brute_force(self):
        rng = np.random.default_rng(1)
        y = rng.integers(0, 3, 60)
        s = rng.normal(size=(60, 3))
        from scripts.tune_transfer_inductive_vis_regions import coordinate
        _, value = coordinate(s, y, np.zeros(3), 0)
        grid = np.linspace(-6, 6, 4001)
        brute = max(macro(y, (s + np.array([g, 0, 0])).argmax(1), 3) for g in grid)
        self.assertAlmostEqual(value, brute, places=10)

    def test_macro_matches_sklearn(self):
        if not HAVE_SKLEARN:
            self.skipTest('sklearn unavailable')
        from sklearn.metrics import f1_score
        rng = np.random.default_rng(2)
        y, p = rng.integers(0, 6, 300), rng.integers(0, 6, 300)
        self.assertAlmostEqual(macro(y, p, 6), f1_score(y, p, average='macro'))


class SelectionTests(unittest.TestCase):
    def test_ties_prefer_smaller_c(self):
        self.assertEqual(choice([.5, .7, .7, .6]), 1)
        self.assertEqual(GRID[0], 1e-6)
        self.assertEqual(GRID.index(1.), 6)
        self.assertTrue(all(a < b for a, b in zip(GRID, GRID[1:])))

    def test_predict_applies_offsets_before_argmax(self):
        head = dict(mean=np.zeros(2), scale=np.ones(2), coef=np.eye(3, 2), intercept=np.zeros(3),
                    offsets=np.array([0., 0., 5.]))
        x = np.array([[1., 0.], [0., 1.]])
        np.testing.assert_array_equal(predict(head, x), [2, 2])
        head['offsets'] = np.zeros(3)
        np.testing.assert_array_equal(predict(head, x), [0, 1])


class FoldTests(unittest.TestCase):
    def test_fold_problems_flags_leakage_and_missing_classes(self):
        y = np.array([0, 1, 0, 1, 0, 1])
        groups = np.array(['a', 'a', 'b', 'b', 'c', 'c'])
        self.assertEqual(fold_problems(y, groups, np.array([0, 0, 1, 1, 2, 2]), 2), ([], []))
        with self.assertRaises(ValueError):
            fold_problems(y, groups, np.array([0, 1, 1, 1, 2, 2]), 2)
        y2 = np.array([0, 0, 0, 1, 0, 0])
        train, valid = fold_problems(y2, groups, np.array([0, 0, 1, 1, 2, 2]), 2)
        self.assertEqual(train, [1])
        self.assertEqual(valid, [0, 2])

    def test_sparse_class_reaches_every_training_fold(self):
        if not HAVE_SKLEARN:
            self.skipTest('sklearn unavailable')
        from scripts.tune_transfer_inductive_vis_regions import animal_folds
        rng = np.random.default_rng(3)
        y, groups = [], []
        for a in range(30):  # like IBL: class 0 in only two animals
            classes = [1, 2, 3, 4, 5] + ([0] if a < 2 else [])
            for c in classes:
                n = int(rng.integers(3, 8))
                y += [c] * n
                groups += [f'animal{a}'] * n
        y, groups = np.array(y), np.array(groups)
        folds, seed, rule = animal_folds(y, groups)
        for f in range(NFOLDS):
            v = folds == f
            self.assertEqual(set(y[~v]), set(range(6)))
            self.assertFalse(set(groups[v]) & set(groups[~v]))
        self.assertEqual(set(folds[y == 0].tolist()), set(folds[np.isin(groups, ['animal0', 'animal1'])
                                                             & (y == 0)].tolist()))
        self.assertEqual(len(set(folds[y == 0])), 2)
        self.assertIn('training fold', rule)


if __name__ == '__main__':
    unittest.main()
