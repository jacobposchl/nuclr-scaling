"""Numerical and split checks for the inductive joint tuning run."""
import unittest

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

from scripts.tune_inductive_joint import (
    GRID, cell_folds, check_folds, choice, logits, probe, region_folds, region_path, fit_one,
)


class TunedProbes(unittest.TestCase):
    def test_strict_animal_folds(self):
        y = np.tile(np.arange(3), 18)
        groups = np.repeat(np.arange(18), 3)
        folds, seed = region_folds(y, groups)
        self.assertEqual(set(folds), {0, 1, 2})
        self.assertEqual(seed, 42)
        np.testing.assert_array_equal(folds, region_folds(y, groups)[0])
        check_folds(y, groups, folds, [20])
        with self.assertRaises(ValueError):
            check_folds(y, groups, folds, [10])
        bad = folds.copy()
        bad[0] = (bad[0]+1) % 3
        with self.assertRaises(ValueError):
            check_folds(y, groups, bad, [])
        with self.assertRaises(ValueError):
            check_folds(y, groups, y, [])

    def test_preserve_prior_cell_folds_by_identity(self):
        rows = [dict(unit_uid=f'u{i}', animal=f'a{i}', label='ab'[i % 2], fold=str(i//2))
                for i in range(4)]
        y, groups = np.array(list('abab')), np.array([r['animal'] for r in rows])
        units = [r['unit_uid'] for r in rows]
        folds = cell_folds(y, groups, units, rows[::-1])
        np.testing.assert_array_equal(folds, [0, 0, 1, 1])
        check_folds(y, groups, folds, [])
        with self.assertRaises(ValueError):
            cell_folds(y[::-1], groups, units, rows)

    def test_region_matches_direct_raw_multinomial_fit(self):
        rng = np.random.default_rng(198)
        x = rng.normal(size=(600, 7)) * [.1, .3, 1, 2, 1.2, 4., .2] + 2.
        x[:, 4] = x[:, 0] * 3.
        y = (x @ rng.normal(size=(7, 6))*.25 + rng.gumbel(size=(600, 6))).argmax(1)
        y[:6] = np.arange(6)
        grid = [1.e-6, .01, 1., 1.e3]
        for c, fit in zip(grid, region_path(x, y, grid)):
            ref = LogisticRegression(C=c, solver='newton-cg', tol=1.e-10, max_iter=1000).fit(x, y)
            got = logits(x, fit)
            self.assertEqual(fit[3], 'lbfgs')
            # Compare normalized probabilities, allowing for shared logit shifts.
            from scipy.special import softmax
            np.testing.assert_allclose(softmax(got, axis=1), ref.predict_proba(x), atol=2.e-4)
            residual = softmax(got, axis=1) - np.eye(6)[y]
            self.assertLess(np.max(np.abs(x.T @ residual + fit[0].T / c))/len(y), 1.e-4)
            self.assertLess(np.max(np.abs(residual.mean(0))), 1.e-4)

    def test_held_out_cv_selection_and_refit(self):
        rng = np.random.default_rng(5)
        for cell, k in [(True, 2), (True, 3), (False, 6)]:
            y = np.tile(np.arange(k), 24)
            folds = np.repeat(np.arange(3), len(y)//3)
            x = rng.normal(size=(len(y), 4))
            x[:, 0] += y
            base = fit_one(x, y, 1.)
            variants, offsets, objectives, oof, fold_rows, params = probe(x, y, folds, cell, base)
            self.assertEqual(len(fold_rows), 3 * len(GRID))
            self.assertEqual(variants['default'], (GRID.index(1.), False))
            self.assertEqual(variants['offsets_only'], (GRID.index(1.), True))
            self.assertEqual(variants['tuned'], (choice(objectives[1]), True))
            self.assertTrue(np.all(objectives[1] >= objectives[0]))
            for j, shifted in variants.values():
                pred = (oof[j] + offsets[j]*shifted).argmax(1)
                self.assertAlmostEqual(balanced_accuracy_score(y, pred), objectives[int(shifted), j])
                self.assertTrue(np.isfinite(logits(x, params[j])).all())
                if cell:
                    for f in range(3):
                        model = fit_one(x[folds != f], y[folds != f], GRID[j])
                        np.testing.assert_allclose(oof[j, folds == f], logits(x[folds == f], model))
        self.assertEqual(choice([.2, .5, .5 + 1.e-14]), 1)


if __name__ == '__main__':
    unittest.main()
