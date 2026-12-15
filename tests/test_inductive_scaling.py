"""Regression checks for the matched inductive comparison."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

from scripts.decode_inductive_scaling import RUNS, check_split, readout


class InductiveScaling(unittest.TestCase):
    def test_coverage(self):
        self.assertEqual(sum(len(p[2]) for p in RUNS.values()), 117)
        self.assertEqual({k: v[1]*v[2][-1] for k, v in RUNS.items()},
                         dict(VB=50176, VC=50076, IBL=55500, joint10=149978))

    def test_animal_and_session_holdouts(self):
        a = dict(split='pretrain', session_id='a', subject_uid='A')
        b = dict(split='eval', session_id='b', subject_uid='B')
        check_split([a, a, b], (1, 1))
        for bad in [dict(b, subject_uid='A'), dict(b, session_id='a'), dict(b, split='unknown')]:
            with self.assertRaises(ValueError):
                check_split([a, bad], (1, 1))
        with self.assertRaises(ValueError):
            check_split([a, b], (1, 2))

    def test_raw_features_only_train_animals(self):
        y = np.tile(['a', 'a', 'a', 'b', 'c'], 20)
        animals = np.repeat(np.arange(20), 5)
        x = np.random.default_rng(3).normal(size=(100, 3)) * [0.1, 2, 5]
        test = animals >= 15
        ref = LogisticRegression(solver='newton-cg', C=1., max_iter=1000).fit(x[~test], y[~test])
        truth = ref.predict(x[test])
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)/'fit.npz'
            result = readout(x, y, animals, test, dest)
            self.assertAlmostEqual(result['balanced_accuracy'], balanced_accuracy_score(y[test], truth))
            self.assertEqual(result['neurons'], 25)
            self.assertEqual(result['animals'], 5)
            with np.load(dest) as out:
                np.testing.assert_array_equal(out['predictions'], truth)
                np.testing.assert_allclose(out['coef'], ref.coef_, atol=1e-8)
            with self.assertRaises(ValueError):
                readout(x, y, animals, np.arange(len(y)) > 75, dest)
            with self.assertRaises(ValueError):
                readout(x, np.where(test, 'a', y), animals, test, dest)
