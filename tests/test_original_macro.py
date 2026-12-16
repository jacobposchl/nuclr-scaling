import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from scripts.decode_pretrain_eval_cosmos import fit_logreg
from scripts.tune_original_macro import coordinate, predict, train, tune


class TestOriginalMacro(unittest.TestCase):
    def test_coordinate_matches_brute_force(self):
        rng = np.random.default_rng(18)
        for k in [2, 3, 6, 10]:
            y = rng.permutation(np.arange(25) % k)
            scores = rng.integers(-4, 5, size=(len(y), k)).astype(float)
            shift = rng.normal(size=k)
            for c in range(k):
                _, value = coordinate(scores, y, shift, c)
                other = scores + shift
                other[:, c] = -np.inf
                cuts = np.unique(other.max(1) - scores[:, c])
                actual = []
                for v in np.r_[cuts[0]-1, (cuts[1:]+cuts[:-1])/2, cuts[-1]+1]:
                    other[:, c] = scores[:, c]+v
                    actual.append(f1_score(y, other.argmax(1), average='macro'))
                self.assertAlmostEqual(value, max(actual))
            _, raw, adjusted = tune(scores, y)
            self.assertGreaterEqual(adjusted, raw)

    def test_scaler_and_frozen_baseline(self):
        rng = np.random.default_rng(16)
        for k in [2, 3]:
            y = np.r_[np.arange(48) % k, np.zeros(24, dtype=int)]
            x = rng.normal(size=(len(y), 7))*np.arange(1, 8) + y[:, None]
            q = rng.normal(size=(30, 7))*3 + 1
            original = fit_logreg(x, y, np.arange(k))
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                train(x, y, np.arange(len(y))//12 % 3, folder)
                pred, c, _ = predict(folder/'original.npz', q)
                self.assertEqual(c, 1.)
                np.testing.assert_array_equal(pred, original.predict(q))
                with np.load(folder/'threshold_only.npz') as h:
                    np.testing.assert_allclose(h['mean'], x.mean(0))
                    np.testing.assert_allclose(h['coef'], original.named_steps['classifier'].coef_)
                with np.load(folder/'selection.npz') as cv:
                    self.assertTrue(np.all(cv['adjusted'] >= cv['raw']))


if __name__ == '__main__':
    unittest.main()
