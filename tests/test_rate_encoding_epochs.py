import unittest

import numpy as np

from scripts.plot_rate_encoding_epochs import rate_probe


class RateEncodingTests(unittest.TestCase):
    def test_known_rate_signal_and_animal_holdout(self):
        rng = np.random.default_rng(42)
        groups = np.repeat(np.arange(10), 30)
        rates = rng.integers(0, 20, size=len(groups)).astype(float)
        x = np.column_stack([rates, rng.normal(size=(len(groups), 4))])
        result = rate_probe(x, rates, groups)
        np.testing.assert_allclose(result['predictions'][:, 0], rates, atol=1e-11)
        np.testing.assert_allclose(result['targets'][:, 1], np.log1p(rates))
        self.assertEqual(set(result['folds']), set(range(5)))
        for group in np.unique(groups):
            self.assertEqual(len(set(result['folds'][groups == group])), 1)
        content = rate_probe(x[:, 1:], rates, groups)
        np.testing.assert_array_equal(result['folds'], content['folds'])

    def test_invalid_rates_rejected(self):
        x = np.arange(200.).reshape(50, 4)
        groups = np.repeat(np.arange(5), 10)
        for rates in (np.zeros(50), -np.arange(50.), np.full(50, np.nan)):
            with self.assertRaises(ValueError):
                rate_probe(x, rates, groups)


if __name__ == '__main__':
    unittest.main()
