import unittest

import numpy as np
from scipy.linalg import null_space
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

from scripts.plot_rate_removal_summary import sequential_removal


class SequentialRemovalTests(unittest.TestCase):
    def test_reduced_solver_matches_explicit_refits_and_variance_accounting(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(300, 8)) @ rng.normal(size=(8, 8))
        rates = x @ rng.normal(size=8) + rng.normal(size=300) * .1
        result = sequential_removal(x, rates)
        directions = result['directions']
        centered = x - result['mean']
        for step, coefficient in enumerate(result['coefficients']):
            basis = null_space(directions[:step]) if step else np.eye(x.shape[1])
            if basis.shape[1]:
                direct = LinearRegression().fit(centered @ basis, rates).predict(centered @ basis)
            else:
                direct = np.full(len(rates), rates.mean())
            predicted = centered @ coefficient + result['rate_mean']
            np.testing.assert_allclose(predicted, direct, atol=1e-8)
            self.assertAlmostEqual(r2_score(rates, predicted), result['training_r2'][step], places=10)
        self.assertLessEqual(result['training_r2'][-1], .01)
        self.assertTrue(np.all(result['training_r2'][:-1] > .01))
        retained = np.sum(centered**2) - np.sum((centered @ directions.T)**2)
        explicit = np.sum((centered @ result['remaining_basis'])**2)
        np.testing.assert_allclose(retained, explicit, atol=1e-8)


if __name__ == '__main__':
    unittest.main()
