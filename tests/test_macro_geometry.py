"""Small invariance tests for the macro F1 geometry and transfer analysis."""
import unittest

import numpy as np

from scripts.macro_geometry import BUDGETS, CLASSES, PAIR, cloud, contrast, projection, raw, scores


class MacroGeometryTest(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[10., 2.], [8., 3.], [9., 4.], [6., 7.], [5., 9.]])
        self.y = np.array(['Sst', 'Sst', 'Sst', 'Vip', 'Vip'])

    def test_affine_and_contrast(self):
        for dataset, k in [('VB', 1), ('VC', 3)]:
            h = dict(mean=np.array([3., -12.]), scale=np.array([8., .3]),
                     coef=np.arange(2*k).reshape(k, 2), intercept=np.arange(k) - .4,
                     offsets=np.linspace(.1, -.3, max(k, 2)))
            s = scores(h, self.x, CLASSES[dataset])
            z = ((self.x - h['mean'])/h['scale']) @ h['coef'].T + h['intercept']
            expected = z[:, -1] - (z[:, 1] if k == 3 else 0) + np.diff(h['offsets'][-2:])[0]
            np.testing.assert_allclose(s[:, -1] - s[:, -2], expected)
            u, b = contrast(raw(h, CLASSES[dataset]), *PAIR)
            projected = self.x @ u + b
            np.testing.assert_allclose(projected / projected.std(), expected / expected.std())

    def test_equal_class_population_moments(self):
        a, b = self.x[:3], self.x[3:]
        p = cloud(self.x, self.y)
        target = np.sqrt(np.mean([np.mean(((g-g.mean(0))**2).sum(1)) for g in [a, b]]))
        self.assertAlmostEqual(p['radius'], target)
        self.assertAlmostEqual(p['distance'], np.linalg.norm(a.mean(0) - b.mean(0)))

    def test_gap_ignores_threshold_and_handles_ties(self):
        u = np.array([0., 1.])
        self.x[3, 1] = self.x[2, 1]
        a = projection(self.x, self.y, *PAIR, u, 0.)
        b = projection(self.x, self.y, *PAIR, 3*u, -7.)
        self.assertAlmostEqual(a['standardized_gap'], b['standardized_gap'])
        self.assertAlmostEqual(a['auc'], 5.5/6)
        self.assertAlmostEqual(a['auc'], b['auc'])

    def test_budget(self):
        self.assertEqual([sum(c) for c in BUDGETS.values()], [20, 30, 40, 50, 60, 71])


if __name__ == '__main__':
    unittest.main()
