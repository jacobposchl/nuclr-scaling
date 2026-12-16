import unittest

import numpy as np
import torch

from scripts.analyze_vb_fixed_gradients import (
    balanced_weights, gradient, matched_draws, measure, population, variance_parts)
from src.ea_ema import initialize


class TestFixedGradients(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.mouse = np.repeat(np.arange(32), 6 * 16)
        cls.labels = np.tile(np.arange(6), 32 * 16)
        cls.fit = np.arange(len(cls.mouse))
        cls.plan = matched_draws(cls.mouse, cls.labels, cls.fit, 42, 2)

    def test_plan(self):
        for k, blocks in self.plan.items():
            for batch in blocks.reshape(-1, 96):
                self.assertEqual(len(set(self.mouse[batch])), k)
                np.testing.assert_array_equal(np.bincount(self.labels[batch]), [16] * 6)
                for m in np.unique(self.mouse[batch]):
                    ix = batch[self.mouse[batch] == m]
                    np.testing.assert_array_equal(np.bincount(self.labels[ix]), [16 // k] * 6)
        self.assertFalse(np.array_equal(*self.plan[1]))

    def test_balancing(self):
        mouse = np.r_[self.mouse, 0, 0]
        labels = np.r_[self.labels, 1, 1]
        weights = balanced_weights(mouse, labels)
        np.testing.assert_allclose(np.bincount(6 * mouse + labels, weights.numpy()), 1/192)

    def test_variance_formula(self):
        # Half the mice have mean -1, half +1. Every stratum has 16 cells,
        # half at center-1 and half at center+1. One mouse supplies its census.
        means = torch.tensor([[-1.], [1.]] * 16, dtype=torch.float64)
        parts = variance_parts(means, np.full(192, 16), np.full(192, 16/15))
        np.testing.assert_allclose(parts[1], (1., 0.))
        np.testing.assert_allclose(parts[16], (1/31, 1/96))

    def test_gradient_estimates(self):
        w = initialize(42)
        original = w.clone()
        x = torch.randn((len(self.fit), 256), dtype=w.dtype)
        y = torch.tensor(self.labels, dtype=torch.long)
        mu, parts = population(w, x, y, self.mouse)
        torch.testing.assert_close(mu, gradient(w, x, y))
        for k in self.plan:
            rows, avg = measure(w, x, y, self.plan[k][0], {"fit":mu})
            torch.testing.assert_close(avg, mu)
            if k == 1:
                # Exact single-mouse MSE because the sampler exhausts each group.
                self.assertAlmostEqual(sum(parts[k]), np.mean([r["fit_sqerr"] for r in rows]), places=12)
        torch.testing.assert_close(w, original, rtol=0, atol=0)
