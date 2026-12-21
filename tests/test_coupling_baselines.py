import itertools
import unittest

import numpy as np
import pandas as pd

from scripts.coupling_baselines import mouse_moments


class BaselineTests(unittest.TestCase):
    def test_permutation_moments_with_ties_and_singleton(self):
        values = np.array([[3, 1, 0], [3, 2, 1], [1, 3, 2], [5, 0, 1], [7, 2, 4], [6, 5, 6]])
        blocks = np.array([1, 2, 1, 2, 3, 1])
        observed, variance, mean, block_variance = mouse_moments(values, blocks)
        ranks = pd.DataFrame(values).rank().to_numpy()
        all_scores, matched = [], []
        for perm in itertools.permutations(range(len(values))):
            y = ranks[list(perm), 0]
            score = np.corrcoef(np.column_stack([y, ranks[:, 1:]]).T)[0, 1:]
            all_scores.append(score)
            if np.array_equal(blocks[list(perm)], blocks):
                matched.append(score)
        np.testing.assert_allclose(observed, all_scores[0])
        np.testing.assert_allclose(np.mean(all_scores, axis=0), 0, atol=1e-12)
        np.testing.assert_allclose(np.var(all_scores, axis=0), variance)
        np.testing.assert_allclose(np.mean(matched, axis=0), mean)
        np.testing.assert_allclose(np.var(matched, axis=0), block_variance)

    def test_undefined_rank(self):
        with self.assertRaises(ValueError):
            mouse_moments([[1, 2], [1, 3]], np.array([0, 0]))
