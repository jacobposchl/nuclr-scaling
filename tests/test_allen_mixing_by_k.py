import unittest

import numpy as np
from scipy.spatial.distance import cdist

from scripts import allen_mixing_by_k as analysis


class MixingTest(unittest.TestCase):
    def test_all_prefixes_against_exhaustive_search(self):
        x = np.random.default_rng(123).normal(size=(120, 8)).astype(np.float32)
        mice = np.arange(len(x)) // 4
        d = cdist(x, x, "cosine")
        d[mice[:, None] == mice] = np.inf
        expected = np.argsort(d, kind="stable")[:, :100]
        ids = analysis.nearest(x, mice, 100, analysis.grid.merge_tile, 3, 23, 17)
        np.testing.assert_array_equal(ids, expected)
        curve, counts = analysis.mixing(ids, 85)
        for k, value in enumerate(curve, 1):
            vb = (expected[:85, :k] >= 85).mean()
            vc = (expected[85:, :k] < 85).mean()
            self.assertAlmostEqual(value, 50 * (vb + vc))
        expected_counts = ((expected[:, :10] >= 85) != (np.arange(120)[:, None] >= 85)).sum(1)
        np.testing.assert_array_equal(counts, expected_counts)
        self.assertEqual(counts.dtype, np.uint8)

    def test_ties_by_global_index_excluding_all_same_mouse_rows(self):
        x = np.ones((18, 2))
        mice = np.arange(len(x)) % 3
        expected = [np.flatnonzero(mice != mouse)[:10] for mouse in mice]
        for workers in (1, 3):
            ids = analysis.nearest(x, mice, 10, analysis.grid.merge_tile, workers, 5, 4)
            np.testing.assert_array_equal(ids, expected)

    def test_reject_incomplete_neighborhood_and_zero_vectors(self):
        for x in (np.ones((12, 2)), np.zeros((12, 2))):
            with self.assertRaises(ValueError):
                analysis.nearest(x, np.zeros(12), 10, analysis.grid.merge_tile, 1)

    def test_reject_wrong_counts_even_if_score_matches(self):
        with self.assertRaisesRegex(ValueError, "10-NN mismatch"):
            analysis.check_reference("session", np.zeros(10, np.uint8),
                                     analysis.REFERENCE["session"][2])


if __name__ == "__main__":
    unittest.main()
