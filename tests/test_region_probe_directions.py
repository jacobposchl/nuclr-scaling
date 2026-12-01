import unittest

import numpy as np

from src.artifacts.region_probe_directions import animal_halves, compare_weights, fit_region_readout


class RegionDirectionTests(unittest.TestCase):
    def test_score_gauge_scale_sign_and_orthogonal_subspaces(self):
        weights = np.column_stack([np.eye(5), np.zeros((5, 5))])
        translated = 3 * weights + np.arange(10)[None, :]
        result = compare_weights(weights, translated)
        np.testing.assert_allclose(result['cosines'], 1)
        self.assertAlmostEqual(result['subspace_overlap'], 1)
        flipped = compare_weights(weights, -weights)
        np.testing.assert_allclose(flipped['cosines'], -1)
        self.assertAlmostEqual(flipped['subspace_overlap'], 1)
        orthogonal = compare_weights(weights, np.column_stack([np.zeros((5, 5)), np.eye(5)]))
        np.testing.assert_allclose(orthogonal['cosines'], 0)
        self.assertAlmostEqual(orthogonal['subspace_overlap'], 0)

    def test_animal_halves_are_disjoint_and_have_all_classes(self):
        groups = np.repeat(np.arange(20), 10)
        labels = np.tile(np.repeat(np.arange(5), 2), 20)
        for a, b in animal_halves(labels, groups, repeats=3):
            self.assertFalse(set(groups[a]) & set(groups[b]))
            self.assertEqual(set(a) | set(b), set(range(len(labels))))
            self.assertEqual(set(labels[a]), set(range(5)))
            self.assertEqual(set(labels[b]), set(range(5)))

    def test_readout_preserves_labels_and_rejects_missing_class(self):
        rng = np.random.default_rng(2)
        y = np.tile(np.arange(5), 40)
        x = np.eye(5)[y] * 10 + rng.normal(0, .1, (len(y), 5))
        model = fit_region_readout(x, y, np.arange(5))
        np.testing.assert_array_equal(model.predict(x), y)
        with self.assertRaisesRegex(ValueError, 'missing'):
            fit_region_readout(x[y != 4], y[y != 4], np.arange(5))
