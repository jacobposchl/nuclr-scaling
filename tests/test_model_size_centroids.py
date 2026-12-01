import unittest
import numpy as np

from scripts.analyze_42m_rates_centroids import pair_metrics, summarize_population
from scripts.recolor_umap_epoch_grid import rate_color_scale


class CentroidGeometryTests(unittest.TestCase):
    def test_unequal_population_sizes_have_equal_neuron_centroids(self):
        left = summarize_population(np.array([[0., 0.], [2., 0.]]))
        right = summarize_population(np.array([[4., -1.], [4., 0.], [4., 1.]]))
        self.assertEqual(left['centroid'], [1., 0.])
        self.assertEqual(right['centroid'], [4., 0.])
        result = pair_metrics(left, right)
        self.assertEqual(result['euclidean_distance'], 3.)
        self.assertAlmostEqual(result['pooled_within_dataset_rms'], np.sqrt(5/6))

    def test_normalized_metric_is_invariant_to_scale_translation_and_dimension_replication(self):
        a = np.array([[0., 0.], [2., 0.]])
        b = np.array([[4., -1.], [4., 0.], [4., 1.]])
        baseline = pair_metrics(summarize_population(a), summarize_population(b))
        for x, y in ((7*a+19, 7*b+19), (np.tile(a, (1, 2)), np.tile(b, (1, 2)))):
            new = pair_metrics(summarize_population(x), summarize_population(y))
            self.assertAlmostEqual(new['spread_normalized_distance'], baseline['spread_normalized_distance'])
            self.assertGreater(new['euclidean_distance'], baseline['euclidean_distance'])

    def test_identical_centers_have_zero_distance(self):
        a = summarize_population(np.array([[-1., 0.], [1., 0.]]))
        b = summarize_population(np.array([[0., -2.], [0., 2.]]))
        self.assertEqual(pair_metrics(a, b)['euclidean_distance'], 0.)

    def test_invalid_and_degenerate_populations_fail(self):
        for x in (np.empty((0, 2)), np.array([[np.nan, 0.]])):
            with self.assertRaises(ValueError):
                summarize_population(x)
        a = summarize_population(np.ones((2, 3)))
        with self.assertRaises(ValueError):
            pair_metrics(a, a)

    def test_shared_percentile_scale_keeps_zero_neurons(self):
        rows = [dict(firing_rate_hz=float(x)) for x in range(100)]
        rates, scale = rate_color_scale(rows)
        self.assertEqual(len(rates), 100)
        self.assertAlmostEqual(scale['vmin_hz'], 4.95)
        self.assertAlmostEqual(scale['vmax_hz'], 94.05)
        self.assertEqual(scale['zero_rate_neurons'], 1)
        self.assertEqual(scale['below_range'], 5)
        self.assertEqual(scale['above_range'], 5)


if __name__ == '__main__':
    unittest.main()
