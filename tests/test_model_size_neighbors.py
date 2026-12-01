import unittest
import numpy as np
from scripts.analyze_model_size_neighbors import (
    candidate_counts, neighborhood_arrays, search_neighbors, summarize_neighbors, DATASETS, K,
)


class LocalDatasetMixingTests(unittest.TestCase):
    def test_chance_uses_eligible_population_not_one_third(self):
        datasets = np.array([DATASETS[0]]*20+[DATASETS[1]]*10+[DATASETS[2]]*10)
        animals = np.array(['a']*10+['b']*10+['c']*10+['d']*10)
        same, total = candidate_counts(datasets, animals, 'all_animals')
        self.assertEqual((same[0], total[0]), (19, 39))
        same, total = candidate_counts(datasets, animals, 'other_animals')
        self.assertEqual((same[0], total[0]), (10, 30))
        self.assertEqual((same[-1], total[-1]), (0, 30))

    def test_pure_neighborhoods_remain_counted_and_distances_are_undefined(self):
        datasets = np.repeat(DATASETS, 12)
        animals = np.array([f'a{i}' for i in range(len(datasets))])
        neighbors = np.array([np.flatnonzero((datasets == d) & (np.arange(len(datasets)) != i))[:K]
                              for i, d in enumerate(datasets)])
        arrays = neighborhood_arrays(neighbors, np.ones(neighbors.shape), datasets, animals, 'all_animals')
        np.testing.assert_array_equal(arrays['adjusted_same_enrichment'], 1.)
        self.assertTrue(np.isnan(arrays['cross_mean_distance']).all())
        for row in summarize_neighbors(arrays, datasets):
            self.assertEqual(row['no_cross_fraction'], 1.)
            self.assertEqual(row['mixed_neurons'], 0)
            self.assertIsNone(row['cross_over_same_distance_mixed'])

    def test_gpu_algorithm_on_cpu_matches_direct_distances_and_exclusions(self):
        rng = np.random.default_rng(12)
        x = rng.normal(size=(90, 7)).astype(np.float32)
        datasets = np.repeat(DATASETS, 30)
        animals = np.array([f'{d}-a{i//5}' for d in range(3) for i in range(30)])
        result, audits = search_neighbors(x, datasets, animals, device='cpu', batch_size=13, shortlist=20, verify_queries=10)
        direct = ((x[:, None].astype(float)-x[None].astype(float))**2).sum(2)
        for condition in result:
            distances = direct.copy()
            np.fill_diagonal(distances, np.inf)
            if condition == 'other_animals':
                distances[animals[:, None] == animals[None, :]] = np.inf
            expected = np.argsort(distances, axis=1)[:, :K]
            np.testing.assert_array_equal(result[condition]['indices'], expected)
            np.testing.assert_allclose(result[condition]['distances'], np.sqrt(np.take_along_axis(direct, expected, axis=1)))
            neighborhood_arrays(result[condition]['indices'], result[condition]['distances'], datasets, animals, condition)
        scaled, _ = search_neighbors(x*4, datasets, animals, device='cpu', batch_size=13, shortlist=20, verify_queries=10)
        for condition in result:
            np.testing.assert_array_equal(scaled[condition]['indices'], result[condition]['indices'])
            np.testing.assert_allclose(scaled[condition]['distances'], 4*result[condition]['distances'])


if __name__ == '__main__':
    unittest.main()
