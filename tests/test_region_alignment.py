import unittest

import numpy as np

from src.artifacts.region_alignment import animal_area_statistics, cross_dataset_scores, draw_animal_weights


class RegionAlignmentTests(unittest.TestCase):
    def test_perfect_alignment_and_complete_ties(self):
        perfect = cross_dataset_scores(np.eye(5))
        self.assertEqual(perfect['advantage'], 1)
        self.assertEqual(perfect['matching_accuracy'], 1)
        tied = cross_dataset_scores(np.ones((5, 5)))
        self.assertEqual(tied['advantage'], 0)
        self.assertAlmostEqual(tied['matching_accuracy'], .2)

    def test_query_directions_and_global_similarity_increase(self):
        matrix = np.array([[.8, .9], [.7, .6]])
        scores = cross_dataset_scores(matrix)
        self.assertAlmostEqual(scores['advantage'], -.1)
        self.assertAlmostEqual(scores['matching_accuracy'], .25)
        changed = cross_dataset_scores(matrix - .2)
        self.assertAlmostEqual(changed['advantage'], scores['advantage'])
        self.assertAlmostEqual(changed['matching_accuracy'], scores['matching_accuracy'])
        batch = cross_dataset_scores(np.stack([matrix, matrix.T]))
        np.testing.assert_allclose(batch['advantage'], scores['advantage'])
        np.testing.assert_allclose(batch['matching_accuracy'], scores['matching_accuracy'])

    def test_animal_resampling_preserves_neuron_weights_and_cross_area_groups(self):
        x = np.array([[1., 0.], [3., 2.], [7., 5.], [9., 4.]])
        subjects = np.array(['a', 'a', 'b', 'b'])
        regions = ['VISp', 'VISp', 'VISp', 'VISl']
        animals, counts, sums = animal_area_statistics(x, subjects, regions, ['VISp', 'VISl'])
        np.testing.assert_array_equal(animals, ['a', 'b'])
        weights = np.array([2, 1])
        sampled = np.einsum('a,ard->rd', weights, sums) / (weights @ counts)[:, None]
        np.testing.assert_allclose(sampled[0], x[[0, 1, 0, 1, 2]].mean(axis=0))
        np.testing.assert_allclose(sampled[1], x[3])
        draws, rejected = draw_animal_weights(counts, 100, np.random.default_rng(42))
        np.testing.assert_array_equal(draws.sum(axis=1), 2)
        self.assertTrue(np.all(draws @ counts > 0))
        self.assertGreater(rejected, 0)
        again, _ = draw_animal_weights(counts, 100, np.random.default_rng(42))
        np.testing.assert_array_equal(draws, again)


if __name__ == '__main__':
    unittest.main()
