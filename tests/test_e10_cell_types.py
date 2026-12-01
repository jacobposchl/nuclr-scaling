import unittest
import numpy as np
from scripts.compare_e10_cell_types import bootstrap_scores


class CellTypeBootstrapTests(unittest.TestCase):
    def test_paired_identical_models_and_perfect_scores(self):
        groups = np.repeat(np.arange(12), [10]*6+[2]*6)
        labels = np.where(groups < 6, 'Sst', 'Vip')
        intervals, differences = bootstrap_scores(labels, groups, {'a': labels, 'b': labels.copy()})
        self.assertEqual(intervals, {'a': [1., 1.], 'b': [1., 1.]})
        self.assertEqual(differences[0]['bootstrap_low'], 0.)
        self.assertEqual(differences[0]['bootstrap_high'], 0.)

    def test_resampling_animals_preserves_uncertainty_when_neurons_duplicated(self):
        groups = np.repeat(np.arange(12), 4)
        labels = np.where(groups < 6, 'Sst', 'Vip')
        predicted = labels.copy()
        predicted[np.isin(groups, [0, 2, 6, 9])] = np.where(labels[np.isin(groups, [0, 2, 6, 9])] == 'Sst', 'Vip', 'Sst')
        interval, _ = bootstrap_scores(labels, groups, {'a': predicted})
        duplicate, _ = bootstrap_scores(np.repeat(labels, 3), np.repeat(groups, 3), {'a': np.repeat(predicted, 3)})
        self.assertEqual(interval, duplicate)
        self.assertGreater(interval['a'][1] - interval['a'][0], .1)

    def test_inconsistent_animal_labels_rejected(self):
        with self.assertRaises(ValueError):
            bootstrap_scores(np.array(['Sst', 'Vip']), np.array(['a', 'a']), {'a': np.array(['Sst', 'Vip'])})


if __name__ == '__main__':
    unittest.main()
