import unittest

import numpy as np

from scripts.compare_e10_visual_regions import REGIONS, accuracy_interval, select_cohort
from src.artifacts.brain_region_decoding import region_probe


class VisualComparisonTests(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(unit_uid=f'{animal}-{region}-{unit}', brain_region=region,
                          subject_uid=f'animal-{animal}', firing_rate_hz=1.)
                     for animal in range(12) for region in REGIONS for unit in range(20)
                     if region != 'VISal' or animal < 3]
        self.mapping = dict(zip(REGIONS, REGIONS))

    def test_six_regions_and_sparse_region_preserve_animal_holdout(self):
        selected, labels, groups, folds, assignments, coverage = select_cohort(self.rows, self.mapping)
        self.assertEqual(set(labels), set(REGIONS))
        self.assertEqual(next(r['animals'] for r in coverage if r['region'] == 'VISal'), 3)
        self.assertEqual(set(assignments), set(range(5)))
        for train, test in folds:
            self.assertFalse(set(groups[train]) & set(groups[test]))
            self.assertEqual(set(labels[train]), set(REGIONS))
        rng = np.random.default_rng(8)
        x = np.eye(6)[np.array([REGIONS.index(label) for label in labels])] + rng.normal(0, .01, (len(selected), 6))
        predicted, actual, _ = region_probe(x, labels, folds)
        np.testing.assert_array_equal(predicted, labels)
        np.testing.assert_array_equal(actual, assignments)
        np.testing.assert_allclose(accuracy_interval(labels, groups, predicted), [1, 1])

    def test_missing_requested_region_rejected(self):
        with self.assertRaises(ValueError):
            select_cohort([r for r in self.rows if r['brain_region'] != 'VISal'], self.mapping)

    def test_zero_rate_neurons_excluded(self):
        self.rows.append(dict(unit_uid='silent', brain_region='VISp', subject_uid='animal-0', firing_rate_hz=0))
        selected, *_ = select_cohort(self.rows, self.mapping)
        self.assertNotIn(len(self.rows)-1, selected)


if __name__ == '__main__':
    unittest.main()
