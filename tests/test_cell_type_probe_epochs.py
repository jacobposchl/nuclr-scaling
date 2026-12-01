import unittest

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from scripts.plot_cell_type_probe_epochs import cell_type_folds, vip_direction


class CellTypeProbeTests(unittest.TestCase):
    def test_folds_hold_out_animals_and_include_both_types_despite_imbalance(self):
        groups = np.repeat(np.arange(31), [50]*22 + [2]*9)
        labels = np.where(groups < 22, 'Sst', 'Vip')
        visits = np.zeros(len(labels))
        for train, test in cell_type_folds(labels, groups):
            self.assertFalse(set(groups[train]) & set(groups[test]))
            self.assertEqual(set(labels[test]), {'Sst', 'Vip'})
            self.assertEqual(set(labels[train]), {'Sst', 'Vip'})
            visits[test] += 1
        np.testing.assert_array_equal(visits, np.ones(len(labels)))

    def test_binary_direction_points_to_vip(self):
        rng = np.random.default_rng(0)
        labels = np.repeat(['Sst', 'Vip'], 40)
        x = rng.normal(scale=.2, size=(80, 3))
        x[labels == 'Vip', 0] += 4
        model = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto', priors=[.5, .5]).fit(x, labels)
        direction = vip_direction(model)
        self.assertGreater(direction[0], 0)
        np.testing.assert_allclose(x @ direction + model.intercept_[0], model.decision_function(x))

    def test_insufficient_animal_support_rejected(self):
        groups = np.arange(9)
        labels = np.where(groups < 5, 'Sst', 'Vip')
        with self.assertRaises(ValueError):
            cell_type_folds(labels, groups)


if __name__ == '__main__':
    unittest.main()
