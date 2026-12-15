"""Small deterministic checks for matched NuCLR scaling probes."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

from scripts.decode_scaling_logistic import DATASET, REGIONS, cohort, decode, fold_ids, score


def neuron(dataset, area, label='Sst', rate=1.0):
    return dict(dataset_id=DATASET[dataset], firing_rate_hz=rate, subject_uid='mouse',
                brain_region=area, cell_type=label, optotagging_cre_positive='True',
                optotagged_cell_type=label)


class ScalingProbes(unittest.TestCase):
    def test_same_six_areas_for_both_allen_tasks(self):
        self.assertEqual(set(REGIONS), {'VISp', 'VISal', 'VISam', 'VISl', 'VISpm', 'VISrl'})
        for d in ('VB', 'VC'):
            rows = [neuron(d, r) for r in REGIONS]
            rows.extend([neuron(d, 'VISli'), neuron(d, 'VISC'), neuron(d, 'VISp', rate=0),
                         neuron(d, 'CA1'), neuron(d, 'VISpm', 'Unlabeled')])
            idx, labels, _ = cohort(rows, d, 'region', {})
            self.assertEqual(idx.tolist(), [0, 1, 2, 3, 4, 5, 10])
            self.assertEqual(set(labels), set(REGIONS))
            idx, labels, _ = cohort(rows, d, 'cell_type', {})
            self.assertEqual(idx.tolist(), list(range(6)))
            self.assertEqual(set(labels), {'Sst'})

    def test_broad_ibl_classes_include_descendants(self):
        rows = [neuron('IBL', a) for a in ('VISp', 'LGd', 'CA1', 'void', 'root', 'fiber')]
        mapping = dict(VISp='Isocortex', LGd='TH', CA1='HPF', void=None, root=None, fiber=None)
        self.assertEqual(cohort(rows, 'IBL', 'region', mapping)[1].tolist(), ['Isocortex', 'TH', 'HPF'])
        with self.assertRaises(ValueError):
            cohort(rows, 'IBL', 'cell_type', mapping)

    def test_folds_and_standard_unweighted_probe(self):
        y = np.tile(['a', 'a', 'a', 'b', 'b', 'c'], 15)
        animals = np.repeat(np.arange(15), 6)
        folds = fold_ids(y, animals, ['a', 'b', 'c'])
        np.testing.assert_array_equal(folds, fold_ids(y, animals, ['a', 'b', 'c']))
        x = np.random.default_rng(55).normal(size=(len(y), 4)) * [1, 4, 2, 0.1]
        truth = np.empty_like(y)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/'model'
            stats, rows = decode(x, y, animals, folds, folder)
            self.assertEqual(len(rows), 5)
            with np.load(folder/'readout.npz') as saved:
                for f in range(5):
                    test = folds == f
                    self.assertFalse(set(animals[test]) & set(animals[~test]))
                    ref = LogisticRegression(solver='newton-cg', C=1, class_weight=None,
                                             max_iter=1000).fit(x[~test], y[~test])
                    truth[test] = ref.predict(x[test])
                    np.testing.assert_allclose(saved[f'coef_{f}'], ref.coef_, atol=1e-9)
                np.testing.assert_array_equal(saved['predictions'], truth)
            self.assertAlmostEqual(stats['balanced_accuracy'], balanced_accuracy_score(y, truth))

    def test_missing_classes_fail(self):
        with self.assertRaises(ValueError):
            fold_ids(np.array(['a']*10), np.arange(10), ['a', 'b'])
        with self.assertRaises(ValueError):
            fold_ids(np.array(['a']*9+['b']), np.arange(10), ['a', 'b'])

    def test_accuracy_averages_class_recalls(self):
        ba, _ = score(['a', 'a', 'a', 'b'], ['a']*4, ['a', 'b'])
        self.assertAlmostEqual(ba, 0.5)
