import unittest
import numpy as np

from scripts.visual_cortex_cell_types import bootstrap_scores, cell_type_folds, cohort_rows


class VisualCortexCellTypeTests(unittest.TestCase):
    def test_prefix_includes_other_visual_areas_and_preserves_verified_label_subset(self):
        specifications = [('Pvalb', 'VISli'), ('Sst', 'VIS'), ('Vip', 'VISp4'),
                          ('Pvalb', 'SSp'), ('Vip', 'prefixVISp'), ('Unlabeled', 'VISpor'),
                          ('Vip', 'VISa')]
        rows, annotations = [], {}
        for i, (label, area) in enumerate(specifications):
            rows.append(dict(dataset_id='allen_visual_coding', brain_region=area,
                firing_rate_hz=1 if i < 6 else 0, cell_type=label, unit_uid=f'vc/{i}',
                session_id='session', subject_uid=f'animal-{i}'))
            annotations['session', str(i)] = dict(optotagging_cre_positive='True',
                optotagging_genotype='Pvalb' if label == 'Unlabeled' else label)
        selected, cohort = cohort_rows(rows, annotations)
        self.assertEqual(selected, [0, 1, 2])
        self.assertEqual({r['cell_type'] for r in cohort}, {'Pvalb', 'Sst', 'Vip'})
        annotations['session', '0']['optotagging_genotype'] = 'Vip'
        with self.assertRaisesRegex(ValueError, 'matching positive'):
            cohort_rows(rows, annotations)

    def test_three_class_folds_hold_out_animals_and_cover_every_class(self):
        groups = np.repeat(np.arange(18), 3)
        labels = np.repeat(np.repeat(['Pvalb', 'Sst', 'Vip'], 6), 3)
        visits = np.zeros(len(labels))
        for train, test in cell_type_folds(labels, groups):
            self.assertFalse(set(groups[train]) & set(groups[test]))
            self.assertEqual(set(labels[train]), set(labels))
            self.assertEqual(set(labels[test]), set(labels))
            visits[test] += 1
        np.testing.assert_array_equal(visits, np.ones(len(labels)))
        with self.assertRaisesRegex(ValueError, 'five animals'):
            cell_type_folds(labels[:42], groups[:42])

    def test_three_class_bootstrap_weights_classes_equally(self):
        groups = np.repeat(np.arange(18), [10]*6+[4]*6+[2]*6)
        labels = np.where(groups < 6, 'Pvalb', np.where(groups < 12, 'Sst', 'Vip'))
        constant = np.full(len(labels), 'Pvalb')
        intervals, differences = bootstrap_scores(labels, groups, {'constant':constant, 'perfect':labels})
        np.testing.assert_allclose(intervals['constant'], [1/3, 1/3])
        np.testing.assert_allclose(intervals['perfect'], [1, 1])
        np.testing.assert_allclose([differences[0]['bootstrap_low'], differences[0]['bootstrap_high']], [2/3, 2/3])

    def test_binary_case_reproduces_previous_folds_and_bootstrap(self):
        from scripts.compare_e10_cell_types import bootstrap_scores as previous_bootstrap
        from scripts.plot_cell_type_probe_epochs import cell_type_folds as previous_folds
        groups = np.repeat(np.arange(12), [10]*6+[2]*6)
        labels = np.where(groups < 6, 'Sst', 'Vip')
        predictions = labels.copy()
        predictions[np.isin(groups, [0, 6])] = np.where(labels[np.isin(groups, [0, 6])] == 'Sst', 'Vip', 'Sst')
        self.assertEqual(bootstrap_scores(labels, groups, {'model':predictions}),
                         previous_bootstrap(labels, groups, {'model':predictions}))
        for actual, old in zip(cell_type_folds(labels, groups), previous_folds(labels, groups)):
            for a, b in zip(actual, old):
                np.testing.assert_array_equal(a, b)


if __name__ == '__main__':
    unittest.main()
