import unittest

import numpy as np

from src.artifacts.cross_dataset_decoding import (
    DATASETS, bootstrap_target_scores, transfer_cohorts, transfer_predictions,
)


class CrossDatasetDecodingTests(unittest.TestCase):
    def test_visual_labels_must_be_supported_in_all_three_datasets(self):
        rows = []
        for dataset in DATASETS:
            regions = ['VISp', 'VISam', 'VISrl', 'VISal', 'CA1', 'VISC']
            if dataset != 'ibl_brain_wide_bench_2026':
                regions.append('VISl')
            for region in regions:
                animals = 4 if dataset == 'ibl_brain_wide_bench_2026' and region == 'VISal' else 5
                rows.extend(dict(dataset_id=dataset, brain_region=region, firing_rate_hz=1.,
                    subject_uid=f'{dataset}/{i % animals}') for i in range(50))
        rows.append(dict(rows[0], firing_rate_hz=0.))
        mapping = {r['brain_region']: r['brain_region'] for r in rows}
        tasks, coverage, cells = transfer_cohorts(rows, mapping, shared_visual_regions=True)
        self.assertEqual(len(tasks), 6)
        self.assertEqual(cells, [])
        for task in tasks:
            self.assertEqual(task['task'], 'brain_region')
            self.assertEqual(task['classes'], ['VISam', 'VISp', 'VISrl'])
            self.assertEqual(len(task['train']), 150)
            self.assertEqual(len(task['test']), 150)
            self.assertEqual(set(task['y_train']), set(task['y_test']))
        self.assertFalse(any(r['included'] for r in coverage if r['region'] in ['VISal', 'VISl', 'CA1', 'VISC']))
        for dataset in DATASETS:
            sources = [task['train'] for task in tasks if task['source'] == dataset]
            np.testing.assert_array_equal(sources[0], sources[1])

    def test_pairwise_labels_support_and_disjoint_directions(self):
        datasets = list(DATASETS)
        rows = []
        for ds, regions in zip(datasets, [('A', 'B', 'C'), ('A', 'B', 'D'), ('B', 'C', 'D')]):
            rows.extend(dict(dataset_id=ds, brain_region=region, cell_type='Sst' if i % 2 else 'Vip',
                             firing_rate_hz=1., subject_uid=f'{ds}/{i % 5}')
                        for region in regions for i in range(50))
            rows.extend(dict(dataset_id=ds, brain_region='rare', cell_type='Pvalb',
                             firing_rate_hz=1., subject_uid=f'{ds}/{i % 4}') for i in range(50))
        rows.append(dict(rows[0], firing_rate_hz=0.))
        rows.append(dict(rows[0], brain_region='tract', cell_type='Unlabeled'))
        mapping = {label: label for label in ['A', 'B', 'C', 'D', 'rare']}
        mapping['tract'] = None
        tasks, _, cells = transfer_cohorts(rows, mapping)
        self.assertEqual(len(tasks), 8)
        self.assertEqual(len(cells), 4)
        for task in tasks:
            self.assertFalse(set(task['train']) & set(task['test']))
            self.assertEqual(set(task['y_train']), set(task['y_test']))
            self.assertTrue(all(rows[i]['dataset_id'] == task['source'] for i in task['train']))
            self.assertTrue(all(rows[i]['dataset_id'] == task['target'] for i in task['test']))
            self.assertTrue(all(rows[i]['firing_rate_hz'] > 0 for i in np.r_[task['train'], task['test']]))
            if task['task'] == 'brain_region':
                expected = {frozenset(datasets[:2]): {'A', 'B'},
                            frozenset([datasets[0], datasets[2]]): {'B', 'C'},
                            frozenset(datasets[1:]): {'B', 'D'}}
                self.assertEqual(set(task['classes']), expected[frozenset([task['source'], task['target']])])
                self.assertEqual(len(task['train']), 100)
            else:
                self.assertEqual(task['classes'], ['Sst', 'Vip'])
        unsupported = [dict(r, cell_type='Unlabeled') if (r['dataset_id'] == datasets[0]
                       and r['cell_type'] == 'Vip' and r['subject_uid'].endswith('/4')) else r for r in rows]
        with self.assertRaisesRegex(ValueError, 'five labeled animals'):
            transfer_cohorts(unsupported, mapping)

    def test_predictions_do_not_adapt_to_target_distribution(self):
        rng = np.random.default_rng(8)
        y = np.repeat(['A', 'B'], 100)
        x = np.repeat([-3., 3.], 100)[:, None] + rng.normal(size=(200, 2)) * .1
        target = np.array([[-2., -2.], [2., 2.]])
        expected = transfer_predictions(x, y, target)
        np.testing.assert_array_equal(expected, ['A', 'B'])
        combined = transfer_predictions(x, y, np.vstack([target, np.full((100, 2), 1e6)]))
        np.testing.assert_array_equal(combined[:2], expected)
        shifted = transfer_predictions(x, y, target + 20)
        np.testing.assert_array_equal(shifted, ['B', 'B'])

    def test_bootstrap_pairs_models_and_retains_all_classes(self):
        labels = np.tile(['A', 'B'], 15)
        groups = np.repeat(np.arange(15), 2)
        predictions = {'perfect': labels.copy(), 'duplicate': labels.copy(), 'constant': np.full(len(labels), 'A')}
        draws = bootstrap_target_scores(labels, groups, predictions, repeats=100)
        np.testing.assert_allclose(draws['perfect'], 1)
        np.testing.assert_array_equal(draws['duplicate'], draws['perfect'])
        np.testing.assert_allclose(draws['perfect'] - draws['constant'], .5)
        # Animals carrying only one class must not silently change the metric's class set.
        labels = np.array(['A', 'B'])
        draws = bootstrap_target_scores(labels, np.array(['a', 'b']),
                                        {'constant': np.array(['A', 'A'])}, repeats=100)
        np.testing.assert_allclose(draws['constant'], .5)


if __name__ == '__main__':
    unittest.main()
