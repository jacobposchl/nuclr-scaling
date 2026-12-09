import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.decode_pretrain_eval_regions import (
    DATASETS, make_plan, fit_decoder, fit_and_evaluate, bootstrap_draws)


class PretrainEvalRegionTests(unittest.TestCase):
    def fixture(self):
        rows, features = [], []
        centers = {'A': (-4., 0.), 'B': (4., 0.), 'C': (0., 5.)}
        for dataset, dataset_id in DATASETS.items():
            for split in ('pretrain', 'eval'):
                if dataset == 'VC' and split == 'eval':
                    continue
                classes = ('A', 'B', 'C') if dataset == 'IBL' or split == 'eval' else ('A', 'B')
                for region in classes:
                    for i in range(6):
                        rows.append(dict(dataset_id=dataset_id, unit_uid=f'{dataset}/{split}/{region}/{i}',
                            subject_uid=f'{dataset}/{split}/animal{i%2}', session_id=f'{dataset}/{split}/session{i%2}',
                            split=split, brain_region=region, firing_rate_hz=float(1+i)))
                        features.append(np.array(centers[region]) + np.array([.1*(i-2), .1*((i%3)-1)]))
        return rows, np.array(features), dict(A='A', B='B', C='C', root=None)

    def test_four_training_sources_and_fixed_eval_partitions(self):
        rows, _, mapping = self.fixture()
        plan = make_plan(rows, mapping, min_neurons=4, min_animals=2)
        for source, cohort in plan['training'].items():
            self.assertTrue(all(rows[i]['split'] == 'pretrain' for i in cohort['indices']))
            expected = set(DATASETS.values()) if source == 'Joint' else {DATASETS[source]}
            self.assertEqual({rows[i]['dataset_id'] for i in cohort['indices']}, expected)
        self.assertEqual(plan['training']['VB']['classes'], ['A', 'B'])
        self.assertEqual(plan['training']['IBL']['classes'], ['A', 'B', 'C'])
        self.assertEqual(plan['training']['Joint']['neurons'], sum(plan['training'][d]['neurons'] for d in DATASETS))
        for target, cohort in plan['targets'].items():
            self.assertTrue(all(rows[i]['split'] == 'eval' and rows[i]['dataset_id'] == DATASETS[target]
                                for i in cohort['indices']))

    def test_eval_labels_cannot_change_training_class_selection(self):
        rows, _, mapping = self.fixture()
        before = make_plan(rows, mapping, 4, 2)
        for row in rows:
            if row['split'] == 'eval' and row['brain_region'] == 'C':
                row['brain_region'] = 'B'
        after = make_plan(rows, mapping, 4, 2)
        self.assertEqual(before['training'], after['training'])

    def test_global_animal_leakage_checked_before_filtering(self):
        rows, _, mapping = self.fixture()
        eval_row = next(r for r in rows if r['split'] == 'eval')
        vc_row = next(r for r in rows if r['dataset_id'] == DATASETS['VC'])
        eval_row.update(subject_uid=vc_row['subject_uid'], firing_rate_hz=0., brain_region='root')
        with self.assertRaisesRegex(ValueError, 'Animal leakage'):
            make_plan(rows, mapping, 4, 2)

    def test_duplicate_units_and_session_leakage_rejected(self):
        rows, _, mapping = self.fixture()
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            make_plan(rows + [dict(rows[0])], mapping, 4, 2)
        eval_row = next(r for r in rows if r['split'] == 'eval')
        eval_row['session_id'] = rows[0]['session_id']
        with self.assertRaisesRegex(ValueError, 'Session leakage'):
            make_plan(rows, mapping, 4, 2)

    def test_support_uses_animals_and_neurons(self):
        rows, _, mapping = self.fixture()
        for row in rows:
            if row['split'] == 'pretrain' and row['brain_region'] == 'C':
                row['subject_uid'] = 'one_training_animal'
        plan = make_plan(rows, mapping, 4, 2)
        self.assertNotIn('C', plan['training']['IBL']['classes'])
        self.assertTrue(any(r['region'] == 'C' and not r['supported'] for r in plan['coverage']))

    def test_end_to_end_eight_results_coverage_and_saved_predictions(self):
        rows, x, mapping = self.fixture()
        plan = make_plan(rows, mapping, 4, 2)
        with tempfile.TemporaryDirectory() as temp:
            records = fit_and_evaluate(x, rows, plan, temp, dict(label='fixture', variant='synthetic', epoch=5))
            self.assertEqual(len(records), 8)
            for record in records:
                self.assertEqual(record['balanced_accuracy'], 1.)
                expected_coverage = 2/3 if record['training_cohort'] in ('VB', 'VC') else 1.
                self.assertAlmostEqual(record['eval_coverage_fraction'], expected_coverage)
                self.assertAlmostEqual(record['all_gray_eval_balanced_accuracy'], expected_coverage)
                path = Path(temp) / 'fixture' / record['training_cohort'] / record['eval_dataset']
                with np.load(path / 'predictions.npz', allow_pickle=False) as saved:
                    self.assertEqual(int(saved['confusion_counts'].sum()), len(saved['labels']))
                    self.assertEqual(saved['probabilities'].shape[1], record['train_regions'])
                    np.testing.assert_allclose(saved['probabilities'].sum(axis=1), 1.)
                    self.assertEqual(int(saved['supported'].sum()), record['eval_neurons'])
                self.assertEqual(json.loads((path / 'metrics.json').read_text()), record)

    def test_decoder_priors_and_bootstrap_extremes(self):
        rows, x, mapping = self.fixture()
        plan = make_plan(rows, mapping, 4, 2)
        cohort = plan['training']['IBL']
        y = np.array([plan['labels'][i] for i in cohort['indices']])
        model = fit_decoder(x[cohort['indices']], y, cohort['classes'])
        np.testing.assert_allclose(model.priors_, [1/3]*3)
        labels = np.array(['A', 'A', 'B', 'B'])
        animals = np.array(['one', 'one', 'two', 'two'])
        np.testing.assert_array_equal(bootstrap_draws(labels, animals, labels, 20), np.ones(20))
        wrong = np.array(['B', 'B', 'A', 'A'])
        np.testing.assert_array_equal(bootstrap_draws(labels, animals, wrong, 20), np.zeros(20))


if __name__ == '__main__':
    unittest.main()
