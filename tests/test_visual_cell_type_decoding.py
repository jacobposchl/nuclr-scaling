import unittest

from src.artifacts.visual_cell_type_decoding import visual_cohorts, VB, VC


class VisualCellTypeTests(unittest.TestCase):
    def test_region_filter_and_shared_labels_without_inventing_ibl_labels(self):
        rows = [dict(dataset_id=dataset, cell_type=label, subject_uid=f'{dataset}/{label}/{i}',
                     firing_rate_hz=1., brain_region='VISp2/3')
                for dataset, labels in [(VB, ['Sst', 'Vip']), (VC, ['Sst', 'Vip', 'Pvalb'])]
                for label in labels for i in range(5)]
        rows += [dict(rows[0], brain_region='CA1'), dict(rows[0], firing_rate_hz=0),
                 dict(rows[0], cell_type='Unlabeled', dataset_id='ibl')]
        mapping = {'VISp2/3': 'VISp', 'CA1': 'CA1'}
        cohorts, coverage = visual_cohorts(rows, mapping)
        self.assertEqual(len(cohorts['VC']), 15)
        self.assertEqual(len(cohorts['VB']), 10)
        self.assertEqual(len(cohorts['VB + VC']), 20)
        self.assertTrue(all(rows[i]['cell_type'] != 'Pvalb' for i in cohorts['VB + VC']))
        self.assertEqual(next(r['neurons'] for r in coverage if r['dataset'] == 'ibl'), 1)
        with self.assertRaisesRegex(ValueError, 'five labeled animals'):
            visual_cohorts(rows[1:], mapping)
        with self.assertRaisesRegex(ValueError, 'Unknown atlas'):
            visual_cohorts(rows, {'CA1': 'CA1'})
