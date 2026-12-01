import unittest

from src.artifacts.vc_cell_type_decoding import cell_type_cohort


class CellTypeCohortTests(unittest.TestCase):
    def test_excludes_unlabeled_zero_rate_and_other_datasets(self):
        rows = [dict(dataset_id='allen_visual_coding', cell_type=label,
                     subject_uid=f'{label}/{i}', firing_rate_hz=1.)
                for label in ['Pvalb', 'Sst', 'Vip'] for i in range(5)]
        rows += [dict(rows[0], cell_type='Unlabeled'), dict(rows[0], firing_rate_hz=0),
                 dict(rows[0], dataset_id='allen_visual_behavior')]
        selected, coverage = cell_type_cohort(rows)
        self.assertEqual(selected.tolist(), list(range(15)))
        self.assertTrue(all(r['animals'] == 5 for r in coverage))
        with self.assertRaisesRegex(ValueError, 'at least five labeled animals'):
            cell_type_cohort(rows[1:])
