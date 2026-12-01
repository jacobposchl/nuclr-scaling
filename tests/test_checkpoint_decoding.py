import unittest

from src.artifacts.checkpoint_decoding import cell_cohorts, shared_region_cohorts, DATASETS


class CheckpointDecodingTests(unittest.TestCase):
    def test_shared_regions_require_support_everywhere_and_exclude_visceral(self):
        rows = [dict(dataset_id=dataset, brain_region=region, firing_rate_hz=1.,
                     subject_uid=f'{dataset}/{i % (3 if dataset.startswith("ibl") and region == "VISal" else 5)}')
                for dataset in DATASETS for region in ['VISp', 'VISam', 'VISal', 'VISC'] for i in range(50)]
        rows.append(dict(rows[0], firing_rate_hz=0.))
        mapping = {region: region for region in ['VISp', 'VISam', 'VISal', 'VISC']}
        cohorts, coverage, shared = shared_region_cohorts(rows, mapping)
        self.assertEqual(shared, ['VISam', 'VISp'])
        self.assertTrue(all(len(indices) == 100 for indices in cohorts.values()))
        self.assertTrue(all(rows[i]['brain_region'] in shared for indices in cohorts.values() for i in indices))
        self.assertFalse(any(r['included'] for r in coverage if r['region'] in {'VISal', 'VISC'}))
        self.assertTrue(next(r['meets_dataset_support'] for r in coverage
                             if r['region'] == 'VISal' and r['dataset'] == 'allen_visual_behavior'))
        with self.assertRaisesRegex(ValueError, 'all three datasets'):
            shared_region_cohorts([r for r in rows if r['dataset_id'] != 'allen_visual_behavior'], mapping)

    def test_all_regions_shared_types_and_animal_support(self):
        rows = [dict(dataset_id=dataset, cell_type=label, subject_uid=f'{dataset}/{label}/{i}',
                     firing_rate_hz=1., brain_region='CA1')
                for dataset, labels in [('allen_visual_behavior', ['Sst', 'Vip']),
                                        ('allen_visual_coding', ['Sst', 'Vip', 'Pvalb'])]
                for label in labels for i in range(5)]
        rows += [dict(rows[0], cell_type='Unlabeled'), dict(rows[0], firing_rate_hz=0),
                 dict(rows[0], dataset_id='ibl_brain_wide_bench_2026')]
        cohorts, coverage = cell_cohorts(rows)
        self.assertEqual(len(cohorts['VB']), 10)
        self.assertEqual(len(cohorts['VC']), 15)
        self.assertEqual(len(cohorts['VB + VC']), 20)
        self.assertEqual({rows[i]['cell_type'] for i in cohorts['VB + VC']}, {'Sst', 'Vip'})
        self.assertTrue(all(row['animals'] == (10 if row['cohort'] == 'VB + VC' else 5)
                            for row in coverage))
        with self.assertRaisesRegex(ValueError, 'requires five labeled animals'):
            cell_cohorts(rows[1:])
