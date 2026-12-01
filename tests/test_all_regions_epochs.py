import unittest

import numpy as np

from scripts.compare_all_regions_epochs import select_cohort


class SeparateDatasetDecodingTests(unittest.TestCase):
    @staticmethod
    def rows(dataset, regions):
        return [dict(dataset_id=dataset, subject_uid=f'{dataset}-animal-{animal}',
                     unit_uid=f'{dataset}-{region}-{animal}-{cell}', brain_region=region, firing_rate_hz=1.)
                for region in regions for animal in range(15) for cell in range(4)]

    def test_each_dataset_has_its_own_labels_with_animal_holdout(self):
        mapping = dict(A='A', B='B', C='C')
        for dataset, regions in [('first', ('A', 'B')), ('second', ('B', 'C'))]:
            with self.subTest(dataset=dataset):
                rows = self.rows(dataset, regions)
                selected, labels, groups, folds, assignments, cohort, coverage = select_cohort(rows, mapping, dataset)
                self.assertEqual(set(labels), set(regions))
                np.testing.assert_array_equal(selected, np.arange(len(rows)))
                self.assertEqual(set(assignments), set(range(5)))
                self.assertEqual({r['dataset'] for r in cohort}, {dataset})
                self.assertTrue(all(r['included'] for r in coverage))
                for train, test in folds:
                    self.assertFalse(set(groups[train]) & set(groups[test]))
                    self.assertEqual(set(labels[train]), set(regions))

    def test_rejects_accidental_pooled_dataset_decoder(self):
        rows = self.rows('first', ('A', 'B')) + self.rows('second', ('B', 'C'))
        with self.assertRaisesRegex(ValueError, 'exactly one dataset'):
            select_cohort(rows, dict(A='A', B='B', C='C'), 'first')


if __name__ == '__main__':
    unittest.main()
