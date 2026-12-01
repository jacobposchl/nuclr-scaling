import unittest

from scripts.plot_umap_epoch_grid import DATASETS, sample_cohort


class UmapCohortTests(unittest.TestCase):
    def test_all_neurons_retains_unequal_dataset_sizes_and_every_identity(self):
        rows = [dict(dataset_id=d, unit_uid=f'{d}/{i}', subject_uid=f'a{i%3}', session_uid=f's{i%5}')
                for d, n in zip(DATASETS, [20, 30, 40]) for i in range(n)]
        cohort, coverage = sample_cohort(rows, None)
        self.assertEqual({r['unit_uid'] for r in cohort}, {r['unit_uid'] for r in rows})
        self.assertEqual(len(cohort), len(rows))
        self.assertEqual(cohort, sample_cohort(list(reversed(rows)), None)[0])
        self.assertEqual([r['sampled_neurons'] for r in coverage], [20, 30, 40])
        self.assertTrue(all(r['available_sessions'] == r['sampled_sessions'] for r in coverage))
        with self.assertRaises(ValueError):
            sample_cohort(rows + [rows[0]], None)

    def test_sampling_is_balanced_unique_and_independent_of_input_order(self):
        rows = [dict(dataset_id=d, unit_uid=f'{d}/{i}', subject_uid=f'a{i%3}', session_uid=f's{i%5}')
                for d, n in zip(DATASETS, [20, 30, 40]) for i in range(n)]
        first, coverage = sample_cohort(rows, 10)
        second, _ = sample_cohort(list(reversed(rows)), 10)
        self.assertEqual(first, second)
        self.assertEqual(len({r['unit_uid'] for r in first}), 30)
        self.assertEqual([r['sampled_neurons'] for r in coverage], [10, 10, 10])
        self.assertEqual([r['available_neurons'] for r in coverage], [20, 30, 40])
        with self.assertRaises(ValueError):
            sample_cohort(rows, 21)
        with self.assertRaises(ValueError):
            sample_cohort(rows + [rows[0]], 10)


if __name__ == '__main__':
    unittest.main()
