import unittest

import numpy as np

from src.artifacts.rd_comparison import DATASETS, geometry_with_bootstrap, separation_geometry, shared_visual_cohort


class RDComparisonTests(unittest.TestCase):
    def test_normalized_geometry_ignores_global_scale_rotation_and_translation(self):
        means = np.array([[0., 1.], [2., 3.], [1., 5.]])
        variance = np.array([2., 3., 4.])
        expected = separation_geometry(means, variance)
        rotation = np.array([[0., -1.], [1., 0.]])
        changed = separation_geometry((means @ rotation + 17) * .01, variance * .0001)
        for key in ['0-1_normalized', '0-2_normalized', '1-2_normalized', 'centroid_variance_fraction']:
            self.assertAlmostEqual(expected[key], changed[key])
        self.assertAlmostEqual(changed['0-1_distance'], expected['0-1_distance'] * .01)
        self.assertEqual(separation_geometry(np.zeros((3, 2)), variance)['centroid_variance_fraction'], 0)
        with self.assertRaisesRegex(ValueError, 'nonzero'):
            separation_geometry(means, np.zeros(3))

    def test_bootstrap_matches_direct_geometry_and_preserves_pairing(self):
        rng = np.random.default_rng(9)
        datasets = np.repeat(list(DATASETS), 50)
        subjects = np.repeat([f'animal_{i}' for i in range(15)], 10)
        x = rng.normal(size=(150, 4)) + np.repeat([0, 3, 5], 50)[:, None]
        point, draws = geometry_with_bootstrap(x, datasets, subjects, repeats=50)
        direct = separation_geometry(np.array([x[datasets == ds].mean(0) for ds in DATASETS]),
            np.array([np.mean(np.sum((x[datasets == ds] - x[datasets == ds].mean(0)) ** 2, axis=1)) for ds in DATASETS]))
        for key in direct:
            self.assertAlmostEqual(point[key], direct[key])
        _, shifted = geometry_with_bootstrap(2 * x + 30, datasets, subjects, repeats=50)
        np.testing.assert_allclose(draws['centroid_variance_fraction'], shifted['centroid_variance_fraction'])
        np.testing.assert_allclose(draws['0-1_normalized'], shifted['0-1_normalized'])

    def test_visual_control_balances_area_counts_and_excludes_other_regions(self):
        rows = [dict(dataset_id=ds, subject_uid=f'{ds}/{i % 5}', brain_region=region, firing_rate_hz=1.)
                for j, ds in enumerate(DATASETS) for region in ['VISp', 'VISl', 'CA1'] for i in range(50 + 10 * j)]
        selected, coverage = shared_visual_cohort(rows, {'VISp': 'VISp', 'VISl': 'VISl', 'CA1': 'CA1'})
        self.assertEqual(len(selected), 300)
        self.assertEqual(len(set(selected)), 300)
        self.assertTrue(all(rows[i]['brain_region'].startswith('VIS') for i in selected))
        self.assertTrue(all(r['selected'] == 50 for r in coverage))
