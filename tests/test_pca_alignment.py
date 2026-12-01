import unittest

import numpy as np

from src.artifacts.pca_alignment import pca_geometry


class PcaAlignmentTests(unittest.TestCase):
    def test_aligned_subspaces_and_variance_capture(self):
        covariance = np.diag([4., 2., 1.])
        moments = {key: (np.zeros(3), covariance.copy(), 10) for key in ['VB', 'VC', 'IBL', 'Pooled']}
        geometry, directions, offset = pca_geometry(moments, components=[1, 2])
        self.assertEqual(offset, 0)
        for row in geometry:
            self.assertAlmostEqual(row['pooled_pc1_variance_fraction'], 4 / 7)
        for row in directions:
            self.assertAlmostEqual(row['subspace_overlap'], 1)
            self.assertAlmostEqual(row['left_pcs_relative_to_right_best'], 1)

    def test_orthogonal_pc1_and_invariant_two_dimensional_subspace(self):
        moments = {key: (np.zeros(3), np.diag([4., 2., 1.]), 10) for key in ['VB', 'IBL', 'Pooled']}
        moments['VC'] = (np.zeros(3), np.diag([2., 4., 1.]), 10)
        _, directions, _ = pca_geometry(moments, components=[1, 2])
        one, two = [row for row in directions if row['pair'] == 'VB–VC']
        self.assertEqual(one['subspace_overlap'], 0)
        self.assertEqual(two['subspace_overlap'], 1)
        self.assertAlmostEqual(one['left_pcs_relative_to_right_best'], .5)

    def test_pooled_pc1_distinguishes_dataset_offsets_from_within_variance(self):
        moments = {key: (np.array([offset, 0.]), np.eye(2), 10)
                   for key, offset in [('VB', -3.), ('VC', 0.), ('IBL', 3.)]}
        moments['Pooled'] = (np.zeros(2), np.diag([7., 1.]), 30)
        geometry, _, fraction = pca_geometry(moments, components=[1])
        self.assertAlmostEqual(fraction, 6 / 7)
        for row in geometry[:3]:
            self.assertAlmostEqual(row['pooled_pc1_variance_fraction'], .5)
        self.assertAlmostEqual(geometry[-1]['pooled_pc1_variance_fraction'], 7 / 8)


if __name__ == '__main__':
    unittest.main()
