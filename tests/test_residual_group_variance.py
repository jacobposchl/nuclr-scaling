import unittest
import numpy as np

from src.artifacts.residual_group_variance import categorical_variance


class GroupVarianceTests(unittest.TestCase):
    def test_balanced_group_variance_and_invariance(self):
        group = np.repeat(['a', 'b'], 4)
        values = np.array([-3, -1, -3, -1, 1, 3, 1, 3], dtype=float)[:, None]
        result = categorical_variance(values, [group])
        self.assertAlmostEqual(result['explained_fraction'], .8)
        shifted = categorical_variance(np.column_stack((values, 2 * values)) + 13, [group])
        self.assertAlmostEqual(shifted['explained_fraction'], .8)

    def test_additive_groups_capture_independent_offsets(self):
        animal = np.repeat([0, 1], 4)
        region = np.tile([0, 0, 1, 1], 2)
        noise = np.tile([-1, 1], 4)
        values = (2 * animal + 3 * region + noise)[:, None]
        joint = categorical_variance(values, [animal, region])
        self.assertEqual(joint['rank'], 3)
        self.assertAlmostEqual(joint['explained_fraction'], 3.25 / 4.25)
