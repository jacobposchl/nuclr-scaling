"""NumPy-only controls for the single and joint cloud comparison."""
import unittest
import numpy as np

from scripts.compare_joint_cell_geometry import contrast, projection, parameters


class GeometryTest(unittest.TestCase):
    def test_multiclass_contrast_matches_score_difference(self):
        head = dict(classes=np.array(["PV", "SST", "VIP"]), coef=np.array([[0, 3], [1, 1], [4, 5]]),
                    intercept=np.array([1., 0., -3.]), offsets=np.array([2., 1., 2.]))
        x = np.array([[1., 0.], [2., -5.], [-1., 2.]])
        w, b = parameters(head)
        axis, offset = contrast(head, "SST", "VIP")
        scores = x @ w.T + b
        np.testing.assert_allclose(5*(x @ axis + offset), scores[:, 2] - scores[:, 1])
        np.testing.assert_allclose(axis, [.6, .8])

    def test_binary_ties_and_threshold_independence(self):
        head = dict(classes=np.array(["A", "B"]), coef=np.array([[2., 0.]]),
                    intercept=np.array([-3.]), offsets=np.zeros(2))
        x = np.array([[0., 0.], [2., 30.], [2., 1.], [4., 0.]])
        def values():
            return projection(x, np.array(list("AABB")), "A", "B", *contrast(head, "A", "B"))
        first = values()
        self.assertAlmostEqual(first["auc"], .875)
        self.assertAlmostEqual(first["standardized_gap"], 2.)
        head["offsets"][1] = 5.
        self.assertAlmostEqual(values()["auc"], first["auc"])
        self.assertAlmostEqual(values()["standardized_gap"], first["standardized_gap"])
        self.assertNotEqual(values()["boundary_from_midpoint_sd"], first["boundary_from_midpoint_sd"])

    def test_wrong_orientation_is_not_flipped(self):
        x = np.array([3., 4., 1., 2.])[:, None]
        result = projection(x, np.array(list("AABB")), "A", "B", np.ones(1), 0.)
        self.assertEqual(result["auc"], 0.)
        self.assertAlmostEqual(result["standardized_gap"], -4.)
