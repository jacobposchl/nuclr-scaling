import unittest

import numpy as np

from scripts.plot_probe_cosine_epochs import centered_weights, cosine_rows


class ProbeCosineTests(unittest.TestCase):
    def test_centering_removes_shared_score_component_and_preserves_decisions(self):
        rng = np.random.default_rng(42)
        weights = rng.normal(size=(6, 12))
        offsets = rng.normal(size=12) * 100
        x = rng.normal(size=(80, 12))
        intercept = rng.normal(size=6)
        np.testing.assert_allclose(centered_weights(weights + offsets), centered_weights(weights), atol=1e-13)
        np.testing.assert_array_equal((x @ weights.T + intercept).argmax(axis=1),
                                      (x @ centered_weights(weights).T + intercept).argmax(axis=1))

    def test_cosine_geometry_and_fold_broadcasting(self):
        x = np.array([[1., 0.], [0., 1.]])
        np.testing.assert_allclose(cosine_rows(x, x * 7), [1, 1])
        np.testing.assert_allclose(cosine_rows(x, -x), [-1, -1])
        np.testing.assert_allclose(cosine_rows(x, x[::-1]), [0, 0])
        np.testing.assert_allclose(cosine_rows(np.stack([x, -x]), x), [[1, 1], [-1, -1]])

    def test_invalid_directions_rejected(self):
        for invalid in (np.zeros((2, 3)), np.full((2, 3), np.nan)):
            with self.assertRaises(ValueError):
                cosine_rows(invalid, np.ones((2, 3)))


if __name__ == '__main__':
    unittest.main()
