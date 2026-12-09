import unittest
import numpy as np
from scripts.analyze_vc_global_local import spectrum, subspace_scores, paired_summary
from scripts.compare_vc_embedding_similarity import linear_cka


class GeometryDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(100, 8))
        self.u = np.linalg.qr(x - x.mean(axis=0))[0]

    def scores(self, x, y, rank):
        xc, sx, vx = spectrum(x)
        yc, sy, vy = spectrum(y)
        return subspace_scores(xc, yc, sx, sy, vx, vy, rank)

    def test_same_space_different_variances(self):
        x = self.u[:, :4] * [10, 3, 2, 1]
        y = self.u[:, :4] * [1, 2, 3, 10]
        weighted, equal, _ = self.scores(x, y, 4)
        self.assertLess(weighted, .1)
        self.assertAlmostEqual(equal, 1, places=10)
        self.assertAlmostEqual(weighted, linear_cka(x, y), places=10)

    def test_orthogonal_spaces(self):
        weighted, equal, _ = self.scores(self.u[:, :4], self.u[:, 4:], 4)
        self.assertAlmostEqual(weighted, 0, places=10)
        self.assertAlmostEqual(equal, 0, places=10)

    def test_partial_shared_space(self):
        _, equal, _ = self.scores(self.u[:, :4], self.u[:, 2:6], 4)
        self.assertAlmostEqual(equal, .5, places=10)

    def test_different_feature_width_and_rotation(self):
        rng = np.random.default_rng(8)
        rotation = np.linalg.qr(rng.normal(size=(7, 4)))[0]
        x = self.u[:, :4] * [4, 3, 2, 1]
        weighted, equal, rank = self.scores(x, x @ rotation.T + 3, 7)
        self.assertEqual(rank, 4)
        self.assertAlmostEqual(weighted, 1, places=10)
        self.assertAlmostEqual(equal, 1, places=10)

    def test_paired_bootstrap_constant_change(self):
        result = paired_summary([1, 2, 3], [1.5, 2.5, 3.5])
        self.assertEqual(result['delta'], .5)
        self.assertEqual(result['delta_ci_low'], .5)
        self.assertEqual(result['delta_ci_high'], .5)
        self.assertEqual(result['increasing'], 3)

    def test_constrained_neighbors_against_brute_force(self):
        from scripts.analyze_vc_neighbor_context import constrained_neighbors
        rng = np.random.default_rng(91)
        x = rng.normal(size=(30, 8))
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        sessions = np.repeat(np.arange(3), 10)
        queries = np.array([0, 13, 28])
        result = constrained_neighbors(x, queries, sessions, k=4)
        for constraint, neighbors in result.items():
            for q, actual in zip(queries, neighbors):
                candidates = [i for i in range(len(x)) if i != q and
                    ((sessions[i] == sessions[q]) == (constraint == 'within_recording'))]
                expected = sorted(candidates, key=lambda i: -float(x[q] @ x[i]))[:4]
                np.testing.assert_array_equal(actual, expected)


if __name__ == '__main__': unittest.main()
