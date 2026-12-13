import unittest

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold

from src.artifacts.iterative_ccf_removal import evaluate_coordinate_path, iterative_removal_path
from src.artifacts.region_removed_probes import coefficient_nullspace


class IterativeCCFRemovalTests(unittest.TestCase):
    def test_compressed_sequence_matches_explicit_refitting_and_keeps_old_probes_removed(self):
        rng = np.random.default_rng(59)
        x = rng.normal(size=(400, 13)) @ rng.normal(size=(13, 13))
        y = x @ rng.normal(size=(13, 3)) + rng.normal(size=(400, 3))
        path = list(iterative_removal_path(x, y, max_rounds=3))
        explicit_basis = np.eye(13)
        old_weights = []
        for row, basis, weights, mean, target_mean, dropped in path:
            explicit = LinearRegression().fit(x @ explicit_basis, y)
            np.testing.assert_allclose(basis @ basis.T, explicit_basis @ explicit_basis.T, atol=1e-10)
            np.testing.assert_allclose((x - mean) @ weights.T + target_mean,
                                       explicit.predict(x @ explicit_basis), atol=1e-10)
            np.testing.assert_allclose(basis.T @ basis, np.eye(basis.shape[1]), atol=1e-12)
            for old in old_weights:
                np.testing.assert_allclose(old @ basis, 0, atol=1e-10)
            old_weights.append(weights)
            self.assertEqual(row['dimensions'], 13 - 3 * row['round'])
            explicit_basis = explicit_basis @ coefficient_nullspace(explicit.coef_)
        self.assertTrue(np.all(np.diff([state[0]['variance_retained'] for state in path]) <= 0))

    def test_stops_at_first_original_variance_threshold_and_handles_last_dimension(self):
        rng = np.random.default_rng(21)
        x = rng.normal(size=(100, 7)) * np.arange(1, 8)
        y = rng.normal(size=(100, 3))
        geometry = x * np.arange(7, 0, -1)
        path = list(iterative_removal_path(x, y, geometry_values=geometry, variance_target=.1))
        self.assertLessEqual(path[-1][0]['variance_retained'], .1)
        self.assertGreater(path[-2][0]['variance_retained'], .1)
        for row, basis, *_ in path:
            expected = np.var(geometry @ basis, axis=0).sum() / np.var(geometry, axis=0).sum()
            self.assertAlmostEqual(row['variance_retained'], expected)
        exhausted = list(iterative_removal_path(x, y))
        self.assertEqual(exhausted[-1][0]['dimensions'], 0)
        self.assertEqual(exhausted[-1][0]['removed_this_round'], 1)
        self.assertEqual(exhausted[-1][0]['stop_reason'], 'no_dimensions')

    def test_constant_target_does_not_remove_numerical_directions(self):
        rng = np.random.default_rng(1)
        path = list(iterative_removal_path(rng.normal(size=(50, 8)), np.zeros((50, 3)), variance_target=.1))
        self.assertEqual(len(path), 1)
        self.assertEqual(path[0][0]['stop_reason'], 'no_linear_signal')
        self.assertEqual(path[0][0]['dimensions'], 8)

    def test_held_out_changes_cannot_change_that_folds_removal_sequence(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=(150, 10)) @ rng.normal(size=(10, 10))
        y = x @ rng.normal(size=(10, 3)) + rng.normal(size=(150, 3))
        animals = np.repeat(np.arange(15), 10)
        scores, folds, archive = evaluate_coordinate_path(x, y, animals, 2)
        train, test = list(GroupKFold(5).split(x, groups=animals))[0]
        changed_x, changed_y = x.copy(), y.copy()
        changed_x[test] += 100
        changed_y[test] -= 500
        _, _, modified = evaluate_coordinate_path(changed_x, changed_y, animals, 2)
        for key in ('mean', 'target_mean', 'final_basis', 'readouts', 'removed_directions'):
            np.testing.assert_array_equal(archive[f'fold0_{key}'], modified[f'fold0_{key}'])
        self.assertEqual(len(scores), 3)
        self.assertEqual(len(folds), 15)
        for round_index, score in enumerate(scores):
            predictions = np.empty_like(y)
            for fold in range(5):
                held_out = archive['fold_ids'] == fold
                predictions[held_out] = ((x[held_out] - archive[f'fold{fold}_mean'])
                    @ archive[f'fold{fold}_readouts'][round_index].T + archive[f'fold{fold}_target_mean'])
            expected = r2_score(y, predictions, multioutput='raw_values')
            np.testing.assert_allclose([score[f'{axis}_r2'] for axis in ('ap', 'dv', 'ml')], expected)


if __name__ == '__main__':
    unittest.main()
