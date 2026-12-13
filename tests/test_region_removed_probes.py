import unittest

import numpy as np

from src.artifacts.region_removed_probes import (
    describe_geometry, evaluate_remaining, fit_heldout_removal, region_nullspace,
)


class RegionRemovedProbeTests(unittest.TestCase):
    def test_multiclass_score_differences_are_removed_without_removing_common_score(self):
        rng = np.random.default_rng(12)
        weights = np.column_stack([np.eye(3), np.zeros((3, 4))])
        basis = region_nullspace(weights)
        self.assertEqual(basis.shape, (7, 5))
        np.testing.assert_allclose(basis.T @ basis, np.eye(5), atol=1e-12)
        translated_basis = region_nullspace(5 * weights + rng.normal(size=(1, 7)))
        np.testing.assert_allclose(basis @ basis.T, translated_basis @ translated_basis.T, atol=1e-12)
        projected = rng.normal(size=(40, 7)) @ basis @ basis.T
        scores = projected @ weights.T
        np.testing.assert_allclose(scores - scores[:, :1], 0, atol=1e-12)
        # Information in a direction independent of the region scores is preserved.
        independent = np.eye(7)[-1]
        np.testing.assert_allclose(basis @ basis.T @ independent, independent, atol=1e-12)

    def test_binary_probe_removes_its_one_stored_score_difference(self):
        weights = np.array([[1., 2., 0., 0.]])
        basis = region_nullspace(weights)
        self.assertEqual(basis.shape, (4, 3))
        np.testing.assert_allclose(weights @ basis, 0, atol=1e-12)
        np.testing.assert_allclose(region_nullspace(np.zeros((3, 4))), np.eye(4))
        with self.assertRaisesRegex(ValueError, 'finite'):
            region_nullspace([[np.nan]])
        with self.assertRaisesRegex(ValueError, 'every embedding'):
            region_nullspace([[1.]])

    def test_test_animal_values_and_labels_cannot_influence_removal(self):
        rng = np.random.default_rng(18)
        groups = np.repeat(np.arange(10), 12)
        labels = np.tile(np.arange(3), 40)
        values = rng.normal(size=(120, 7)) + np.eye(3, 7)[labels]
        held_out = groups == 2
        mean, basis, model = fit_heldout_removal(values, labels, groups, [2])
        changed_values, changed_labels = values.copy(), labels.copy()
        changed_values[held_out] += 10000
        changed_labels[held_out] = (labels[held_out] + 1) % 3
        new_mean, new_basis, new_model = fit_heldout_removal(changed_values, changed_labels, groups, [2])
        np.testing.assert_array_equal(mean, new_mean)
        np.testing.assert_array_equal(basis, new_basis)
        np.testing.assert_array_equal(model.coef_, new_model.coef_)
        np.testing.assert_allclose(mean, values[~held_out].mean(axis=0))
        with self.assertRaisesRegex(ValueError, 'No animals'):
            fit_heldout_removal(values, labels, groups, np.arange(10))

    def test_region_missing_from_training_animals_is_rejected(self):
        rng = np.random.default_rng(4)
        labels = np.repeat(np.arange(3), 20)
        with self.assertRaisesRegex(ValueError, 'missing'):
            fit_heldout_removal(rng.normal(size=(60, 5)), labels, labels, [2])

    def test_geometry_uses_original_variance_denominator(self):
        values = np.array([[3., 0.], [-3., 0.], [0., 1.], [0., -1.]])
        basis = np.array([[0.], [1.]])
        geometry, spectra = describe_geometry(values, basis, 42)
        remaining = next(row for row in geometry if row['representation'] == 'region_removed')
        self.assertAlmostEqual(remaining['variance_retained'], .1)
        self.assertAlmostEqual(remaining['participation_ratio'], 1)
        self.assertEqual(remaining['dimensions'], 1)
        self.assertAlmostEqual(sum(row['original_variance_fraction'] for row in spectra
                                   if row['representation'] == 'region_removed'), .1)

    def test_all_tasks_have_matched_predictions_and_exclude_cell_test_animals(self):
        rng = np.random.default_rng(23)
        groups = np.repeat(np.arange(15), 12)
        regions = np.tile(np.arange(3), 60)
        values = rng.normal(size=(180, 7)) + np.eye(3, 7)[regions]
        rows = [dict(subject_uid=str(groups[i]), unit_uid=str(i), brain_region=str(regions[i]),
                     firing_rate_hz=float(np.exp(values[i, -1])), cell_type=str((i // 3) % 3))
                for i in range(len(values))]
        # Half the region-fit cohort has no downstream cell label; those test-animal
        # neurons must still be excluded from fitting the cell-task removal.
        cells = np.flatnonzero(np.arange(len(values)) % 2 == 0)
        metrics, folds, predictions, differences, projections = evaluate_remaining(
            values, rows, np.arange(len(values)), regions, cells, 42)
        self.assertEqual(len(metrics), 9)
        self.assertEqual(len(folds), 45)
        self.assertEqual(len(differences), 4)
        self.assertEqual(len(predictions), len(values) * 2 + len(cells))
        for task in ['brain_region', 'cell_type', 'firing_rate_hz']:
            records = [row for row in predictions if row['task'] == task]
            self.assertEqual(len({row['unit_uid'] for row in records}), len(records))
            for fold in range(5):
                key = f'{task}_fold{fold}'
                test_animals = projections[f'{key}_held_out_animals']
                train = ~np.isin(groups.astype(str), test_animals)
                np.testing.assert_allclose(projections[f'{key}_mean'], values[train].mean(axis=0))
                self.assertEqual(projections[f'{key}_basis'].shape, projections[f'{key}_random_basis'].shape)
                self.assertEqual({row['animal'] for row in records if row['fold'] == fold}, set(test_animals))


if __name__ == '__main__':
    unittest.main()
