import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.artifacts.ccf_removed_probes import match_vc_coordinates
from src.artifacts.region_removed_probes import (
    coefficient_nullspace, evaluate_remaining, fit_heldout_removal,
)
from src.artifacts.store import file_digest
from src.datasets.ccf_coordinates import ALLEN_FIELDS


class CCFRemovedProbeTests(unittest.TestCase):
    def test_three_continuous_axes_are_removed_without_class_score_centering(self):
        coefficients = np.eye(3, 7)
        basis = coefficient_nullspace(coefficients)
        self.assertEqual(basis.shape, (7, 4))
        np.testing.assert_allclose(coefficients @ basis, 0, atol=1e-12)
        np.testing.assert_allclose(basis.T @ basis, np.eye(4), atol=1e-12)
        # Changing coordinate units or mixing invertible coordinate axes leaves
        # the removed subspace unchanged.
        transformed = np.array([[2., 1., 0.], [0., .5, 1.], [1., 0., 3.]]) @ coefficients
        other = coefficient_nullspace(transformed)
        np.testing.assert_allclose(basis @ basis.T, other @ other.T, atol=1e-12)
        dependent = coefficient_nullspace(np.array([[1., 0., 0.], [2., 0., 0.], [0., 0., 0.]]))
        self.assertEqual(dependent.shape, (3, 2))

    def test_held_out_coordinates_do_not_change_removal_and_independent_signal_survives(self):
        rng = np.random.default_rng(51)
        values = rng.normal(size=(120, 7))
        groups = np.repeat(np.arange(10), 12)
        coordinates = values[:, :3] @ np.diag([200., 300., 400.]) + [7000., 2500., 8000.]
        mean, basis, model = fit_heldout_removal(values, coordinates, groups, [1, 2], regression=True)
        modified_values, modified_coordinates = values.copy(), coordinates.copy()
        held_out = np.isin(groups, [1, 2])
        modified_values[held_out] += 10000
        modified_coordinates[held_out] = np.nan
        new_mean, new_basis, new_model = fit_heldout_removal(
            modified_values, modified_coordinates, groups, [1, 2], regression=True)
        np.testing.assert_array_equal(mean, new_mean)
        np.testing.assert_array_equal(basis, new_basis)
        np.testing.assert_array_equal(model.coef_, new_model.coef_)
        self.assertEqual(basis.shape, (7, 4))
        np.testing.assert_allclose(model.coef_ @ basis, 0, atol=1e-10)
        independent = np.eye(7)[-1]
        np.testing.assert_allclose(basis @ basis.T @ independent, independent, atol=1e-12)

    def test_metadata_matching_masks_missing_zero_and_out_of_bounds_coordinates(self):
        rows, annotations = [], []
        for i, coordinates in enumerate(([7000., 2000., 8000.], ['', '', ''], [0., 0., 0.], [13200., 100., 100.])):
            rows.append(dict(dataset_id='allen_visual_coding', unit_uid=f'vc/1/7%2F3%2F{100+i}',
                             probe_uid='vc/1/7', session_uid='vc/1', brain_region='VISp'))
            annotations.append(dict(unit_id=str(100+i), session_id='1', probe_id='7', probe_channel_number='3',
                                    ecephys_structure_acronym='VISp', **dict(zip(ALLEN_FIELDS, coordinates))))
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'annotations.csv'
            with path.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(annotations[0]))
                writer.writeheader()
                writer.writerows(annotations)
            path.with_name('source.json').write_text(json.dumps(dict(sha256=file_digest(path))))
            coordinates, valid, coverage = match_vc_coordinates(rows[::-1], path)
            np.testing.assert_array_equal(valid, [False, False, False, True])
            np.testing.assert_array_equal(coordinates[3], [7000., 2000., 8000.])
            self.assertTrue(np.isnan(coordinates[:3]).all())
            self.assertEqual({r['status'] for r in coverage}, {'ok', 'nonfinite', 'allen_zero_sentinel', 'outside_atlas_bounds'})
            wrong = [dict(rows[0], unit_uid='vc/1/7%2F4%2F100')]
            with self.assertRaisesRegex(ValueError, 'identity mismatch'):
                match_vc_coordinates(wrong, path)

    def test_missing_ccf_rows_stay_in_other_tasks_and_all_test_animal_rows_are_excluded(self):
        rng = np.random.default_rng(29)
        groups = np.repeat(np.arange(15), 12)
        regions = np.tile(np.arange(3), 60)
        values = rng.normal(size=(180, 7)) + np.eye(3, 7)[regions]
        coordinates = values[:, :3] * 100 + [7000., 2500., 8000.]
        coordinates[::9] = np.nan
        valid = np.isfinite(coordinates).all(axis=1)
        rows = [dict(subject_uid=str(groups[i]), unit_uid=str(i), brain_region=str(regions[i]),
                     firing_rate_hz=float(np.exp(values[i, -1])), cell_type=str((i // 3) % 3))
                for i in range(len(values))]
        selected = np.arange(len(values))
        cells = selected[::2]
        metrics, folds, predictions, differences, projections = evaluate_remaining(
            values, rows, selected, regions, cells, 42, ccf_coordinates=coordinates)
        self.assertEqual(len(metrics), 18)
        self.assertEqual(len(folds), 90)
        self.assertEqual(len(differences), 4)
        for task in {r['task'] for r in predictions}:
            records = [r for r in predictions if r['task'] == task]
            expected = set(map(str, selected[valid] if task.startswith('ccf_') else cells if task == 'cell_type' else selected))
            self.assertEqual({r['unit_uid'] for r in records}, expected)
            for fold in range(5):
                key = f'{task}_fold{fold}'
                held_out = projections[f'{key}_held_out_animals']
                train = valid & ~np.isin(groups.astype(str), held_out)
                np.testing.assert_allclose(projections[f'{key}_mean'], values[train].mean(axis=0))
                basis = projections[f'{key}_basis']
                self.assertEqual(basis.shape, (7, 4))
                self.assertEqual(basis.shape, projections[f'{key}_random_basis'].shape)
                np.testing.assert_allclose(projections[f'{key}_coefficients'] @ basis, 0, atol=1e-10)
                self.assertEqual(set(held_out), {r['animal'] for r in records if r['fold'] == fold})


if __name__ == '__main__':
    unittest.main()
