import contextlib
import io
import unittest

import numpy as np

from src.artifacts.epoch_subspace_probes import contrast_scores, isotropic_probe
from src.artifacts.epoch_task_subspaces import (
    class_moments, evaluate_task_subspaces, hybrid_moments, moment_probe,
    orthogonal_span, projection_geometry, transformed_moments,
)


class EpochTaskSubspaceTests(unittest.TestCase):
    def test_moment_probe_matches_sklearn_binary_and_multiclass(self):
        rng = np.random.default_rng(41)
        for classes in (2, 4):
            labels = np.arange(210) % classes
            x = rng.normal(size=(210, 13)) * np.arange(1, 14) + labels[:, None]
            model = isotropic_probe(x, labels)
            weights, intercept = moment_probe(class_moments(x, labels))
            scores = x @ weights + intercept
            actual = scores[:, 1:] - scores[:, :1] if classes == 2 else scores - scores.mean(axis=1, keepdims=True)
            np.testing.assert_allclose(actual, contrast_scores(model, x), atol=1e-10)

    def test_removal_and_hybrid_moments_match_explicit_data(self):
        rng = np.random.default_rng(18)
        x = rng.normal(size=(180, 15))
        y = x @ rng.normal(size=(15, 15)) + .3 * rng.normal(size=x.shape)
        labels = np.arange(180) % 3
        basis = orthogonal_span(rng.normal(size=(15, 4)))
        complement = np.linalg.svd(basis.T, full_matrices=True)[2][4:].T
        stats = class_moments(y, labels)
        removed = transformed_moments(stats, basis, 'remove')
        weights, intercept = moment_probe(removed)
        removed_values = y - (y @ basis) @ basis.T
        scores = removed_values @ weights + intercept
        expected = contrast_scores(isotropic_probe(y @ complement, labels), y @ complement)
        np.testing.assert_allclose(scores - scores.mean(axis=1, keepdims=True), expected, atol=1e-10)
        joint = class_moments(np.column_stack((x, y)), labels)
        for destination in (0, 1):
            for strength in (.5, 1., 2.):
                source_values, destination_values = (x, y) if destination else (y, x)
                hybrid = destination_values + strength * ((source_values - destination_values) @ basis) @ basis.T
                actual = hybrid_moments(joint, basis, destination, strength)
                explicit = class_moments(hybrid, labels)
                np.testing.assert_allclose(actual['means'], explicit['means'], atol=1e-12)
                np.testing.assert_allclose(actual['covariance'], explicit['covariance'], atol=1e-12)

    def test_geometry_distinguishes_signal_shrinkage_from_noise_growth(self):
        rng = np.random.default_rng(71)
        labels = np.arange(1000) % 2
        x = rng.normal(size=(1000, 2))
        x[:, 0] += 4 * labels
        base = projection_geometry(x[:500], x[500:], labels[:500], labels[500:])
        scaled = projection_geometry(x[:500] / 2, x[500:] / 2, labels[:500], labels[500:])
        self.assertAlmostEqual(scaled['crossvalidated_signal'] / base['crossvalidated_signal'], .25)
        self.assertAlmostEqual(scaled['within_class_scatter'] / base['within_class_scatter'], .25)
        self.assertAlmostEqual(scaled['signal_to_scatter'], base['signal_to_scatter'])

    def test_known_disjoint_signal_restoration_recovers_only_cell_task(self):
        rng = np.random.default_rng(59)
        cell = rng.integers(0, 2, 1600)
        region = rng.integers(0, 2, 1600)
        noise = rng.normal(size=(1600, 8))
        early, late = noise.copy(), noise.copy()
        early[:, 0] += 3 * (2 * cell - 1)
        late[:, 0] += .3 * (2 * cell - 1)
        early[:, 1] += .3 * (2 * region - 1)
        late[:, 1] += 3 * (2 * region - 1)
        basis = np.eye(8)[:, :1]
        restored = late + ((early - late) @ basis) @ basis.T
        changes = []
        for labels in (cell, region):
            joint = class_moments(np.column_stack((early[:800], late[:800])), labels[:800])
            w, b = moment_probe(hybrid_moments(joint, basis))
            after = ((restored[800:] @ w + b).argmax(axis=1) == labels[800:]).mean()
            w, b = moment_probe(class_moments(late[:800], labels[:800]))
            before = ((late[800:] @ w + b).argmax(axis=1) == labels[800:]).mean()
            changes.append(after - before)
        self.assertGreater(changes[0], .3)
        self.assertLess(abs(changes[1]), .02)

    def test_all_task_fits_exclude_every_held_out_animal(self):
        rng = np.random.default_rng(9)
        animals = np.repeat(np.arange(25), 12)
        x = rng.normal(size=(300, 12))
        labels_all = np.tile(np.arange(3), 100)
        x[:, :3] += np.eye(3)[labels_all]
        y = x @ (np.eye(12) + .1 * rng.normal(size=(12, 12))) + .1 * rng.normal(size=x.shape)
        rows = [dict(subject_uid=str(a), firing_rate_hz=1.) for a in animals]
        selected = dict(cell_type=np.arange(0, 240, 2), brain_region=np.arange(300))
        labels = {task: labels_all[take].astype(str) for task, take in selected.items()}
        with contextlib.redirect_stdout(io.StringIO()):
            predictions, tables, archive, folds = evaluate_task_subspaces(
                {5: x, 20: y}, rows, selected, labels, random_repeats=1, folds_to_run=[0])
        changed = y.copy()
        changed[folds == 0] += rng.normal(size=12) * 100
        with contextlib.redirect_stdout(io.StringIO()):
            _, _, modified, _ = evaluate_task_subspaces(
                {5: x, 20: changed}, rows, selected, labels, random_repeats=1, folds_to_run=[0])
        for name in archive:
            np.testing.assert_array_equal(archive[name], modified[name])
        cell, region = archive['fold0_cell_exclusive'], archive['fold0_region_union']
        np.testing.assert_allclose(cell.T @ region, 0, atol=1e-12)
        for task, take in selected.items():
            for predicted in predictions[task].values():
                self.assertTrue(np.all(predicted[folds[take] == 0] != ''))
                self.assertTrue(np.all(predicted[folds[take] != 0] == ''))


if __name__ == '__main__':
    unittest.main()
