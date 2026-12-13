import contextlib
import io
import unittest

import numpy as np
from sklearn.linear_model import LinearRegression

from src.artifacts.epoch_subspace_probes import (
    align_epochs, aligned_values, contrast_scores, evaluate_epoch_subspaces,
    isotropic_probe, labels_from_scores,
)


class EpochSubspaceChangeTests(unittest.TestCase):
    def test_alignment_removes_rotation_translation_and_uniform_scaling(self):
        rng = np.random.default_rng(41)
        x = rng.normal(size=(300, 12)) * np.arange(1, 13)
        rotation, _ = np.linalg.qr(rng.normal(size=(12, 12)))
        y = 4 * x @ rotation + rng.normal(size=12) * 100
        alignment = align_epochs(x, y)
        np.testing.assert_allclose(aligned_values(x, alignment, 0), aligned_values(y, alignment, 1), atol=1e-12)
        np.testing.assert_allclose(alignment['rotation'].T @ alignment['rotation'], np.eye(12), atol=1e-12)
        self.assertLess(alignment['eigenvalues'].sum(), 1e-25)

    def test_anisotropic_change_is_detected_but_old_readout_remains_linearly_recoverable(self):
        rng = np.random.default_rng(23)
        # Exactly spherical sample covariance makes the planted axis identifiable.
        noise = rng.normal(size=(500, 8))
        x, _ = np.linalg.qr(noise - noise.mean(axis=0))
        y = x.copy()
        y[:, 0] *= 5
        alignment = align_epochs(x, y)
        self.assertGreater(abs(alignment['directions'][0, 0]), .99)
        weights = rng.normal(size=(8, 3))
        recovery = LinearRegression().fit(y[:300], x[:300] @ weights)
        np.testing.assert_allclose(recovery.predict(y[300:]), x[300:] @ weights, atol=1e-12)
        collapsed = y.copy()
        collapsed[:, 0] = 0
        lost = LinearRegression().fit(collapsed[:300], x[:300, 0])
        self.assertGreater(np.mean((lost.predict(collapsed[300:]) - x[300:, 0]) ** 2), 1e-4)

    def test_isotropic_probe_preserves_scores_after_rotation(self):
        rng = np.random.default_rng(8)
        labels = np.tile(np.arange(3), 100)
        x = rng.normal(size=(300, 15)) + np.eye(3, 15)[labels]
        rotation, _ = np.linalg.qr(rng.normal(size=(15, 15)))
        first = isotropic_probe(x[:200], labels[:200])
        second = isotropic_probe(3 * x[:200] @ rotation + 8, labels[:200])
        np.testing.assert_allclose(contrast_scores(first, x[200:]),
                                   contrast_scores(second, 3 * x[200:] @ rotation + 8), atol=1e-10)
        np.testing.assert_array_equal(labels_from_scores(contrast_scores(first, x[200:]), first.classes_), first.predict(x[200:]))
        binary = isotropic_probe(x[:200], labels[:200] > 0)
        np.testing.assert_array_equal(labels_from_scores(contrast_scores(binary, x[200:]), binary.classes_), binary.predict(x[200:]))

    def test_full_workflow_uses_all_training_neurons_and_excludes_whole_test_animals(self):
        rng = np.random.default_rng(52)
        animals = np.repeat(np.arange(20), 12)
        labels_all = np.tile(np.arange(3), 80)
        x = rng.normal(size=(240, 10)) + np.eye(3, 10)[labels_all]
        y = x @ (np.eye(10) + .15 * rng.normal(size=(10, 10))) + .1 * rng.normal(size=x.shape)
        rows = [dict(subject_uid=str(animal), unit_uid=str(i)) for i, animal in enumerate(animals)]
        selected = np.arange(0, len(x), 2)
        labels = labels_all[selected]
        with contextlib.redirect_stdout(io.StringIO()):
            result, predictions, archive = evaluate_epoch_subspaces(
                {5: x, 20: y}, rows, selected, labels, np.arange(len(x)), [2, 4], 42)
        self.assertEqual(len(predictions), len(selected))
        self.assertEqual(len(result['metrics']), 22)
        self.assertEqual(len(result['recovery']), 10)
        for fold in range(5):
            held = archive[f'fold{fold}_held_out_animals']
            train = ~np.isin(animals.astype(str), held)
            np.testing.assert_allclose(archive[f'fold{fold}_means'][0], x[train].mean(axis=0))
            self.assertEqual(set(held), {row['animal'] for row in predictions if row['fold'] == fold})
            self.assertTrue(all(r['fit_neurons'] == train.sum() for r in result['recovery'] if r['fold'] == fold))
        held = archive['fold0_held_out_animals']
        changed = y.copy()
        changed[np.isin(animals.astype(str), held)] += 1000
        with contextlib.redirect_stdout(io.StringIO()):
            _, _, modified = evaluate_epoch_subspaces(
                {5: x, 20: changed}, rows, selected, labels, np.arange(len(x)), [2, 4], 42)
        for key in archive:
            if key.startswith('fold0_'):
                np.testing.assert_array_equal(archive[key], modified[key])


if __name__ == '__main__':
    unittest.main()
