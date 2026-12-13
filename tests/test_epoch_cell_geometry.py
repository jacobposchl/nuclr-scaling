import contextlib
import io
import unittest

import numpy as np

from src.artifacts.epoch_cell_geometry import (
    class_score_parameters, describe_cell_geometry, evaluate_cell_readouts,
    summarize_contrast, variance_components,
)
from src.artifacts.epoch_subspace_probes import isotropic_probe


class EpochCellGeometryTests(unittest.TestCase):
    def test_binary_and_multiclass_scores_preserve_predictions(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(90, 8))
        for classes in (2, 3):
            labels = np.arange(90) % classes
            probe = isotropic_probe(x, labels)
            weights, intercept = class_score_parameters(probe)
            scores = x @ weights.T + intercept
            np.testing.assert_allclose(scores.sum(axis=1), 0, atol=1e-12)
            np.testing.assert_array_equal(probe.classes_[scores.argmax(axis=1)], probe.predict(x))

    def test_variance_decomposition_and_signal_noise_changes(self):
        x = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]], dtype=float)
        labels = np.array(['a', 'a', 'b', 'b'])
        animals = np.array(['0', '1', '2', '3'])
        total, within, between = variance_components(x, np.array(['0', '0', '1', '1']))
        self.assertEqual((total, within, between), (2, 1, 1))
        later = x * [.5, 2]
        archive = {'e20_means': np.zeros((2, 2)), 'e20_scales': np.ones(2),
                   'e20_rotation': np.eye(2), 'e20_directions': np.eye(2)}
        result = describe_cell_geometry({5: x, 20: later}, np.arange(4), labels, animals, archive, [1])
        full = [row for row in result if row['subspace'] == 'full']
        self.assertEqual(full[1]['centroid_distance_squared'] / full[0]['centroid_distance_squared'], .25)
        self.assertEqual(full[1]['pooled_within_class_scatter'] / full[0]['pooled_within_class_scatter'], 4)
        self.assertEqual(full[1]['separation_to_scatter'] / full[0]['separation_to_scatter'], 1/16)

    def test_rank_discrimination_is_preserved_when_boundary_moves(self):
        labels = np.array(['a', 'a', 'b', 'b'])
        values = np.array([-2., -1., 1., 2.])
        first = summarize_contrast(values, labels, 'a', 'b')
        shifted = summarize_contrast(values - 4, labels, 'a', 'b')
        self.assertEqual(first['auc'], shifted['auc'])
        self.assertEqual(first['dprime'], shifted['dprime'])
        self.assertEqual(first['positive_recall'], 1.)
        self.assertEqual(shifted['positive_recall'], 0.)
        weighted = summarize_contrast(values, labels, 'a', 'b', np.array([1, 2, 2, 1]))
        self.assertEqual(weighted['auc'], 1.)

    def test_transport_under_rotation_and_general_linear_change_excludes_held_out_animals(self):
        rng = np.random.default_rng(20)
        x = rng.normal(size=(240, 8))
        animals = np.repeat(np.arange(20), 12).astype(str)
        labels = np.tile(np.array(['a', 'b', 'c']), 80)
        x += np.eye(3, 8)[np.arange(240) % 3]
        rotation, _ = np.linalg.qr(rng.normal(size=(8, 8)))
        y = 3 * x @ rotation + 7
        z = y @ (np.eye(8) + .2 * rng.normal(size=(8, 8)))
        selected = np.arange(0, 240, 2)
        rows = [dict(subject_uid=animal, unit_uid=str(i)) for i, animal in enumerate(animals)]
        with contextlib.redirect_stdout(io.StringIO()):
            result, archive = evaluate_cell_readouts({5: x, 10: y, 20: z}, rows, selected,
                                                    labels[selected], np.arange(240))
        for fold in range(5):
            held = archive[f'fold{fold}_held_out_animals']
            train = ~np.isin(animals, held)
            np.testing.assert_allclose(archive[f'fold{fold}_e20_means'][0], x[train].mean(axis=0))
            ids = selected[np.isin(animals[selected], held)]
            early = x[ids] @ archive[f'fold{fold}_e5_native_weights'].T + archive[f'fold{fold}_e5_native_intercept']
            aligned = y[ids] @ archive[f'fold{fold}_e10_aligned_early_weights'].T + archive[f'fold{fold}_e10_aligned_early_intercept']
            recovered = z[ids] @ archive[f'fold{fold}_e20_recovered_early_weights'].T + archive[f'fold{fold}_e20_recovered_early_intercept']
            np.testing.assert_allclose(early, aligned, atol=1e-10)
            np.testing.assert_allclose(early, recovered, atol=1e-10)
        changed = z.copy()
        changed[np.isin(animals, archive['fold0_held_out_animals'])] += 100
        with contextlib.redirect_stdout(io.StringIO()):
            _, modified = evaluate_cell_readouts({5: x, 10: y, 20: changed}, rows, selected,
                                                labels[selected], np.arange(240))
        for key in archive:
            if key.startswith('fold0_'):
                np.testing.assert_array_equal(archive[key], modified[key])


if __name__ == '__main__':
    unittest.main()
