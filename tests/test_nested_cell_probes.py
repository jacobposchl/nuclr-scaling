import contextlib
import io
import unittest

import numpy as np

from src.artifacts.nested_cell_probes import (
    candidate_grid, evaluate_nested_probes, fit_candidate, inner_animal_folds,
)


class NestedCellProbeTests(unittest.TestCase):
    def test_inner_splits_hold_out_whole_animals_and_keep_all_training_classes(self):
        animals = np.repeat(np.arange(18), 5)
        labels = (animals % 3).astype(str)
        folds, _ = inner_animal_folds(labels, animals, 3, 42)
        seen = []
        for train, test in folds:
            self.assertFalse(set(animals[train]) & set(animals[test]))
            self.assertEqual(set(labels[train]), set(labels))
            seen.extend(test)
        np.testing.assert_array_equal(np.sort(seen), np.arange(len(labels)))

    def test_balanced_group_fallback_preserves_animals_and_training_classes(self):
        animals = np.repeat(np.arange(18), 5)
        labels = (animals % 3).astype(str)
        folds, seed = inner_animal_folds(labels, animals, 3, 42, strategy='balanced')
        repeat, repeated_seed = inner_animal_folds(labels, animals, 3, 42, strategy='balanced')
        self.assertEqual(seed, repeated_seed)
        seen = []
        for (train, test), (_, repeated_test) in zip(folds, repeat):
            self.assertFalse(set(animals[train]) & set(animals[test]))
            self.assertEqual(set(labels[train]), set(labels))
            np.testing.assert_array_equal(test, repeated_test)
            seen.extend(test)
        np.testing.assert_array_equal(np.sort(seen), np.arange(len(labels)))

    def test_spherical_lda_is_equal_prior_nearest_centroid(self):
        rng = np.random.default_rng(5)
        labels = (np.arange(150) % 3).astype(str)
        values = rng.normal(size=(150, 9)) * np.arange(1, 10) + labels.astype(int)[:, None]
        for scaling in ('common', 'feature'):
            candidate = dict(family='lda', kind='fixed', strength=1., scaling=scaling, name='spherical')
            model, mean, scale = fit_candidate(values[:100], labels[:100], candidate)
            train, test = (values[:100] - mean) / scale, (values[100:] - mean) / scale
            centroids = np.array([train[labels[:100] == c].mean(axis=0) for c in model.classes_])
            expected = model.classes_[np.sum((test[:, None, :] - centroids[None, :, :]) ** 2, axis=2).argmin(axis=1)]
            np.testing.assert_array_equal(model.predict(test), expected)

    def test_warm_logistic_path_matches_cold_fits(self):
        rng = np.random.default_rng(81)
        labels = np.tile(np.array(['A', 'B', 'C']), 60)
        values = rng.normal(size=(180, 8)) + (np.arange(180) % 3)[:, None] * .2
        for scaling in ('common', 'feature'):
            warm = None
            for strength in (.001, .1, 10.):
                candidate = dict(name='logistic', family='logistic', scaling=scaling, strength=strength)
                cold, mean, scale = fit_candidate(values, labels, candidate)
                warm, _, _ = fit_candidate(values, labels, candidate, initial_model=warm)
                normalized = (values - mean) / scale
                np.testing.assert_array_equal(cold.predict(normalized), warm.predict(normalized))
                np.testing.assert_allclose(cold.predict_proba(normalized), warm.predict_proba(normalized), atol=2e-6)

    def test_multiclass_readouts_reproduce_all_held_out_predictions(self):
        rng = np.random.default_rng(71)
        animals = np.repeat(np.arange(15), 12).astype(str)
        labels = np.tile(np.array(['A', 'B', 'C']), 60)
        folds = animals.astype(int) % 5
        means = rng.normal(size=(3, 8))
        values = means[np.arange(180) % 3] + rng.normal(size=(180, 8))
        candidates = candidate_grid([.1, 1.], [.1])
        for candidate in candidates:
            candidate['tolerance'] = 1e-5
        with contextlib.redirect_stdout(io.StringIO()):
            predictions, probabilities, records, archive = evaluate_nested_probes(
                values, labels, animals, folds, candidates, refit_tolerance=1e-7)
        self.assertEqual(len(records['selection']), 25)
        for fold in range(5):
            test = folds == fold
            classes = archive[f'fold{fold}_classes']
            for name in predictions:
                scores = values[test] @ archive[f'fold{fold}_{name}_weights'].T
                scores += archive[f'fold{fold}_{name}_intercept']
                np.testing.assert_array_equal(classes[scores.argmax(axis=1)], predictions[name][test])
                np.testing.assert_allclose(probabilities[name][test].sum(axis=1), 1, atol=1e-12)
                self.assertTrue(np.isfinite(probabilities[name][test]).all())

    def test_outer_test_values_and_labels_cannot_change_selection_or_readout(self):
        rng = np.random.default_rng(31)
        animals = np.repeat(np.arange(20), 8)
        labels = (animals % 2).astype(str).astype(object)
        animals = animals.astype(str).astype(object)
        animal_numbers = animals.astype(int)
        folds = animal_numbers % 5
        values = rng.normal(size=(len(labels), 12)) + labels.astype(int)[:, None] * np.arange(12) / 12
        candidates = candidate_grid([.1, 1.], [.01, 1.])
        with contextlib.redirect_stdout(io.StringIO()):
            predictions, probabilities, records, archive = evaluate_nested_probes(
                values, labels, animals, folds, candidates, folds_to_run=[0], warm_start_search=True, refit_tolerance=1e-7)
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **archive)
        buffer.seek(0)
        with np.load(buffer, allow_pickle=False) as saved:
            for key in archive:
                np.testing.assert_array_equal(saved[key], archive[key])
        changed = values.copy()
        changed[folds == 0] += rng.normal(size=12) * 100
        changed_labels = labels.copy()
        changed_labels[folds == 0] = (1 - labels[folds == 0].astype(int)).astype(str)
        with contextlib.redirect_stdout(io.StringIO()):
            _, _, modified, new_archive = evaluate_nested_probes(
                changed, changed_labels, animals, folds, candidates, folds_to_run=[0], warm_start_search=True, refit_tolerance=1e-7)
        for name in archive:
            np.testing.assert_array_equal(archive[name], new_archive[name])
        self.assertEqual(records['inner_scores'], modified['inner_scores'])
        self.assertEqual(records['inner_assignments'], modified['inner_assignments'])
        for original, other in zip(records['selection'], modified['selection']):
            for field in ('candidate', 'inner_balanced_accuracy', 'training_balanced_accuracy'):
                self.assertEqual(original[field], other[field])
        scores = {r['name']: r['balanced_accuracy'] for r in records['inner_scores'] if r['inner_fold'] == -1}
        chosen = next(r for r in records['selection'] if r['model'] == 'nested_best')
        self.assertEqual(chosen['inner_balanced_accuracy'], max(scores.values()))
        for name, predicted in predictions.items():
            test = folds == 0
            weights, intercept = archive[f'fold0_{name}_weights'], archive[f'fold0_{name}_intercept']
            raw_scores = values[test] @ weights.T + intercept
            expected = archive['fold0_classes'][(raw_scores[:, 0] > 0).astype(int)]
            np.testing.assert_array_equal(predicted[test], expected)
            np.testing.assert_allclose(probabilities[name][test].sum(axis=1), 1, atol=1e-12)
            self.assertTrue(np.all(predicted[~test] == ''))


if __name__ == '__main__':
    unittest.main()
