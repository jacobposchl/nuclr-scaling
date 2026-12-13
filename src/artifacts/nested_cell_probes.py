"""Linear probes with regularization selected inside animal folds."""

import warnings

import numpy as np
from sklearn.covariance import OAS
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold


def candidate_grid(shrinkages, inverse_penalties):
    # Deterministic ties favor stronger regularization, then common scaling.
    candidates = []
    for scaling in ('common', 'feature'):
        candidates.extend(dict(name=f'lda_{scaling}_{value:g}', family='lda', scaling=scaling,
                               kind='fixed', strength=float(value)) for value in sorted(shrinkages, reverse=True))
    candidates += [dict(name=f'lda_{kind}', family='lda', scaling='common', kind=kind, strength=None)
                   for kind in ('oas', 'auto')]
    for scaling in ('common', 'feature'):
        candidates.extend(dict(name=f'logistic_{scaling}_{value:g}', family='logistic', scaling=scaling,
                               kind='l2', strength=float(value)) for value in sorted(inverse_penalties))
    if len({c['name'] for c in candidates}) != len(candidates):
        raise ValueError('Candidate grid contains duplicate settings')
    return candidates


def inner_animal_folds(labels, animals, count, seed, strategy="stratified"):
    """Find training-complete folds using only the current outer-training data."""
    classes = set(labels)
    splitter = StratifiedGroupKFold if strategy == "stratified" else GroupKFold
    for attempt in range(100):
        folds = list(splitter(count, shuffle=True, random_state=seed + attempt).split(
            np.zeros(len(labels)), labels, animals))
        if all(set(labels[train]) == classes and min(np.sum(labels[train] == c) for c in classes) >= 2
               for train, _ in folds):
            if any(set(animals[train]) & set(animals[test]) for train, test in folds):
                raise ValueError('Animal leakage in inner validation')
            return folds, seed + attempt
    raise ValueError('Cannot construct inner folds containing every training class')


def fit_candidate(values, labels, candidate, max_iter=10000, initial_model=None):
    mean = values.mean(axis=0)
    if candidate['scaling'] == 'feature':
        scale = values.std(axis=0)
        scale[scale < np.finfo(float).eps] = 1.
    else:
        scale = np.full(values.shape[1], np.sqrt(np.mean((values - mean) ** 2)))
    if np.any(scale <= 0) or not np.isfinite(scale).all():
        raise ValueError('Invalid training-only embedding scale')
    normalized = (values - mean) / scale
    if candidate['family'] == 'lda':
        options = dict(solver='lsqr', priors=np.full(len(np.unique(labels)), 1 / len(np.unique(labels))))
        if candidate['kind'] == 'oas':
            options['covariance_estimator'] = OAS()
        else:
            options['shrinkage'] = 'auto' if candidate['kind'] == 'auto' else candidate['strength']
        model = LinearDiscriminantAnalysis(**options)
    else:
        model = initial_model if initial_model is not None else LogisticRegression(
            class_weight='balanced', solver='lbfgs', warm_start=True)
        model.set_params(C=candidate['strength'], tol=candidate.get('tolerance', 1e-7), max_iter=max_iter)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', ConvergenceWarning)
        model.fit(normalized, labels)
    if any(issubclass(w.category, ConvergenceWarning) for w in caught):
        raise RuntimeError(f"Logistic regression did not converge: {candidate['name']}")
    return model, mean, scale


def evaluate_nested_probes(values, labels, animals, fold_ids, candidates, inner_splits=3,
                           seed=42, folds_to_run=None, max_iter=10000, progress_label="", allow_balanced_fallback=False, refit_tolerance=None, warm_start_search=False):
    if values.ndim != 2 or not np.isfinite(values).all() or len(values) != len(labels):
        raise ValueError('Expected finite matched neuron embeddings and labels')
    classes = np.unique(labels)
    models = ['baseline_oas', 'baseline_auto', 'tuned_lda', 'tuned_logistic', 'nested_best']
    predictions = {name: np.full(len(labels), '', dtype=labels.dtype) for name in models}
    probabilities = {name: np.full((len(labels), len(classes)), np.nan) for name in models}
    records = {name: [] for name in ('inner_scores', 'selection', 'inner_assignments')}
    archive = {}
    outer_folds = np.unique(fold_ids) if folds_to_run is None else folds_to_run
    for outer in outer_folds:
        train = np.flatnonzero(fold_ids != outer)
        test = np.flatnonzero(fold_ids == outer)
        if set(animals[train]) & set(animals[test]) or set(labels[train]) != set(classes):
            raise ValueError('Invalid outer animal split')
        print(f'  {progress_label} outer fold {outer + 1}/5: tune {len(candidates)} candidates on {len(train)} neurons', flush=True)
        inner_strategy = 'stratified'
        try:
            inner_folds, inner_seed = inner_animal_folds(labels[train], animals[train], inner_splits, seed + int(outer) * 100)
        except ValueError:
            if not allow_balanced_fallback:
                raise
            inner_strategy = 'balanced_group_fallback'
            inner_folds, inner_seed = inner_animal_folds(labels[train], animals[train], inner_splits,
                seed + int(outer) * 100, strategy='balanced')
            print(f'    {progress_label} outer {outer + 1}: valid balanced-group inner split, seed {inner_seed}', flush=True)
        inner_predictions = {c['name']: np.full(len(train), '', dtype=labels.dtype) for c in candidates}
        for inner, (inside, validation) in enumerate(inner_folds):
            records['inner_assignments'].extend(dict(outer_fold=int(outer), inner_fold=inner, row=int(i)) for i in train[validation])
            warm_models = {}
            for candidate in candidates:
                initial = warm_models.get(candidate['scaling']) if warm_start_search and candidate['family'] == 'logistic' else None
                model, mean, scale = fit_candidate(values[train[inside]], labels[train[inside]], candidate, max_iter, initial_model=initial)
                if warm_start_search and candidate['family'] == 'logistic':
                    warm_models[candidate['scaling']] = model
                predicted = model.predict((values[train[validation]] - mean) / scale)
                inner_predictions[candidate['name']][validation] = predicted
                present = np.unique(labels[train[validation]])
                score = np.mean([np.mean(predicted[labels[train[validation]] == c] == c) for c in present])
                records['inner_scores'].append(dict(outer_fold=int(outer), inner_fold=inner,
                    **candidate, balanced_accuracy=float(score), validation_neurons=len(validation),
                    validation_animals=len(np.unique(animals[train[validation]])), validation_classes=len(present)))
            print(f'    {progress_label} outer {outer + 1}: inner fold {inner + 1}/{inner_splits} complete', flush=True)
        scores = {}
        for candidate in candidates:
            predicted = inner_predictions[candidate['name']]
            if np.any(predicted == ''):
                raise ValueError('Incomplete inner out-of-fold predictions')
            scores[candidate['name']] = balanced_accuracy_score(labels[train], predicted)
            records['inner_scores'].append(dict(outer_fold=int(outer), inner_fold=-1, **candidate,
                balanced_accuracy=float(scores[candidate['name']]), validation_neurons=len(train),
                validation_animals=len(np.unique(animals[train])), validation_classes=len(classes)))
        chosen = {f'tuned_{family}': max([c for c in candidates if c['family'] == family], key=lambda c: scores[c['name']])
                  for family in ('lda', 'logistic')}
        chosen['nested_best'] = max(candidates, key=lambda c: scores[c['name']])
        chosen.update({f'baseline_{kind}': next(c for c in candidates if c['name'] == f'lda_{kind}') for kind in ('oas', 'auto')})
        fitted = {}
        for name, candidate in chosen.items():
            if candidate['name'] not in fitted:
                refit_candidate = dict(candidate)
                if refit_tolerance is not None:
                    refit_candidate['tolerance'] = refit_tolerance
                fitted[candidate['name']] = fit_candidate(values[train], labels[train], refit_candidate, max_iter)
            model, mean, scale = fitted[candidate['name']]
            if not np.array_equal(model.classes_, classes):
                raise ValueError('Class order changed between folds')
            predictions[name][test] = model.predict((values[test] - mean) / scale)
            probabilities[name][test] = model.predict_proba((values[test] - mean) / scale)
            records['selection'].append(dict(outer_fold=int(outer), model=name, candidate=candidate['name'],
                family=candidate['family'], scaling=candidate['scaling'], kind=candidate['kind'], strength=candidate['strength'],
                inner_seed=inner_seed, inner_strategy=inner_strategy, inner_balanced_accuracy=float(scores[candidate['name']]),
                training_balanced_accuracy=float(balanced_accuracy_score(labels[train], model.predict((values[train] - mean) / scale))),
                test_balanced_accuracy=float(np.mean([np.mean(predictions[name][test][labels[test] == c] == c)
                                                    for c in np.unique(labels[test])])),
                train_neurons=len(train), train_animals=len(np.unique(animals[train])),
                test_neurons=len(test), test_animals=len(np.unique(animals[test]))))
            weights = model.coef_ / scale
            archive[f'fold{outer}_{name}_weights'] = weights
            archive[f'fold{outer}_{name}_intercept'] = model.intercept_ - weights @ mean
        archive[f'fold{outer}_classes'] = classes.astype(str)
        archive[f'fold{outer}_held_out_animals'] = np.unique(animals[test]).astype(str)
        print(f'    {progress_label} outer {outer + 1} selected: ' + ', '.join(f'{name}={chosen[name]["name"]}' for name in ('tuned_lda', 'tuned_logistic', 'nested_best')), flush=True)
    return predictions, probabilities, records, archive
