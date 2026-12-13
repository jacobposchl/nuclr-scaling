"""Readouts and geometry for the VIS-only Allen replication study."""

from itertools import combinations
import warnings

import numpy as np
from scipy.linalg import null_space
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from scripts.analyze_vb_information_retention import geometry
from scripts.tune_allen_logistic_thresholds import tune_offsets


def logistic(x, y, inverse_penalty=1.0):
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        model = LogisticRegression(C=inverse_penalty, class_weight=None,
            solver='newton-cg', max_iter=1000, tol=1e-4).fit(x, y)
    if model.n_iter_.max() >= 1000:
        raise ValueError('Logistic regression did not converge')
    return model


def head(model):
    return dict(coef=model.coef_, intercept=model.intercept_, classes=model.classes_)


def logits(x, readout):
    values = x @ readout['coef'].T + readout['intercept']
    return np.column_stack((np.zeros(len(x)), values[:, 0])) if len(readout['classes']) == 2 else values


def fit_tuned_logistic(x, y, folds, penalties):
    """Select C and offsets using pretraining-animal OOF balanced accuracy."""
    classes = np.unique(y)
    encoded = np.searchsorted(classes, y)
    candidates, oof_values, offsets = [], [], []
    if np.any(folds < 0):
        raise ValueError('Every training neuron must have an animal-held-out fold')
    for penalty in penalties:
        oof = np.full((len(x), len(classes)), np.nan)
        for fold in np.unique(folds):
            train, valid = folds != fold, folds == fold
            model = logistic(x[train], y[train], penalty)
            np.testing.assert_array_equal(model.classes_, classes)
            oof[valid] = logits(x[valid], head(model))
        offset, objective, _ = tune_offsets(oof, encoded, list(range(len(classes))))
        candidates.append(dict(C=float(penalty), oof_balanced_accuracy=objective))
        oof_values.append(oof)
        offsets.append(offset)
    best = max(row['oof_balanced_accuracy'] for row in candidates)
    tied = [i for i, row in enumerate(candidates)
            if np.isclose(row['oof_balanced_accuracy'], best, atol=1e-12, rtol=0)]
    chosen = min(tied, key=lambda i: candidates[i]['C'])
    tuned = logistic(x, y, candidates[chosen]['C'])
    return head(tuned), offsets[chosen], candidates, chosen, np.array(oof_values), np.array(offsets)


def fit_variants(x, y, folds, penalties):
    tuned, offset, candidates, chosen, oof, offsets = fit_tuned_logistic(x, y, folds, penalties)
    default = tuned if candidates[chosen]['C'] == 1 else head(logistic(x, y))
    # Empirical priors retain the default readout's class-prior convention.
    lda = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto').fit(x, y)
    models = dict(default=default, tuned=tuned, lda=head(lda))
    return models, offset, candidates, chosen, oof, offsets


def evaluate(y, predicted, animals, classes, repeats=2000):
    matrix = confusion_matrix(y, predicted, labels=classes)
    precision, recall, f1, support = precision_recall_fscore_support(
        y, predicted, labels=classes, zero_division=0)
    present = support > 0
    eval_classes = classes[present]
    subjects, groups = np.unique(animals, return_inverse=True)
    totals = np.zeros((len(subjects), len(eval_classes)))
    correct = np.zeros_like(totals)
    encoded = np.searchsorted(eval_classes, y)
    np.add.at(totals, (groups, encoded), 1)
    np.add.at(correct, (groups, encoded), y == predicted)
    rng = np.random.default_rng(42)
    if np.all((totals > 0).sum(1) == 1):
        # Cell-type animals carry one genotype: preserve class support per draw.
        draws = np.zeros(repeats)
        for c in range(len(eval_classes)):
            selected = totals[:, c] > 0
            n = int(selected.sum())
            weights = rng.multinomial(n, np.full(n, 1 / n), repeats)
            draws += (weights @ correct[selected, c]) / (weights @ totals[selected, c]) / len(eval_classes)
    else:
        weights = rng.multinomial(len(subjects), np.full(len(subjects), 1 / len(subjects)), repeats)
        denominator = weights @ totals
        valid = (denominator > 0).all(1)
        if valid.sum() < repeats // 2:
            raise ValueError('Insufficient bootstrap draws containing all region classes')
        draws = ((weights[valid] @ correct) / denominator[valid]).mean(1)
    low, high = np.quantile(draws, [.025, .975])
    metrics = dict(balanced_accuracy=float(recall[present].mean()), macro_f1=float(f1[present].mean()),
                   ci_low=float(low), ci_high=float(high), bootstrap_draws=len(draws))
    per_class = [dict(cell_type=str(c), precision=float(p), recall=float(r), f1=float(f),
                      neurons=int(n)) for c, p, r, f, n in zip(classes, precision, recall, f1, support) if n > 0]
    return metrics, per_class, matrix, draws


def pair_directions(coefficients):
    weights = np.vstack((np.zeros_like(coefficients), coefficients)) if len(coefficients) == 1 else coefficients
    directions = np.array([weights[j] - weights[i] for i, j in combinations(range(len(weights)), 2)])
    norms = np.linalg.norm(directions, axis=1, keepdims=True)
    if np.any(norms < 1e-14):
        raise ValueError('Undefined decoder direction')
    return directions / norms


def cloud_geometry(x, y, samples):
    within, matched, between = [], [], []
    classes = np.unique(y)
    minimum = min(int(np.sum(y == c)) for c in classes)
    if minimum < 2:
        raise ValueError('Cloud geometry needs at least two neurons per class')
    means, variances = {}, {}
    for c in classes:
        group = x[y == c]
        stats = geometry(group)
        means[c], variances[c] = group.mean(0), stats['total_variance']
        within.append(dict(cell_type=str(c), neurons=len(group), **stats))
        if len(group) > minimum:
            # Identical row order and seed produce fixed subsets across epochs.
            rng = np.random.default_rng(42)
            for repeat in range(samples):
                subset = rng.choice(len(group), minimum, replace=False)
                matched.append(dict(cell_type=str(c), repeat=repeat, neurons=minimum,
                                    **geometry(group[subset])))
    for a, b in combinations(classes, 2):
        distance = float(np.linalg.norm(means[b] - means[a]))
        pooled = .5 * (variances[a] + variances[b])
        if pooled <= 0:
            raise ValueError('Zero within-class variance')
        between.append(dict(pair=f'{a}–{b}', centroid_distance=distance,
                            normalized_centroid_distance=distance / np.sqrt(pooled)))
    return within, matched, between


def sequential_removal(training, train_y, query, truth, animals, folder, folds, penalties, repeats,
                       directions):
    """Re-tune each probe on pretrain animals and remove its contrast span."""
    if not isinstance(directions, int) or not 0 < directions < training.shape[1]:
        raise ValueError('Removal directions must be a positive integer below the embedding dimension')
    basis = np.eye(training.shape[1])
    classes = np.unique(train_y)
    denominators = {split: geometry(values)['total_variance']
                    for split, values in [('pretrain', training), ('eval', query)]}
    records, removed = [], []
    while True:
        count = training.shape[1] - basis.shape[1]
        if basis.shape[1]:
            readout, offset, candidates, chosen, oof, offsets = fit_tuned_logistic(
                training @ basis, train_y, folds, penalties)
            prediction = classes[(logits(query @ basis, readout) + offset).argmax(1)]
            weights = readout['coef'] if len(classes) == 2 else readout['coef'] - readout['coef'].mean(0)
            _, singular, vectors = np.linalg.svd(weights, full_matrices=False)
            # Rank must not depend on the coefficient scale set by regularization.
            rank = int(np.sum(singular > singular[0] * 1e-10))
            current = vectors[:min(rank, directions - count)]
            np.savez_compressed(folder / f'removal_{count:03d}_head.npz',
                                basis=basis, **readout, offsets=offset,
                                selected_C=candidates[chosen]['C'], prediction=prediction)
            np.savez_compressed(folder / f'removal_{count:03d}_tuning.npz',
                logits=oof, offsets=offsets, truth=train_y, classes=classes, folds=folds,
                penalties=penalties, selected=chosen,
                candidate_balanced_accuracy=[r['oof_balanced_accuracy'] for r in candidates])
            selection = dict(selected_C=candidates[chosen]['C'],
                             tuning_balanced_accuracy=candidates[chosen]['oof_balanced_accuracy'])
        else:
            # The intercept-only classifier has exactly chance balanced accuracy.
            prediction = np.full(len(truth), classes[np.argmax([(train_y == c).sum() for c in classes])])
            rank = 0
            selection = dict(selected_C=None, tuning_balanced_accuracy=None)
        stats, _, _, draws = evaluate(truth, prediction, animals, classes, repeats)
        row = dict(directions_removed=count, remaining_dimensions=basis.shape[1],
                   **selection, **stats)
        for split, values in [('pretrain', training), ('eval', query)]:
            row[split + '_variance_retained'] = geometry(values @ basis)['total_variance'] / denominators[split]
        records.append(row)
        np.savez_compressed(folder / f'removal_{count:03d}_predictions.npz',
                            truth=truth, prediction=prediction, animals=animals, bootstrap=draws)
        print(f'Removal {folder.parent.name}/{folder.name}: {count} directions, balanced accuracy {stats["balanced_accuracy"]:.3f}', flush=True)
        if count == directions:
            break
        if rank == 0:
            raise ValueError(f'Zero decoder contrast rank after {count} directions; cannot reach {directions}')
        removed.extend((basis @ current.T).T)
        basis = basis @ null_space(current)
        np.testing.assert_allclose(basis.T @ basis, np.eye(basis.shape[1]), atol=1e-10)
        np.testing.assert_allclose(np.array(removed) @ basis, 0, atol=1e-10)
    for split in denominators:
        values = [r[split + '_variance_retained'] for r in records]
        if np.any(np.diff(values) > 1e-10):
            raise ValueError('Variance increased under orthogonal projection')
    np.save(folder / 'removed_directions.npy', np.asarray(removed).reshape(-1, training.shape[1]))
    return records
