"""Separate cell-type geometry, readout transport, and decision-boundary changes."""

import itertools

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from .brain_region_decoding import animal_folds
from .epoch_subspace_probes import align_epochs, aligned_values, isotropic_probe
from .region_probe_directions import fit_region_readout


def class_score_parameters(model):
    """Represent binary and multiclass LDA as centered class-specific linear scores."""
    weights, intercept = model.coef_.copy(), model.intercept_.copy()
    if len(weights) == 1:
        return np.vstack((-weights / 2, weights / 2)), np.r_[-intercept / 2, intercept / 2]
    return weights - weights.mean(axis=0), intercept - intercept.mean()


def variance_components(values, animals):
    """Exact neuron-weighted decomposition of finite-cohort within-class scatter."""
    center = values.mean(axis=0)
    total = np.mean(np.sum((values - center) ** 2, axis=1))
    within = 0.
    for animal in np.unique(animals):
        members = values[animals == animal]
        within += np.sum((members - members.mean(axis=0)) ** 2)
    within /= len(values)
    return total, within, max(0., total - within)


def describe_cell_geometry(matrices, selected, labels, animals, archive, ranks):
    """Descriptive matched-cell geometry; these summaries do not fit a decoder."""
    epochs = sorted(matrices)
    endpoint = epochs[-1]
    basis = archive[f'e{endpoint}_directions']
    result = []
    pairs = list(itertools.combinations(np.unique(labels), 2))
    for epoch in epochs:
        aligned_epoch = epochs[1] if epoch == epochs[0] else epoch
        alignment = {name: archive[f'e{aligned_epoch}_{name}'] for name in ('means', 'scales', 'rotation')}
        values = aligned_values(matrices[epoch][selected], alignment, int(epoch != epochs[0])) @ basis
        spaces = [('full', values)]
        for rank in ranks:
            spaces.extend([(f'changed{rank}', values[:, :rank]), (f'remaining{rank}', values[:, rank:])])
        for space, features in spaces:
            for negative, positive in pairs:
                negative_values, positive_values = features[labels == negative], features[labels == positive]
                negative_scatter = variance_components(negative_values, animals[labels == negative])
                positive_scatter = variance_components(positive_values, animals[labels == positive])
                separation = np.sum((positive_values.mean(axis=0) - negative_values.mean(axis=0)) ** 2)
                pooled = (negative_scatter[0] + positive_scatter[0]) / 2
                ratio = separation / pooled if pooled > 0 else (np.inf if separation > 0 else np.nan)
                result.append(dict(epoch=epoch, subspace=space, dimensions=features.shape[1],
                    negative=negative, positive=positive, centroid_distance_squared=float(separation),
                    pooled_within_class_scatter=float(pooled), separation_to_scatter=float(ratio),
                    negative_scatter=float(negative_scatter[0]), positive_scatter=float(positive_scatter[0]),
                    negative_within_animal=float(negative_scatter[1]), positive_within_animal=float(positive_scatter[1]),
                    negative_between_animal=float(negative_scatter[2]), positive_between_animal=float(positive_scatter[2]),
                    negative_neurons=len(negative_values), positive_neurons=len(positive_values),
                    negative_animals=len(np.unique(animals[labels == negative])),
                    positive_animals=len(np.unique(animals[labels == positive]))))
    return result


def summarize_contrast(scores, labels, negative, positive, weights=None):
    """Signed separation and class variability for a fixed, oriented contrast."""
    if weights is None:
        weights = np.ones(len(scores))
    means, variances, recalls = [], [], []
    for label in (negative, positive):
        take = labels == label
        weight = weights[take]
        if weight.sum() == 0:
            return None
        values = scores[take]
        mean = np.average(values, weights=weight)
        means.append(mean)
        variances.append(np.average((values - mean) ** 2, weights=weight))
        recalls.append(np.average(values > 0 if label == positive else values <= 0, weights=weight))
    gap = means[1] - means[0]
    pooled_sd = np.sqrt(np.mean(variances))
    return dict(negative_mean=float(means[0]), positive_mean=float(means[1]),
        negative_sd=float(np.sqrt(variances[0])), positive_sd=float(np.sqrt(variances[1])),
        mean_gap=float(gap), pooled_sd=float(pooled_sd), dprime=float(gap / pooled_sd),
        midpoint=float(np.mean(means)), negative_recall=float(recalls[0]), positive_recall=float(recalls[1]),
        balanced_accuracy=float(np.mean(recalls)),
        auc=float(roc_auc_score(labels == positive, scores, sample_weight=weights)))


def evaluate_cell_readouts(matrices, rows, selected, labels, fit_selected):
    """Train all transformations on training animals and export held-out score margins."""
    epochs = sorted(matrices)
    early = epochs[0]
    classes = np.unique(labels)
    animals = np.array([row['subject_uid'] for row in rows])
    groups = animals[selected]
    class_basis, _ = np.linalg.qr(np.eye(len(classes))[:, 1:] - np.eye(len(classes))[:, :1])
    folds = animal_folds(labels, groups)
    predictions, contrasts, directions, training = [], [], [], []
    archive = {}
    for fold, (train, test) in enumerate(folds):
        held_out = np.unique(groups[test])
        fit = fit_selected[~np.isin(animals[fit_selected], held_out)]
        print(f'  Cell diagnostics: animal fold {fold + 1}/5', flush=True)
        native = {epoch: fit_region_readout(values[selected[train]], labels[train], classes)
                  for epoch, values in matrices.items()}
        early_weights, early_intercept = class_score_parameters(native[early])
        teacher_scores = matrices[early][fit] @ early_weights.T + early_intercept
        archive[f'fold{fold}_held_out_animals'] = held_out
        for epoch in epochs:
            x = matrices[epoch][selected]
            native_weights, native_intercept = class_score_parameters(native[epoch])
            params = {'native': (native_weights, native_intercept)}
            if epoch == early:
                centered = matrices[early][fit] - matrices[early][fit].mean(axis=0)
                scale = np.sqrt(np.sum(centered ** 2) / len(fit))
                rotation = np.eye(x.shape[1])
                params.update(aligned_early=(early_weights, early_intercept),
                              recovered_early=(early_weights, early_intercept))
            else:
                alignment = align_epochs(matrices[early][fit], matrices[epoch][fit])
                scale = alignment['scales'][1]
                rotation = alignment['rotation']
                frozen_weights = early_weights @ rotation.T * alignment['scales'][0] / scale
                frozen_intercept = (early_intercept + alignment['means'][0] @ early_weights.T
                                    - alignment['means'][1] @ frozen_weights.T)
                recovery = LinearRegression().fit(matrices[epoch][fit], teacher_scores)
                params.update(aligned_early=(frozen_weights, frozen_intercept),
                              recovered_early=(recovery.coef_, recovery.intercept_))
                archive.update({f'fold{fold}_e{epoch}_{name}': alignment[name]
                                for name in ('means', 'scales', 'rotation')})
            recovered_weights, recovered_intercept = params['recovered_early']
            low_features = (x @ recovered_weights.T + recovered_intercept) @ class_basis
            low_probe = isotropic_probe(low_features[train], labels[train])
            low_weights, low_intercept = class_score_parameters(low_probe)
            params['recovered_refit'] = (low_weights @ class_basis.T @ recovered_weights,
                                       low_intercept + recovered_intercept @ class_basis @ low_weights.T)
            for name, (weights, intercept) in params.items():
                scores = x @ weights.T + intercept
                predicted = classes[scores.argmax(axis=1)]
                training.append(dict(fold=fold, epoch=epoch, model=name,
                    train_balanced_accuracy=float(balanced_accuracy_score(labels[train], predicted[train])),
                    train_neurons=len(train), fit_neurons=len(fit), fit_animals=len(np.unique(animals[fit]))))
                key = f'fold{fold}_e{epoch}_{name}'
                archive.update({f'{key}_weights': weights, f'{key}_intercept': intercept})
                for i in test:
                    own = np.flatnonzero(classes == labels[i])[0]
                    margin = scores[i, own] - np.max(np.delete(scores[i], own))
                    predictions.append(dict(unit_uid=rows[selected[i]]['unit_uid'], animal=groups[i],
                        fold=fold, epoch=epoch, model=name, true_label=labels[i], predicted=predicted[i],
                        true_class_margin=float(margin)))
                for a, b in itertools.combinations(range(len(classes)), 2):
                    contrast = weights[b] - weights[a]
                    norm = np.linalg.norm(contrast)
                    pair_scores = scores[:, b] - scores[:, a]
                    pooled_sd = np.sqrt(np.mean([np.var(pair_scores[train][labels[train] == classes[c]]) for c in (a, b)]))
                    if pooled_sd <= 0 or norm <= 0:
                        raise ValueError('Degenerate cell contrast')
                    for i in test[np.isin(labels[test], classes[[a, b]])]:
                        contrasts.append(dict(unit_uid=rows[selected[i]]['unit_uid'], animal=groups[i],
                            fold=fold, epoch=epoch, model=name, negative=classes[a], positive=classes[b],
                            true_label=labels[i], standardized_margin=float(pair_scores[i] / pooled_sd),
                            geometric_margin=float(pair_scores[i] / (norm * scale))))
                    early_contrast = early_weights[b] - early_weights[a]
                    aligned_contrast = contrast @ rotation
                    direct_contrast = native_weights[b] - native_weights[a]
                    directions.append(dict(fold=fold, epoch=epoch, model=name, negative=classes[a], positive=classes[b],
                        cosine_with_aligned_early=float(np.dot(aligned_contrast, early_contrast)
                            / (np.linalg.norm(aligned_contrast) * np.linalg.norm(early_contrast))),
                        cosine_with_native=float(np.dot(contrast, direct_contrast) / (norm * np.linalg.norm(direct_contrast))),
                        geometric_weight_norm=float(norm * scale)))
    return dict(predictions=predictions, contrasts=contrasts, directions=directions, training=training), archive
