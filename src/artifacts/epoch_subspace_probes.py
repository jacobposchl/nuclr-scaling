"""Animal-held-out tests of geometric drift and biological readout recovery."""

import numpy as np
from sklearn.covariance import OAS
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LinearRegression
from sklearn.metrics import balanced_accuracy_score, r2_score, recall_score

from .brain_region_decoding import animal_folds, paired_animal_bootstrap
from .region_probe_directions import fit_region_readout


def align_epochs(early, late):
    """Remove translation, uniform scale, and rotation before finding drift PCs."""
    early, late = np.asarray(early, dtype=float), np.asarray(late, dtype=float)
    if (early.shape != late.shape or early.ndim != 2 or len(early) < 2
            or not np.isfinite(early).all() or not np.isfinite(late).all()):
        raise ValueError('Expected matched finite neuron-by-feature matrices')
    means = np.array([early.mean(axis=0), late.mean(axis=0)])
    centered = [early - means[0], late - means[1]]
    scales = np.array([np.sqrt(np.sum(x ** 2) / len(x)) for x in centered])
    if np.any(scales <= 0):
        raise ValueError('Cannot align a constant embedding')
    x, y = [values / scale for values, scale in zip(centered, scales)]
    u, _, vt = np.linalg.svd(y.T @ x, full_matrices=False)
    rotation = u @ vt
    delta = y @ rotation - x
    eigenvalues, directions = np.linalg.eigh(delta.T @ delta / len(delta))
    return dict(means=means, scales=scales, rotation=rotation,
                eigenvalues=np.maximum(eigenvalues[::-1], 0), directions=directions[:, ::-1])


def aligned_values(values, alignment, side):
    centered = (values - alignment['means'][side]) / alignment['scales'][side]
    return centered if side == 0 else centered @ alignment['rotation']


def isotropic_probe(values, labels):
    """OAS shrinks toward a spherical covariance, preserving rotation invariance."""
    return LinearDiscriminantAnalysis(solver='lsqr', covariance_estimator=OAS(),
        priors=np.full(len(np.unique(labels)), 1 / len(np.unique(labels)))).fit(values, labels)


def contrast_scores(model, values):
    scores = np.asarray(model.decision_function(values))
    return scores[:, None] if scores.ndim == 1 else scores - scores.mean(axis=1, keepdims=True)


def labels_from_scores(scores, classes):
    return classes[(scores[:, 0] > 0).astype(int)] if scores.shape[1] == 1 else classes[scores.argmax(axis=1)]


def readout_basis(model, scale, rotation=None):
    weights = model.coef_.copy() * scale
    if len(weights) > 1:
        weights -= weights.mean(axis=0)
    if rotation is not None:
        weights = weights @ rotation
    _, singular, vt = np.linalg.svd(weights, full_matrices=False)
    rank = np.count_nonzero(singular > singular[0] * max(weights.shape) * np.finfo(float).eps)
    return vt[:rank].T


def evaluate_epoch_subspaces(matrices, rows, selected, labels, fit_selected, ranks, seed):
    """Fit every alignment, drift basis, probe, and recovery map inside animal folds."""
    epochs = sorted(matrices)
    early_epoch, late_epoch = epochs[0], epochs[-1]
    dimensions = matrices[early_epoch].shape[1]
    if not ranks or any(not 0 < k < dimensions for k in ranks):
        raise ValueError('Subspace ranks must be between one and dimension minus one')
    animals = np.array([row['subject_uid'] for row in rows])
    groups = animals[selected]
    classes = np.unique(labels)
    folds = animal_folds(labels, groups)
    predictions, specs, archive = {}, {}, {}
    fold_ids = np.full(len(selected), -1, dtype=int)
    diagnostics, overlaps = [], []

    def record(name, predicted, test, epoch, method, representation, rank=0):
        if name not in predictions:
            predictions[name] = np.empty(len(selected), dtype=labels.dtype)
            specs[name] = dict(model=name, epoch=epoch, method=method,
                               representation=representation, rank=rank)
        predictions[name][test] = predicted

    for fold, (train, test) in enumerate(folds):
        print(f'    animal fold {fold + 1}/5', flush=True)
        held_out = np.unique(groups[test])
        fit = fit_selected[~np.isin(animals[fit_selected], held_out)]
        if set(groups[train]) & set(held_out) or np.any(np.isin(animals[fit], held_out)):
            raise ValueError('Animal leakage in probe or alignment fitting')
        fold_ids[test] = fold
        native = {}
        for epoch in epochs:
            x = matrices[epoch][selected]
            native[epoch] = fit_region_readout(x[train], labels[train], classes)
            for method, model in [('original_lda', native[epoch]), ('isotropic_lda', isotropic_probe(x[train], labels[train]))]:
                record(f'{method}_e{epoch}', model.predict(x[test]), test, epoch, method, 'full')

        alignment = align_epochs(matrices[early_epoch][fit], matrices[late_epoch][fit])
        directions = alignment['directions']
        aligned = [aligned_values(matrices[epoch][selected], alignment, side)
                   for side, epoch in enumerate((early_epoch, late_epoch))]
        changed = [values @ directions for values in aligned]
        random_basis, _ = np.linalg.qr(np.random.default_rng(seed + fold).normal(size=(dimensions, dimensions)))
        random_features = [values @ random_basis for values in aligned]
        readouts = [readout_basis(native[early_epoch], alignment['scales'][0]),
                    readout_basis(native[late_epoch], alignment['scales'][1], alignment['rotation'])]
        shared_readout_overlap = float(np.sum((readouts[0].T @ readouts[1]) ** 2) / readouts[0].shape[1])
        for k in ranks:
            for representation, features in (
                    ('changed', [v[:, :k] for v in changed]),
                    ('remaining', [v[:, k:] for v in changed]),
                    ('random', [v[:, :k] for v in random_features])):
                for epoch, x in zip((early_epoch, late_epoch), features):
                    model = isotropic_probe(x[train], labels[train])
                    record(f'{representation}{k}_e{epoch}', model.predict(x[test]), test,
                           epoch, 'isotropic_lda', representation, k)
            # Replace the changing coordinates with this same neuron's E5 values.
            # Fresh probes test accessibility after this representation intervention.
            for representation, features in [('restore_changed', changed), ('restore_random', random_features)]:
                hybrid = np.column_stack((features[0][:, :k], features[1][:, k:]))
                model = isotropic_probe(hybrid[train], labels[train])
                record(f'{representation}{k}_e{late_epoch}', model.predict(hybrid[test]), test,
                       late_epoch, 'isotropic_lda', representation, k)
            overlaps.append(dict(fold=fold, rank=k,
                change_energy_fraction=float(alignment['eigenvalues'][:k].sum() / alignment['eigenvalues'].sum()),
                early_readout_fraction=float(np.sum((directions[:, :k].T @ readouts[0]) ** 2) / readouts[0].shape[1]),
                late_readout_fraction=float(np.sum((directions[:, :k].T @ readouts[1]) ** 2) / readouts[1].shape[1]),
                early_late_readout_overlap=shared_readout_overlap))

        for source, target in ((early_epoch, late_epoch), (late_epoch, early_epoch)):
            original = native[source]
            target_scores = contrast_scores(original, matrices[source][fit])
            recovery = LinearRegression().fit(matrices[target][fit], target_scores)
            predicted_scores = recovery.predict(matrices[target][selected[test]])
            expected_scores = contrast_scores(original, matrices[source][selected[test]])
            record(f'recover_e{source}_from_e{target}', labels_from_scores(predicted_scores, original.classes_),
                   test, target, 'readout_recovery', f'recover_e{source}')
            diagnostics.append(dict(fold=fold, source_epoch=source, target_epoch=target,
                fit_neurons=len(fit), fit_animals=len(np.unique(animals[fit])),
                heldout_score_r2=float(r2_score(expected_scores, predicted_scores, multioutput='variance_weighted'))))
            key = f'fold{fold}_recover_e{source}_from_e{target}'
            archive.update({f'{key}_coef': recovery.coef_, f'{key}_intercept': recovery.intercept_})
        archive.update({f'fold{fold}_means': alignment['means'], f'fold{fold}_scales': alignment['scales'],
            f'fold{fold}_rotation': alignment['rotation'],
            f'fold{fold}_change_directions': directions[:, :max(ranks)],
            f'fold{fold}_change_eigenvalues': alignment['eigenvalues'],
            f'fold{fold}_random_directions': random_basis[:, :max(ranks)],
            f'fold{fold}_held_out_animals': held_out})
    if np.any(fold_ids < 0):
        raise ValueError('Missing held-out predictions')
    metrics, recalls = [], []
    for name, predicted in predictions.items():
        metrics.append(dict(**specs[name], neurons=len(labels), animals=len(np.unique(groups)),
            classes=len(classes), chance=1 / len(classes),
            balanced_accuracy=float(balanced_accuracy_score(labels, predicted))))
        for label, score in zip(classes, recall_score(labels, predicted, labels=classes, average=None, zero_division=0)):
            recalls.append(dict(**specs[name], label=label, recall=float(score),
                neurons=int(np.sum(labels == label)), animals=len(np.unique(groups[labels == label]))))
    comparisons = [(f'{method}_e{early_epoch}', f'{method}_e{late_epoch}', 'epoch_change')
                   for method in ('original_lda', 'isotropic_lda')]
    for k in ranks:
        comparisons.extend((f'{representation}{k}_e{early_epoch}', f'{representation}{k}_e{late_epoch}',
                            f'{representation}{k}_epoch_change') for representation in ('changed', 'remaining', 'random'))
        comparisons += [(f'isotropic_lda_e{late_epoch}', f'restore_changed{k}_e{late_epoch}', f'restore_changed{k}'),
                        (f'isotropic_lda_e{late_epoch}', f'restore_random{k}_e{late_epoch}', f'restore_random{k}'),
                        (f'restore_random{k}_e{late_epoch}', f'restore_changed{k}_e{late_epoch}', f'restore_changed{k}_vs_random')]
    comparisons += [(f'original_lda_e{late_epoch}', f'recover_e{early_epoch}_from_e{late_epoch}', 'recovery_gain'),
                    (f'original_lda_e{early_epoch}', f'recover_e{early_epoch}_from_e{late_epoch}', 'recovery_vs_early'),
                    (f'original_lda_e{early_epoch}', f'recover_e{late_epoch}_from_e{early_epoch}', 'reverse_recovery_gain')]
    differences = []
    for baseline, candidate, comparison in comparisons:
        low, high = paired_animal_bootstrap(labels, groups, predictions[baseline], predictions[candidate])
        differences.append(dict(comparison=comparison, baseline=baseline, candidate=candidate,
            change_pp=100 * (balanced_accuracy_score(labels, predictions[candidate])
                             - balanced_accuracy_score(labels, predictions[baseline])),
            bootstrap_low_pp=100 * float(low), bootstrap_high_pp=100 * float(high)))
    records = [dict(unit_uid=rows[i]['unit_uid'], animal=groups[j], true_label=labels[j], fold=int(fold_ids[j]),
                    **{name: values[j] for name, values in predictions.items()}) for j, i in enumerate(selected)]
    return dict(metrics=metrics, class_recall=recalls, paired_differences=differences,
                recovery=diagnostics, readout_overlap=overlaps), records, archive
