"""Shared-animal task subspaces and matched-neuron epoch interventions."""

import numpy as np
from scipy import linalg
from sklearn.linear_model import LinearRegression

from .brain_region_decoding import animal_folds
from .epoch_subspace_probes import align_epochs, aligned_values


def orthogonal_span(values):
    u, singular, _ = np.linalg.svd(values, full_matrices=False)
    if not len(singular) or singular[0] == 0:
        return u[:, :0]
    return u[:, singular > singular[0] * max(values.shape) * np.finfo(float).eps]


def class_moments(values, labels):
    classes = np.unique(labels)
    means, covariances, counts = [], [], []
    for label in classes:
        x = values[labels == label]
        if len(x) < 2:
            raise ValueError('Need at least two training observations per class')
        means.append(x.mean(axis=0))
        centered = x - means[-1]
        covariances.append(centered.T @ centered / len(x))
        counts.append(len(x))
    return dict(classes=classes, means=np.array(means), covariance=np.array(covariances),
                counts=np.array(counts), dimensions=values.shape[1])


def moment_probe(stats):
    """Equal-prior sklearn OAS LDA from moments; supports ambient-space deletion."""
    means, counts = stats['means'], stats['counts']
    dimensions = stats['dimensions']
    if dimensions < 1:
        raise ValueError('Cannot fit a zero-dimensional representation')
    pooled = np.zeros_like(stats['covariance'][0])
    for covariance, count in zip(stats['covariance'], counts):
        mu = np.trace(covariance) / dimensions
        alpha = np.sum(covariance ** 2) / dimensions ** 2
        denominator = (count + 1) * (alpha - mu ** 2 / dimensions)
        shrinkage = 0. if dimensions == 1 else (1. if denominator <= 0 else min((alpha + mu ** 2) / denominator, 1.))
        pooled += (1 - shrinkage) * covariance / len(counts)
        # For deletion, means lie in the retained subspace. Adding ridge also
        # outside it changes no predictions and avoids a singular ambient solve.
        pooled.flat[::len(pooled) + 1] += shrinkage * mu / len(counts)
    weights = linalg.lstsq(pooled, means.T)[0]
    intercept = -.5 * np.sum(means * weights.T, axis=1)
    return weights, intercept


def transformed_moments(stats, basis, operation):
    means, covariance = stats['means'], stats['covariance']
    if operation == 'only':
        return dict(stats, means=means @ basis,
                    covariance=np.array([basis.T @ c @ basis for c in covariance]),
                    dimensions=basis.shape[1])
    if operation != 'remove':
        raise ValueError(operation)
    result = []
    for c in covariance:
        cb = c @ basis
        result.append(c - cb @ basis.T - basis @ cb.T + basis @ (basis.T @ cb) @ basis.T)
    return dict(stats, means=means - (means @ basis) @ basis.T,
                covariance=np.array(result), dimensions=stats['dimensions'] - basis.shape[1])


def hybrid_moments(joint, basis, destination=1, strength=1.):
    """Moments of destination + strength * (source - destination) projected on U."""
    d = joint['dimensions'] // 2
    source = 1 - destination
    a, b = slice(source * d, (source + 1) * d), slice(destination * d, (destination + 1) * d)
    means = joint['means'][:, b] + strength * ((joint['means'][:, a] - joint['means'][:, b]) @ basis) @ basis.T
    result = []
    for c in joint['covariance']:
        cross = (c[b, a] - c[b, b]) @ basis
        delta = c[a, a] + c[b, b] - c[a, b] - c[b, a]
        result.append(c[b, b] + strength * (cross @ basis.T + basis @ cross.T)
                      + strength ** 2 * basis @ (basis.T @ delta @ basis) @ basis.T)
    return dict(joint, means=means, covariance=np.array(result), dimensions=d)


def shared_animal_folds(rows, selected, labels, seed):
    """Keep original cell folds; balance remaining animals by region counts."""
    animals = np.array([r['subject_uid'] for r in rows])
    assignments = {}
    for fold, (_, test) in enumerate(animal_folds(labels['cell_type'], animals[selected['cell_type']])):
        assignments.update({animal: fold for animal in animals[selected['cell_type']][test]})
    region_indices = selected['brain_region']
    region_animals = animals[region_indices]
    classes = np.unique(labels['brain_region'])
    counts = {animal: np.array([np.sum((region_animals == animal) & (labels['brain_region'] == label))
                               for label in classes]) for animal in np.unique(animals)}
    loads = np.zeros((5, len(classes)))
    for animal, fold in assignments.items():
        loads[fold] += counts[animal]
    total = sum(counts.values())
    rng = np.random.default_rng(seed)
    remaining = rng.permutation([a for a in sorted(counts) if a not in assignments])
    remaining = sorted(remaining, key=lambda a: -np.sum(counts[a] / np.maximum(total, 1)))
    for animal in remaining:
        costs = []
        for fold in range(5):
            candidate = loads.copy()
            candidate[fold] += counts[animal]
            costs.append(np.sum(np.var(candidate / np.maximum(total, 1), axis=0)))
        fold = int(np.argmin(costs))
        assignments[animal] = fold
        loads[fold] += counts[animal]
    folds = np.array([assignments[a] for a in animals])
    for task, indices in selected.items():
        for fold in range(5):
            if set(labels[task][folds[indices] != fold]) != set(labels[task]):
                raise ValueError(f'{task}: shared training fold {fold} is missing a class')
    return folds


def projection_geometry(train, test, train_labels, test_labels):
    """Cross-animal centroid alignment plus held-out class-balanced scatter."""
    classes = np.intersect1d(np.unique(train_labels), np.unique(test_labels))
    classes = [c for c in classes if np.sum(test_labels == c) >= 2]
    if len(classes) < 2:
        return None
    early = np.array([train[train_labels == c].mean(axis=0) for c in classes])
    late = np.array([test[test_labels == c].mean(axis=0) for c in classes])
    early -= early.mean(axis=0)
    late -= late.mean(axis=0)
    within = np.mean([np.var(test[test_labels == c], axis=0, ddof=1).sum() for c in classes])
    signal = np.mean(np.sum(early * late, axis=1))
    return dict(classes=len(classes), crossvalidated_signal=float(signal),
                heldout_centroid_scatter=float(np.mean(np.sum(late ** 2, axis=1))),
                within_class_scatter=float(within), signal_to_scatter=float(signal / within),
                total_variance=float(np.var(test, axis=0, ddof=1).sum()))


def evaluate_task_subspaces(matrices, rows, selected, labels, random_repeats=3, seed=42, folds_to_run=None):
    epochs = sorted(matrices)
    early, late = epochs[0], epochs[-1]
    d = matrices[early].shape[1]
    folds = shared_animal_folds(rows, selected, labels, seed)
    animals = np.array([r['subject_uid'] for r in rows])
    positive = np.array([r['firing_rate_hz'] > 0 for r in rows])
    predictions = {task: {} for task in selected}
    tables = {name: [] for name in ('geometry', 'overlap', 'intervention_norms', 'basis_ranks')}
    archive = {}
    for fold in (range(5) if folds_to_run is None else folds_to_run):
        print(f'  Shared animal fold {fold + 1}/5: align epochs', flush=True)
        fit = positive & (folds != fold)
        if np.any(np.isin(animals[fit], animals[folds == fold])):
            raise ValueError('Animal leakage in alignment')
        aligned = {}
        for epoch in epochs:
            if epoch == early:
                mean = matrices[early][fit].mean(axis=0)
                scale = np.sqrt(np.mean(np.sum((matrices[early][fit] - mean) ** 2, axis=1)))
                aligned[epoch] = (matrices[epoch] - mean) / scale
            else:
                alignment = align_epochs(matrices[early][fit], matrices[epoch][fit])
                aligned[epoch] = aligned_values(matrices[epoch], alignment, 1)
                for name in ('means', 'scales', 'rotation'):
                    archive[f'fold{fold}_e{epoch}_{name}'] = alignment[name]
        archive[f'fold{fold}_held_out_animals'] = np.unique(animals[folds == fold])
        stats, bases, models, split = {}, {}, {}, {}
        for task, indices in selected.items():
            train, test = folds[indices] != fold, folds[indices] == fold
            split[task] = train, test
            stats[task], bases[task], models[task] = {}, {}, {}
            for epoch in epochs:
                moment = class_moments(aligned[epoch][indices[train]], labels[task][train])
                stats[task][epoch] = moment
                model = moment_probe(moment)
                models[task][epoch] = model
                weights = model[0] - model[0].mean(axis=1, keepdims=True)
                bases[task][epoch] = orthogonal_span(weights)
        recovered = {task: {} for task in bases}
        teachers = np.column_stack([aligned[early][fit] @ models[task][early][0] for task in bases])
        for epoch in epochs[1:]:
            recovery = LinearRegression().fit(aligned[epoch][fit], teachers)
            start = 0
            for task in bases:
                count = len(stats[task][early]['classes'])
                weights = recovery.coef_[start:start + count].T
                recovered[task][epoch] = orthogonal_span(weights - weights.mean(axis=1, keepdims=True))
                start += count
        spaces = {f'{name}_early': bases[task][early] for name, task in [('cell', 'cell_type'), ('region', 'brain_region')]}
        spaces.update({f'{name}_union': orthogonal_span(np.column_stack(list(bases[task].values()) + list(recovered[task].values())))
                       for name, task in [('cell', 'cell_type'), ('region', 'brain_region')]})
        spaces['cell_recovered'] = recovered['cell_type'][late]
        cell, region = spaces['cell_union'], spaces['region_union']
        spaces['cell_exclusive'] = orthogonal_span(cell - region @ (region.T @ cell))
        primary = list(spaces)
        for name in primary:
            rank = spaces[name].shape[1]
            if not 0 < rank < d:
                raise ValueError(f'Unexpected subspace rank for {name}: {rank}')
            archive[f'fold{fold}_{name}'] = spaces[name]
            tables['basis_ranks'].append(dict(fold=fold, subspace=name, rank=rank))
            for repeat in range(random_repeats):
                rng = np.random.default_rng(seed + fold * 1000 + rank * 10 + repeat)
                spaces[f'random_{name}_{repeat}'] = np.linalg.qr(rng.normal(size=(d, rank)))[0]
        for epoch in epochs:
            c, r = bases['cell_type'][epoch], bases['brain_region'][epoch]
            overlap = np.sum((c.T @ r) ** 2)
            for task in bases:
                before, now = bases[task][early], bases[task][epoch]
                tables['overlap'].append(dict(fold=fold, epoch=epoch, comparison=task + '_early_current',
                    left_rank=before.shape[1], right_rank=now.shape[1], left_fraction=float(np.sum((before.T @ now) ** 2) / before.shape[1]),
                    random_expectation=now.shape[1] / d))
            tables['overlap'].append(dict(fold=fold, epoch=epoch, comparison='cell_region',
                left_rank=c.shape[1], right_rank=r.shape[1], left_fraction=float(overlap / c.shape[1]), random_expectation=r.shape[1] / d))
        tables['overlap'].append(dict(fold=fold, epoch=0, comparison='cell_region_union',
            left_rank=cell.shape[1], right_rank=region.shape[1], left_fraction=float(np.sum((cell.T @ region) ** 2) / cell.shape[1]),
            random_expectation=region.shape[1] / d))
        delta = aligned[early][fit] - aligned[late][fit]
        norms = {name: float(np.sqrt(np.mean(np.sum((delta @ basis) ** 2, axis=1)))) for name, basis in spaces.items()}
        for name, norm in norms.items():
            tables['intervention_norms'].append(dict(fold=fold, subspace=name, training_rms_change=norm))
        for task, indices in selected.items():
            print(f'    {task}: task spaces, removals, and restorations', flush=True)
            train, test = split[task]
            y = labels[task]
            x = {epoch: aligned[epoch][indices] for epoch in epochs}
            joint = class_moments(np.column_stack((x[early][train], x[late][train])), y[train])

            def record(name, moment, values, model=None):
                weights, intercept = moment_probe(moment) if model is None else model
                scores = values @ weights + intercept
                predicted = moment['classes'][scores.argmax(axis=1)]
                if name not in predictions[task]:
                    predictions[task][name] = np.full(len(indices), '', dtype=y.dtype)
                predictions[task][name][test] = predicted

            for epoch in epochs:
                record(f'full_e{epoch}', stats[task][epoch], x[epoch][test], models[task][epoch])
                own = bases[task][epoch]
                record(f'only_adaptive_e{epoch}', transformed_moments(stats[task][epoch], own, 'only'), x[epoch][test] @ own)
                for name in primary:
                    basis = spaces[name]
                    projected = x[epoch] @ basis
                    record(f'only_{name}_e{epoch}', transformed_moments(stats[task][epoch], basis, 'only'), projected[test])
                    geometry = projection_geometry(projected[train], projected[test], y[train], y[test])
                    if geometry is not None:
                        tables['geometry'].append(dict(fold=fold, task=task, epoch=epoch, subspace=name,
                            rank=basis.shape[1], **geometry))
            for name, basis in spaces.items():
                for epoch in (early, late):
                    values = x[epoch][test]
                    removed = values - (values @ basis) @ basis.T
                    record(f'remove_{name}_e{epoch}', transformed_moments(stats[task][epoch], basis, 'remove'), removed)
                    destination = int(epoch == late)
                    source = early if destination else late
                    difference = ((x[source][test] - values) @ basis) @ basis.T
                    record(f'restore_{name}_e{epoch}', hybrid_moments(joint, basis, destination), values + difference)
                # Additional control matches training perturbation size as well as rank.
                if name.startswith('random_'):
                    target = name.removeprefix('random_').rsplit('_', 1)[0]
                    strength = norms[target] / norms[name]
                    values = x[late][test]
                    difference = ((x[early][test] - values) @ basis) @ basis.T
                    record(f'matched_restore_{name}_e{late}', hybrid_moments(joint, basis, 1, strength), values + strength * difference)
            del joint
        del aligned
    return predictions, tables, archive, folds
