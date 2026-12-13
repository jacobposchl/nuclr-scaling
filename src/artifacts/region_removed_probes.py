"""VC probe information and geometry after removing region or CCF readouts."""

import csv
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold

from .brain_region_decoding import (
    animal_folds, beryl_gray_mapping, paired_animal_bootstrap, region_cohorts,
)
from .collections import load_unit_means
from .embedding_overview import add_coding_labels
from .region_probe_directions import fit_region_readout
from .store import ArtifactStore, file_digest, implementation_stamp, write_json
from .vc_cell_type_decoding import cell_type_cohort


REPRESENTATIONS = ('original', 'region_removed', 'random_removed')
COLORS = ('#386cb0', '#1b9e77', '#999999')


def coefficient_nullspace(coefficients):
    """Keep only orthonormal coordinates outside a linear readout's row space."""
    weights = np.asarray(coefficients, dtype=np.float64)
    if weights.ndim != 2 or not weights.size or not np.isfinite(weights).all():
        raise ValueError('Expected finite nonempty readout coefficients')
    _, singular, vectors = np.linalg.svd(weights, full_matrices=True)
    tolerance = singular[0] * max(weights.shape) * np.finfo(float).eps
    rank = int(np.count_nonzero(singular > tolerance))
    if rank == weights.shape[1]:
        raise ValueError('The probe spans every embedding dimension')
    basis = vectors[rank:].T
    scale = np.linalg.norm(weights)
    if scale and np.linalg.norm(weights @ basis) / scale > 1e-12:
        raise ValueError('Readout directions survived nullspace projection')
    return basis


def region_nullspace(coefficients):
    """Drop class-score contrasts, preserving a common score shared by all classes."""
    weights = np.asarray(coefficients, dtype=np.float64)
    if weights.ndim != 2 or not weights.size:
        raise ValueError('Expected finite nonempty classifier coefficients')
    # sklearn stores a single score difference for a binary LDA classifier.
    return coefficient_nullspace(weights if len(weights) == 1 else weights - weights.mean(axis=0))


def fit_heldout_removal(values, labels, groups, held_out_animals, regression=False):
    """Exclude every neuron of each held-out animal before fitting the removal."""
    training = ~np.isin(groups, held_out_animals)
    if not training.any():
        raise ValueError('No animals remain for fitting the removal')
    if regression:
        model = LinearRegression().fit(values[training], labels[training])
        basis = coefficient_nullspace(np.atleast_2d(model.coef_))
    else:
        model = fit_region_readout(values[training], labels[training], np.unique(labels))
        basis = region_nullspace(model.coef_)
    return values[training].mean(axis=0), basis, model


def evaluate_remaining(values, rows, region_selected, region_labels, cell_selected, seed,
                       ccf_coordinates=None):
    """Use task-specific animal folds, fitting both removal and fresh probes within folds."""
    animals = np.array([row['subject_uid'] for row in rows])
    rates = np.array([row['firing_rate_hz'] for row in rows])
    cells = np.array([rows[i]['cell_type'] for i in cell_selected])
    fit_selected, fit_labels = region_selected, region_labels
    representations = REPRESENTATIONS
    tasks = [('brain_region', region_selected, region_labels, region_labels),
             ('cell_type', cell_selected, cells, cells),
             ('firing_rate_hz', region_selected, rates[region_selected], region_labels)]
    if ccf_coordinates is not None:
        ccf_coordinates = np.asarray(ccf_coordinates, dtype=np.float64)
        if ccf_coordinates.shape != (len(values), 3):
            raise ValueError('Expected one AP/DV/ML coordinate triplet per neuron')
        fit_selected = np.flatnonzero(np.isfinite(ccf_coordinates).all(axis=1) & (rates > 0))
        fit_labels = ccf_coordinates[fit_selected]
        if len(np.unique(animals[fit_selected])) < 5:
            raise ValueError('CCF evaluation needs at least five animals with coordinates')
        representations = ('original', 'ccf_removed', 'random_removed')
        tasks += [(f'ccf_{axis}_um', fit_selected, fit_labels[:, i], None)
                  for i, axis in enumerate(('ap', 'dv', 'ml'))]
    fit_values, fit_animals = values[fit_selected], animals[fit_selected]
    removal_fits = {}
    metrics, fold_metrics, prediction_rows, differences, projections = [], [], [], [], {}
    for task, selected, labels, stratify in tasks:
        groups = animals[selected]
        folds = (animal_folds(stratify, groups) if stratify is not None
                 else list(GroupKFold(5).split(values[selected], groups=groups)))
        classification = task in ('brain_region', 'cell_type')
        predictions = {name: np.empty(len(selected), dtype=labels.dtype) for name in representations}
        fold_ids = np.full(len(selected), -1, dtype=int)
        for fold, (train, test) in enumerate(folds):
            print(f'{task}: fold {fold + 1}/{len(folds)}', flush=True)
            held_out = tuple(np.unique(groups[test]))
            if set(groups[train]) & set(held_out):
                raise ValueError('Animal leakage')
            if held_out not in removal_fits:
                removal_fits[held_out] = fit_heldout_removal(
                    fit_values, fit_labels, fit_animals, held_out, regression=ccf_coordinates is not None)
            mean, basis, removal = removal_fits[held_out]
            removed_rank = values.shape[1] - basis.shape[1]
            random_basis, _ = np.linalg.qr(np.random.default_rng(seed + fold).normal(
                size=(values.shape[1], values.shape[1])))
            random_basis = random_basis[:, removed_rank:]
            centered = values[selected] - mean
            features = (values[selected], centered @ basis, centered @ random_basis)
            for name, features_for_probe in zip(representations, features):
                if classification:
                    probe = fit_region_readout(features_for_probe[train], labels[train], np.unique(labels))
                else:
                    probe = LinearRegression().fit(features_for_probe[train], labels[train])
                predicted = probe.predict(features_for_probe[test])
                predictions[name][test] = predicted
                if not classification and not np.isfinite(predicted).all():
                    raise ValueError('Nonfinite regression predictions')
                original_variance = np.sum(np.var(values[selected[test]], axis=0))
                retained_variance = np.sum(np.var(features_for_probe[test], axis=0))
                fold_metrics.append(dict(task=task, representation=name, fold=fold,
                    neurons=len(test), animals=len(np.unique(groups[test])),
                    dimensions=features_for_probe.shape[1],
                    balanced_accuracy=float(balanced_accuracy_score(labels[test], predicted)) if classification else '',
                    r2=float(r2_score(labels[test], predicted)) if not classification else '',
                    variance_retained=float(retained_variance / original_variance)))
            if np.any(fold_ids[test] != -1):
                raise ValueError('Duplicate held-out predictions')
            fold_ids[test] = fold
            key = f'{task}_fold{fold}'
            projections.update({f'{key}_mean': mean, f'{key}_basis': basis,
                f'{key}_random_basis': random_basis, f'{key}_held_out_animals': np.unique(groups[test]),
                f'{key}_coefficients': removal.coef_})
            if ccf_coordinates is None:
                projections[f'{key}_classes'] = removal.classes_
            else:
                projections[f'{key}_axes'] = np.array(['AP', 'DV', 'ML'])
        if np.any(fold_ids == -1):
            raise ValueError('Missing held-out predictions')
        for name, predicted in predictions.items():
            metric = dict(task=task, representation=name, neurons=len(labels),
                animals=len(np.unique(groups)), classes=len(np.unique(labels)) if classification else '',
                balanced_accuracy=float(balanced_accuracy_score(labels, predicted)) if classification else '',
                chance=1 / len(np.unique(labels)) if classification else '',
                r2=float(r2_score(labels, predicted)) if not classification else '',
                mae_hz=float(mean_absolute_error(labels, predicted)) if task == 'firing_rate_hz' else '')
            if ccf_coordinates is not None:
                metric['mae_um'] = float(mean_absolute_error(labels, predicted)) if task.startswith('ccf_') else ''
            metrics.append(metric)
            score = metric['balanced_accuracy'] if classification else metric['r2']
            print(f'  {name}: {score:.4f}', flush=True)
        if classification:
            for baseline, candidate in [('original', representations[1]), ('random_removed', representations[1])]:
                low, high = paired_animal_bootstrap(labels, groups, predictions[baseline], predictions[candidate])
                differences.append(dict(task=task, reference=baseline, candidate=candidate,
                    difference=float(balanced_accuracy_score(labels, predictions[candidate])
                                     - balanced_accuracy_score(labels, predictions[baseline])),
                    bootstrap_low=float(low), bootstrap_high=float(high)))
        prediction_rows.extend(dict(task=task, unit_uid=rows[i]['unit_uid'], animal=groups[j],
            region=rows[i]['brain_region'], target=labels[j], fold=int(fold_ids[j]),
            **{name: predictions[name][j] for name in representations}) for j, i in enumerate(selected))
    return metrics, fold_metrics, prediction_rows, differences, projections


def describe_geometry(values, basis, seed, representations=REPRESENTATIONS):
    """Variance and effective dimension describe geometry, not information in bits."""
    centered = values - values.mean(axis=0)
    random_basis, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(values.shape[1], values.shape[1])))
    random_basis = random_basis[:, values.shape[1] - basis.shape[1]:]
    original_variance = np.sum(centered ** 2) / len(values)
    if original_variance <= 0:
        raise ValueError('Embeddings have no variation')
    summaries, spectra = [], []
    for name, coordinates in zip(representations, (centered, centered @ basis, centered @ random_basis)):
        eigenvalues = np.maximum(np.linalg.eigvalsh(coordinates.T @ coordinates / len(values))[::-1], 0)
        total = eigenvalues.sum()
        fraction = eigenvalues / total if total > 0 else np.zeros_like(eigenvalues)
        summaries.append(dict(representation=name, dimensions=coordinates.shape[1],
            removed_dimensions=values.shape[1] - coordinates.shape[1],
            variance_retained=float(total / original_variance),
            participation_ratio=float(1 / np.sum(fraction ** 2)) if total > 0 else 0.,
            pcs_for_90_percent=int(np.searchsorted(np.cumsum(fraction), .9) + 1) if total > 0 else 0))
        spectra.extend(dict(representation=name, component=i + 1, eigenvalue=float(value),
            original_variance_fraction=float(value / original_variance)) for i, value in enumerate(eigenvalues))
    return summaries, spectra


def plot_remaining(path, metrics, geometry, spectra, epoch):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout='constrained')
    display_names = ['Original', 'Region\nremoved', 'Random\nremoved']
    for ax, task, title in zip(axes.flat, ['brain_region', 'cell_type', 'firing_rate_hz'],
                               ['Brain region', 'Cell type', 'Firing rate']):
        records = {row['representation']: row for row in metrics if row['task'] == task}
        classification = task != 'firing_rate_hz'
        key = 'balanced_accuracy' if classification else 'r2'
        scale = 100 if classification else 1
        scores = [records[name][key] * scale for name in REPRESENTATIONS]
        bars = ax.bar(range(3), scores, color=COLORS)
        ax.bar_label(bars, fmt='%.1f' if classification else '%.3f', padding=4)
        if classification:
            ax.axhline(100 * records['original']['chance'], linestyle='--', color='#555555', label='Chance')
            ax.set_ylim(0, 105)
            ax.legend(frameon=False)
        else:
            ax.axhline(0, color='#555555', linewidth=.8)
            ax.set_ylim(min(0, min(scores) - .1), max(1.05, max(scores) + .1))
        ax.set(xticks=range(3), xticklabels=display_names, title=f'{title} · held-out animals',
               ylabel='Balanced accuracy (%)' if classification else 'R²')
    ax = axes[1, 1]
    for name, color, label in zip(REPRESENTATIONS, COLORS, display_names):
        spectrum = [row['original_variance_fraction'] for row in spectra if row['representation'] == name]
        summary = next(row for row in geometry if row['representation'] == name)
        ax.plot(np.arange(1, len(spectrum) + 1), 100 * np.cumsum(spectrum), color=color,
                label=f"{label.replace(chr(10), ' ')} ({100 * summary['variance_retained']:.1f}%)")
    ax.set(title='Variance retained · full-cohort fit', xlabel='Principal components',
           ylabel='Cumulative original variance (%)', ylim=(0, 102))
    ax.legend(frameon=False, fontsize=9)
    for ax in axes.flat:
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle(f'NuCLR VC-only E{epoch} · brain-region probe removal')
    fig.savefig(path, dpi=200, facecolor='white')
    plt.close(fig)


def analyze_region_removal(config):
    store = ArtifactStore(config['store'])
    collection = config['collection']
    source = store.read('collections', collection, verify=False)
    checkpoint = store.read('checkpoints', source['recipe']['checkpoint_id'])
    epoch = checkpoint['recipe']['training']['completed_epochs']
    annotations = Path(config['labels']).resolve(strict=True)
    atlas = Path(config['atlas_directory']).resolve(strict=True)
    output = Path(config['output']).resolve()
    if output.exists():
        raise FileExistsError(f'Choose a fresh output directory: {output}')
    recipe = dict(operation='vc_region_probe_removal_v1', collection=collection, epoch=epoch,
        dataset='allen_visual_coding', seed=config['seed'],
        labels=dict(path=str(annotations), sha256=file_digest(annotations)),
        atlas_files={name: file_digest(atlas / name) for name in ['allen_structure_tree.csv', 'beryl.npy']},
        removal='One projection into the nullspace of class-score contrasts of equal-prior auto-shrinkage LDA; float64, no rescaling',
        regions='Beryl gray matter, positive rate, at least 50 neurons and 5 animals per region',
        cell_types='Positive rate; supplied LOLCAT Pvalb/Sst/Vip annotations; other labels excluded',
        validation='Five stratified animal folds per task, seed42. Removal excludes all neurons from each test animal, including unlabeled neurons.',
        probes='Fresh equal-prior auto-shrinkage LDA for classification; OLS for raw-Hz rate on the supported-region cohort',
        random_control='One isotropic random subspace per fold with the same removed rank; seed + fold, not a null distribution',
        uncertainty='2000 paired animal bootstrap draws for classification differences, conditional on fixed OOF predictions',
        export='Full-cohort residual coordinates are descriptive only; held-out scores use separate fold projections',
        implementation=implementation_stamp())
    with store.build('analyses', recipe, 'VC-only region-probe removal',
                     [dict(kind='collections', id=collection)]) as (stage, aid):
        if stage is not None:
            values, rows = load_unit_means(store, [collection], max_rows=config['max_rows'],
                row_filter=lambda row: row['dataset_id'] == 'allen_visual_coding')
            values = values.astype(np.float64)
            rates = np.array([row['firing_rate_hz'] for row in rows])
            if not np.isfinite(rates).all() or np.any(rates < 0):
                raise ValueError('Firing rates must be finite and nonnegative')
            rows = add_coding_labels(rows, annotations)
            mapping = beryl_gray_mapping(atlas)
            cohorts, coverage = region_cohorts(rows, mapping)
            region_selected = cohorts['allen_visual_coding']
            region_labels = np.array([mapping[rows[i]['brain_region']] for i in region_selected])
            cell_selected, cell_coverage = cell_type_cohort(rows)
            result = evaluate_remaining(values, rows, region_selected, region_labels, cell_selected, config['seed'])
            metrics, fold_metrics, predictions, differences, projections = result
            mean, basis, model = fit_heldout_removal(values[region_selected], region_labels,
                np.array([rows[i]['subject_uid'] for i in region_selected]), [])
            geometry, spectra = describe_geometry(values[region_selected], basis, config['seed'])
            np.savez_compressed(stage / 'fold_projections.npz', **projections)
            np.savez_compressed(stage / 'descriptive_residuals.npz',
                coordinates=(values - mean) @ basis, mean=mean, basis=basis,
                unit_uid=np.array([row['unit_uid'] for row in rows]),
                region_fit_unit_uid=np.array([rows[i]['unit_uid'] for i in region_selected]),
                classes=model.classes_, coefficients=model.coef_, intercept=model.intercept_)
            for filename, table in [('metrics.csv', metrics), ('fold_metrics.csv', fold_metrics),
                    ('predictions.csv', predictions), ('paired_differences.csv', differences),
                    ('geometry.csv', geometry), ('spectrum.csv', spectra),
                    ('region_coverage.csv', coverage), ('cell_coverage.csv', cell_coverage)]:
                with (stage / filename).open('w', newline='') as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(table[0]))
                    writer.writeheader()
                    writer.writerows(table)
            if file_digest(annotations) != recipe['labels']['sha256'] or any(
                    file_digest(atlas / name) != checksum for name, checksum in recipe['atlas_files'].items()):
                raise ValueError('Annotations or atlas changed during analysis')
            plot_remaining(stage / 'region_removal.png', metrics, geometry, spectra, epoch)
            write_json(stage / 'index.json', dict(plots=['region_removal.png'], metrics='metrics.csv',
                geometry='geometry.csv', predictions='predictions.csv',
                fold_projections='fold_projections.npz', descriptive_residuals='descriptive_residuals.npz',
                caveats=['Single-pass probe removal does not guarantee elimination of all linear or nonlinear region information.',
                    'Retained variance and effective dimension are not information in bits.',
                    'Held-out animals were excluded from removal and downstream probes, not encoder pretraining.',
                    'Cell labels are supplied LOLCAT annotations, not independent biological ground truth.',
                    'Cell-type animals can have region compositions differing from the overall VC cohort.',
                    'Random removal is a single dimensionality control, not a significance test.',
                    'Full-cohort residual coordinates must not be used for held-out evaluation.']))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.symlink_to(store.path('analyses', aid), target_is_directory=True)
    print(f'COMPLETED {output}', flush=True)
    return store.path('analyses', aid)
