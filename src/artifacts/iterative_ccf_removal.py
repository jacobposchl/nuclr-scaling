"""Repeated CCF readout removal, with original-variance and held-out prediction curves."""

import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold

from .brain_region_decoding import beryl_gray_mapping, region_cohorts
from .ccf_removed_probes import match_vc_coordinates
from .collections import load_unit_means
from .rate_variant_comparison import matched_order
from .store import ArtifactStore, file_digest, implementation_stamp, write_json
from .vc_region_decoding import verify_pooling


AXES = ('ap', 'dv', 'ml')


def iterative_removal_path(values, coordinates, *, geometry_values=None,
                           variance_target=None, max_rounds=None):
    """Yield nested nullspaces and fresh multi-output OLS readouts at every round.

    A reduced QR of centered training embeddings preserves the least-squares
    objective while avoiding repeated factorizations of the full neuron matrix.
    Geometry affects only the reported variance and optional stopping condition.
    Readout coefficients are returned in the original embedding coordinates.
    """
    values = np.asarray(values, dtype=np.float64)
    coordinates = np.asarray(coordinates, dtype=np.float64)
    geometry_values = values if geometry_values is None else np.asarray(geometry_values, dtype=np.float64)
    if (values.ndim != 2 or len(values) < 2 or not values.shape[1]
            or coordinates.shape != (len(values), 3)
            or geometry_values.ndim != 2 or len(geometry_values) < 2
            or geometry_values.shape[1] != values.shape[1]
            or not all(np.isfinite(a).all() for a in (values, coordinates, geometry_values))):
        raise ValueError('Expected finite embeddings, AP/DV/ML targets, and matching geometry dimensions')
    if variance_target is not None and not 0 < variance_target < 1:
        raise ValueError('Retained variance target must lie strictly between zero and one')
    dimensions = values.shape[1]
    max_rounds = dimensions if max_rounds is None else max_rounds
    if not isinstance(max_rounds, int) or max_rounds < 0:
        raise ValueError('max_rounds must be a nonnegative integer')
    mean, target_mean = values.mean(axis=0), coordinates.mean(axis=0)
    targets = coordinates - target_mean
    q, r = np.linalg.qr(values - mean, mode='reduced')
    compressed_targets = q.T @ targets
    del q
    centered_geometry = geometry_values - geometry_values.mean(axis=0)
    covariance = centered_geometry.T @ centered_geometry / len(centered_geometry)
    original_variance = np.trace(covariance)
    if original_variance <= 0:
        raise ValueError('Embeddings have no variation')
    target_variance = np.sum(targets ** 2, axis=0)
    basis, dropped = np.eye(dimensions), np.empty((dimensions, 0))
    absolute_tolerance = None
    previous_variance = 1.
    for round_index in range(max_rounds + 1):
        compressed_values = r @ basis
        # Use the uncompressed sample count for the usual OLS singular cutoff.
        weights = np.linalg.lstsq(compressed_values, compressed_targets,
            rcond=max(values.shape) * np.finfo(float).eps)[0].T
        fitted = compressed_values @ weights.T
        train_r2 = np.divide(np.sum(fitted ** 2, axis=0), target_variance,
                             out=np.zeros(3), where=target_variance > 0)
        _, singular, vectors = np.linalg.svd(weights, full_matrices=True)
        if absolute_tolerance is None:
            absolute_tolerance = singular[0] * max(values.shape) * np.finfo(float).eps
        rank = int(np.count_nonzero(singular > absolute_tolerance))
        retained = float(np.trace(basis.T @ covariance @ basis) / original_variance)
        if retained > previous_variance + 1e-12:
            raise ValueError('Nested removal increased original embedding variance')
        previous_variance = retained
        stop = ('variance_target' if variance_target is not None and retained <= variance_target
                else 'no_dimensions' if basis.shape[1] == 0
                else 'no_linear_signal' if rank == 0
                else 'max_rounds' if round_index == max_rounds else '')
        record = dict(round=round_index, dimensions=basis.shape[1],
            removed_dimensions=dimensions - basis.shape[1], removed_this_round=dropped.shape[1],
            variance_retained=retained, next_readout_rank=rank, stop_reason=stop,
            **{f'train_{axis}_r2': float(score) for axis, score in zip(AXES, train_r2)})
        yield record, basis, weights @ basis.T, mean, target_mean, dropped
        if stop:
            return
        dropped = basis @ vectors[:rank].T
        basis = basis @ vectors[rank:].T


def evaluate_coordinate_path(values, coordinates, animals, max_rounds):
    """Refit the whole removal sequence within each of five animal folds."""
    fold_ids = np.full(len(values), -1, dtype=int)
    fold_metrics, archive, sums = [], {}, {}
    for fold, (train, test) in enumerate(GroupKFold(5).split(values, groups=animals)):
        print(f'  CCF evaluation: animal fold {fold + 1}/5', flush=True)
        if set(animals[train]) & set(animals[test]):
            raise ValueError('Animal leakage')
        fold_ids[test] = fold
        coefficients, removed = [], []
        for row, basis, weights, mean, target_mean, dropped in iterative_removal_path(
                values[train], coordinates[train], max_rounds=max_rounds):
            predicted = (values[test] - mean) @ weights.T + target_mean
            if not np.isfinite(predicted).all():
                raise ValueError('Nonfinite held-out coordinate prediction')
            error = predicted - coordinates[test]
            aggregate = sums.setdefault(row['round'], dict(count=0, squared=np.zeros(3), absolute=np.zeros(3)))
            aggregate['count'] += len(test)
            aggregate['squared'] += np.sum(error ** 2, axis=0)
            aggregate['absolute'] += np.sum(np.abs(error), axis=0)
            fold_metrics.append(dict(fold=fold, round=row['round'], dimensions=row['dimensions'],
                neurons=len(test), animals=len(np.unique(animals[test])),
                **{f'{axis}_r2': float(score) for axis, score in zip(AXES,
                    r2_score(coordinates[test], predicted, multioutput='raw_values'))}))
            coefficients.append(weights)
            removed.append(dropped)
        archive.update({f'fold{fold}_mean': mean, f'fold{fold}_target_mean': target_mean,
            f'fold{fold}_final_basis': basis, f'fold{fold}_readouts': np.array(coefficients),
            f'fold{fold}_removed_directions': np.concatenate(removed, axis=1),
            f'fold{fold}_held_out_animals': np.unique(animals[test])})
    if np.any(fold_ids < 0):
        raise ValueError('Missing held-out predictions')
    total_variance = np.sum((coordinates - coordinates.mean(axis=0)) ** 2, axis=0)
    metrics = []
    for round_index, aggregate in sorted(sums.items()):
        if aggregate['count'] != len(values):
            raise ValueError('A fold exhausted its coordinate signal before the shared evaluation endpoint')
        metrics.append(dict(round=round_index, neurons=len(values), animals=len(np.unique(animals)),
            **{f'{axis}_r2': float(score) for axis, score in zip(AXES, 1 - aggregate['squared'] / total_variance)},
            **{f'{axis}_mae_um': float(score) for axis, score in zip(AXES, aggregate['absolute'] / len(values))}))
    archive['fold_ids'] = fold_ids
    return metrics, fold_metrics, archive


def plot_iterations(path, trajectories, metrics, target):
    import matplotlib.pyplot as plt

    epochs = sorted({row['epoch'] for row in trajectories})
    fig, axes = plt.subplots(len(epochs), 2, figsize=(13, 4.3 * len(epochs)),
                             squeeze=False, layout='constrained')
    for row_axes, epoch in zip(axes, epochs):
        geometry = [row for row in trajectories if row['epoch'] == epoch]
        scores = [row for row in metrics if row['epoch'] == epoch]
        rounds = [row['round'] for row in geometry]
        ax = row_axes[0]
        ax.plot(rounds, [100 * row['variance_retained'] for row in geometry],
                color='#1b9e77', linewidth=2, label='CCF probe removal')
        ax.plot(rounds, [100 * row['random_expected_retained'] for row in geometry],
                color='#999999', linestyle='--', label='Random removal (expected)')
        ax.plot(rounds, [100 * row['pca_retained'] for row in geometry],
                color='#386cb0', linestyle=':', label='PCA removal (same dimensions)')
        ax.axhline(100 * target, color='#555555', linewidth=1)
        ax.set(title=f'E{epoch} · Original embedding variance', ylabel='Variance remaining (%)',
               xlabel='CCF probe removals', ylim=(0, 103))
        ax.legend(frameon=False, fontsize=9, loc='upper right')
        ax = row_axes[1]
        for axis, color in zip(AXES, ('#386cb0', '#d95f02', '#7570b3')):
            ax.plot([row['round'] for row in scores], [row[f'{axis}_r2'] for row in scores],
                    color=color, label=axis.upper())
        ax.axhline(0, color='#555555', linewidth=1)
        ax.set(title=f'E{epoch} · Fresh CCF probes on held-out animals', ylabel='R²',
               xlabel='CCF probe removals',
               ylim=(min(-.04, min(row[f'{axis}_r2'] for row in metrics for axis in AXES) - .02),
                     max(row[f'{axis}_r2'] for row in metrics for axis in AXES) + .04))
        ax.legend(frameon=False)
        last = geometry[-1]
        if last['stop_reason'] == 'variance_target':
            row_axes[0].scatter([last['round']], [100 * last['variance_retained']], color='#1b9e77', zorder=3)
            row_axes[0].annotate(f"{last['round']} removals\n{last['dimensions']} dimensions left",
                (last['round'], 100 * last['variance_retained']), xytext=(-12, 22),
                textcoords='offset points', ha='right', fontsize=10)
        for ax in row_axes:
            ax.set_xlim(0, max(rounds) + 1)
            ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('NuCLR VC-only · Iterative CCF probe removal', fontsize=16)
    fig.savefig(path, dpi=180, facecolor='white')
    plt.close(fig)


def analyze_iterative_ccf_removal(config):
    store = ArtifactStore(config['store'])
    annotations = Path(config['labels']).resolve(strict=True)
    atlas = Path(config['atlas_directory']).resolve(strict=True)
    output = Path(config['output']).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f'Choose a fresh output directory: {output}')
    fraction = config['variance_fraction_to_remove']
    if not 0 < fraction < 1:
        raise ValueError('variance_fraction_to_remove must lie strictly between zero and one')
    target = 1 - fraction
    models = []
    for collection in config['collections']:
        source = store.read('collections', collection, verify=False)
        checkpoint = store.read('checkpoints', source['recipe']['checkpoint_id'])
        if checkpoint['recipe']['training']['family'] != 'NuCLR':
            raise ValueError('Expected original NuCLR checkpoints')
        models.append(dict(collection=collection, epoch=checkpoint['recipe']['training']['completed_epochs']))
    if not models or len({model['epoch'] for model in models}) != len(models):
        raise ValueError('Provide one collection per checkpoint epoch')
    models.sort(key=lambda model: model['epoch'])
    for model in models[1:]:
        verify_pooling(store, models[0]['collection'], model['collection'])
    recipe = dict(operation='vc_iterative_ccf_probe_removal_v1', models=models,
        annotations=dict(path=str(annotations), sha256=file_digest(annotations)),
        atlas_files={name: file_digest(atlas / name) for name in ('allen_structure_tree.csv', 'beryl.npy')},
        variance_fraction_to_remove=fraction,
        removal='Refit one multi-output OLS residual embeddings -> native AP/DV/ML coordinates each round; remove its joint coefficient row space. No rescaling or coordinate folding.',
        fit_cohort='Positive-rate VC neurons with valid CCF coordinates; same exact metadata join as single-pass analysis.',
        geometry='Centered total variance on the same supported Beryl-region VC cohort as single-pass analysis, relative to original variance; full-cohort descriptive fit.',
        evaluation='Five GroupKFold animal splits matching single-pass CCF evaluation. Refit all removal probes using training animals only; fresh OLS predicts held-out animals at each round.',
        endpoint='First full-cohort round reaching target; evaluate that fixed round sequence within animal folds. This is a descriptive geometry endpoint, not selection by held-out CCF scores.',
        numerical_stop='Stop at zero dimensions or coefficient singular values below initial leading singular value * original sample count/dimension maximum * float64 epsilon.',
        controls='PCA removes the largest covariance eigenvectors at matched removed dimension; random control is analytic isotropic expectation, not one random draw.',
        implementation=implementation_stamp())
    with store.build('analyses', recipe, 'VC E5/E10 iterative CCF removal',
                     [dict(kind='collections', id=model['collection']) for model in models]) as (stage, aid):
        if stage is not None:
            tables = {name: [] for name in ('summary', 'trajectory', 'ccf_metrics', 'fold_metrics')}
            reference, reference_folds = None, None
            for model in models:
                epoch = model['epoch']
                print(f'Epoch {epoch}: loading VC embeddings', flush=True)
                values, rows = load_unit_means(store, [model['collection']], max_rows=config['max_rows'],
                    row_filter=lambda row: row['dataset_id'] == 'allen_visual_coding')
                values = values.astype(np.float64)
                if reference is None:
                    reference = rows
                    coordinates, usable, coverage = match_vc_coordinates(reference, annotations)
                    rates = np.array([row['firing_rate_hz'] for row in reference])
                    if not np.isfinite(rates).all() or np.any(rates < 0):
                        raise ValueError('Firing rates must be finite and nonnegative')
                    selected = np.flatnonzero(usable & (rates > 0))
                    cohorts, _ = region_cohorts(reference, beryl_gray_mapping(atlas))
                    geometry_selected = cohorts['allen_visual_coding']
                    animals = np.array([reference[i]['subject_uid'] for i in selected])
                    if len(np.unique(animals)) < 5:
                        raise ValueError('CCF evaluation needs at least five animals')
                else:
                    values = values[matched_order(reference, rows)]
                geometry_values = values[geometry_selected]
                centered = geometry_values - geometry_values.mean(axis=0)
                eigenvalues = np.maximum(np.linalg.eigvalsh(centered.T @ centered)[::-1], 0)
                pca_retained = np.r_[1., np.cumsum(eigenvalues[::-1])[::-1][1:] / eigenvalues.sum(), 0.]
                trajectory, readouts, removed = [], [], []
                for row, basis, weights, mean, target_mean, dropped in iterative_removal_path(
                        values[selected], coordinates[selected], geometry_values=geometry_values,
                        variance_target=target):
                    trajectory.append(dict(epoch=epoch, **row,
                        random_expected_retained=row['dimensions'] / values.shape[1],
                        pca_retained=float(pca_retained[row['removed_dimensions']])))
                    readouts.append(weights)
                    removed.append(dropped)
                endpoint = trajectory[-1]
                print(f"  {endpoint['round']} removals; {endpoint['dimensions']} dimensions left; "
                      f"{100 * endpoint['variance_retained']:.3f}% variance retained ({endpoint['stop_reason']})", flush=True)
                folder = stage / f'epoch_{epoch}'
                folder.mkdir()
                np.savez_compressed(folder / 'descriptive_residuals.npz',
                    coordinates=(values - mean) @ basis, basis=basis, mean=mean, target_mean=target_mean,
                    unit_uid=np.array([row['unit_uid'] for row in reference]),
                    fit_unit_uid=np.array([reference[i]['unit_uid'] for i in selected]),
                    geometry_unit_uid=np.array([reference[i]['unit_uid'] for i in geometry_selected]),
                    readouts=np.array(readouts), removed_directions=np.concatenate(removed, axis=1),
                    dimensions_by_round=np.array([row['dimensions'] for row in trajectory]))
                metrics, folds, archive = evaluate_coordinate_path(
                    values[selected], coordinates[selected], animals, endpoint['round'])
                if reference_folds is not None and not np.array_equal(reference_folds, archive['fold_ids']):
                    raise ValueError('Epochs differ in evaluation folds')
                reference_folds = archive['fold_ids']
                np.savez_compressed(folder / 'fold_projections.npz', **archive,
                    unit_uid=np.array([reference[i]['unit_uid'] for i in selected]), animals=animals)
                tables['trajectory'].extend(trajectory)
                tables['ccf_metrics'].extend(dict(epoch=epoch, **row) for row in metrics)
                tables['fold_metrics'].extend(dict(epoch=epoch, **row) for row in folds)
                tables['summary'].append(dict(epoch=epoch, rounds=endpoint['round'],
                    removed_dimensions=endpoint['removed_dimensions'], remaining_dimensions=endpoint['dimensions'],
                    variance_removed=1 - endpoint['variance_retained'],
                    variance_removed_previous_round=1 - trajectory[-2]['variance_retained'] if len(trajectory) > 1 else 0.,
                    stop_reason=endpoint['stop_reason'], fit_neurons=len(selected),
                    geometry_neurons=len(geometry_selected), all_vc_neurons=len(reference),
                    pca_dimensions_for_target=int(np.flatnonzero(pca_retained <= target)[0]),
                    **{f'final_{axis}_r2': metrics[-1][f'{axis}_r2'] for axis in AXES}))
            tables['ccf_coverage'] = coverage
            for name, table in tables.items():
                with (stage / f'{name}.csv').open('w', newline='') as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(table[0]))
                    writer.writeheader()
                    writer.writerows(table)
            if file_digest(annotations) != recipe['annotations']['sha256'] or any(
                    file_digest(atlas / name) != checksum for name, checksum in recipe['atlas_files'].items()):
                raise ValueError('Annotations or atlas changed during analysis')
            plot_iterations(stage / 'iterative_ccf_removal.png', tables['trajectory'], tables['ccf_metrics'], target)
            write_json(stage / 'index.json', dict(plots=['iterative_ccf_removal.png'],
                summary='summary.csv', trajectory='trajectory.csv', ccf_metrics='ccf_metrics.csv',
                epochs=[model['epoch'] for model in models],
                caveats=['Removing 90% of total embedding variance differs from removing 90% of CCF predictive information.',
                    'Later probes may explain very little coordinate variance while still removing embedding directions.',
                    'Full-cohort stopping counts and residual exports are descriptive; held-out metrics use separately fitted sequences.',
                    'Variance is measured on the original supported-region cohort, including neurons without valid CCF.',
                    'Animal holdout applies to probe fitting, not encoder pretraining.']))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.symlink_to(store.path('analyses', aid), target_is_directory=True)
    print(f'COMPLETED {output}', flush=True)
    return store.path('analyses', aid)
