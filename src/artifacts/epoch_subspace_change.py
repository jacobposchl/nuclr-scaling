"""Compare 42M-wide epoch drift, changing subspaces, and recoverable readouts."""

import csv
import json
from pathlib import Path

import numpy as np

from .brain_region_decoding import beryl_gray_mapping, region_cohorts
from .checkpoint_decoding import cell_cohorts
from .collections import load_unit_means
from .embedding_overview import add_coding_labels
from .epoch_subspace_probes import align_epochs, aligned_values, evaluate_epoch_subspaces
from .rate_variant_comparison import matched_order
from .store import ArtifactStore, file_digest, implementation_stamp, write_json
from .vc_region_decoding import verify_pooling


DATASETS = {'VC': 'allen_visual_coding', 'VB': 'allen_visual_behavior'}


def describe_changes(matrices, rows, selected, ranks):
    epochs = sorted(matrices)
    early = matrices[epochs[0]][selected]
    rates = np.log1p([rows[i]['firing_rate_hz'] for i in selected])
    rates -= rates.mean()
    summaries, spectra, archive = [], [], {}
    endpoint = align_epochs(early, matrices[epochs[-1]][selected])
    for epoch in epochs[1:]:
        alignment = endpoint if epoch == epochs[-1] else align_epochs(early, matrices[epoch][selected])
        x = aligned_values(early, alignment, 0)
        y = aligned_values(matrices[epoch][selected], alignment, 1)
        delta = y - x
        eigenvalues = alignment['eigenvalues']
        total = eigenvalues.sum()
        if total <= np.finfo(float).eps ** 2:
            raise ValueError('No epoch drift remains after alignment')
        fraction = eigenvalues / total
        endpoint_energy = np.sum((delta @ endpoint['directions'][:, :max(ranks)]) ** 2, axis=0)
        summaries.append(dict(early_epoch=epochs[0], late_epoch=epoch, neurons=len(selected),
            dimensions=early.shape[1], early_rms_spread=alignment['scales'][0],
            late_rms_spread=alignment['scales'][1], aligned_rms_change=float(np.sqrt(total)),
            components_for_50_percent_change=int(np.searchsorted(np.cumsum(fraction), .5) + 1),
            components_for_90_percent_change=int(np.searchsorted(np.cumsum(fraction), .9) + 1),
            **{f'endpoint_top{k}_change_fraction': float(endpoint_energy[:k].sum() / len(delta) / total) for k in ranks}))
        delta_components = delta @ alignment['directions']
        numerator = (rates @ delta_components) ** 2
        denominator = np.sum(rates ** 2) * np.sum(delta_components ** 2, axis=0)
        correlation = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
        spectra.extend(dict(early_epoch=epochs[0], late_epoch=epoch, component=i + 1,
            change_eigenvalue=float(value), change_fraction=float(fraction[i]),
            cumulative_change_fraction=float(fraction[:i + 1].sum()),
            delta_log_rate_correlation_squared=float(correlation[i])) for i, value in enumerate(eigenvalues))
        archive.update({f'e{epoch}_{name}': value for name, value in alignment.items()})
    archive['fit_unit_uid'] = np.array([rows[i]['unit_uid'] for i in selected])
    return summaries, spectra, archive


def plot_results(folder, tables, ranks):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    cohorts = list(dict.fromkeys(row['cohort'] for row in tables['metrics']))
    epochs = sorted({row['epoch'] for row in tables['metrics']})
    early, late = epochs[0], epochs[-1]
    colors = {early: '#386cb0', late: '#d95f02'}
    tasks = [('cell_type', 'Cell type'), ('brain_region', 'Brain region')]
    fig, axes = plt.subplots(len(cohorts), 2, figsize=(12, 4 * len(cohorts)), layout='constrained', squeeze=False)
    for row_axes, cohort in zip(axes, cohorts):
        for ax, (task, title) in zip(row_axes, tasks):
            table = {r['model']: r for r in tables['metrics'] if r['cohort'] == cohort and r['task'] == task}
            for method, color, label in [('original_lda', '#386cb0', 'Original probe'),
                                        ('isotropic_lda', '#1b9e77', 'Rotation-invariant probe')]:
                ax.plot(epochs, [100 * table[f'{method}_e{e}']['balanced_accuracy'] for e in epochs],
                        'o-', color=color, label=label)
            ax.plot(late, 100 * table[f'recover_e{early}_from_e{late}']['balanced_accuracy'],
                    '*', color='#d95f02', markersize=13, label=f'E{early} readout recovered from E{late}')
            ax.set(title=f'{cohort} · {title}', xticks=epochs, xlabel='Pretraining epoch',
                   ylabel='Held-out balanced accuracy (%)')
            ax.legend(frameon=False, fontsize=8)
            ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('42M wide · Biological readouts across epochs', fontsize=16)
    fig.savefig(folder / 'epoch_readouts.png', dpi=180, facecolor='white')
    plt.close(fig)

    fig, axes = plt.subplots(len(cohorts), 3, figsize=(17, 4.3 * len(cohorts)), layout='constrained', squeeze=False)
    for row_axes, cohort in zip(axes, cohorts):
        ax = row_axes[0]
        for epoch in epochs[1:]:
            rows = [r for r in tables['change_spectrum'] if r['cohort'] == cohort and r['late_epoch'] == epoch]
            ax.plot([r['component'] for r in rows], [100 * r['cumulative_change_fraction'] for r in rows], label=f'E{early} → E{epoch}')
        ax.axhline(90, color='#888888', linestyle='--', linewidth=1)
        ax.set(xscale='log', xlabel='Number of change directions', ylabel='Aligned change captured (%)',
               title=f'{cohort} · Concentration of change', ylim=(0, 102))
        ax.legend(frameon=False, fontsize=9)
        for ax, (task, title) in zip(row_axes[1:], tasks):
            table = {r['model']: r for r in tables['metrics'] if r['cohort'] == cohort and r['task'] == task}
            for epoch in (early, late):
                for representation, style, alpha in [('changed', '-', 1.), ('remaining', '--', 1.), ('random', ':', .65)]:
                    ax.plot(ranks, [100 * table[f'{representation}{k}_e{epoch}']['balanced_accuracy'] for k in ranks],
                            marker='o', linestyle=style, color=colors[epoch], alpha=alpha)
            ax.axhline(100 * table[f'original_lda_e{early}']['chance'], color='#888888', linewidth=1)
            ax.set(xscale='log', xticks=ranks, xticklabels=ranks, xlabel='Number of change directions (k)',
                   ylabel='Held-out balanced accuracy (%)', title=f'{cohort} · {title}', ylim=(0, 100))
            handles = [Line2D([], [], color=colors[e], label=f'E{e}') for e in (early, late)]
            handles += [Line2D([], [], color='#555555', linestyle=style, label=label)
                        for style, label in [('-', 'Top k changes'), ('--', 'Remaining dimensions'), (':', 'Random k directions')]]
            ax.legend(handles=handles, frameon=False, fontsize=8)
        for ax in row_axes:
            ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('42M wide · Where does the representation change?', fontsize=16)
    fig.savefig(folder / 'changing_subspaces.png', dpi=180, facecolor='white')
    plt.close(fig)

    fig, axes = plt.subplots(len(cohorts), 2, figsize=(12, 4 * len(cohorts)), layout='constrained', squeeze=False)
    for row_axes, cohort in zip(axes, cohorts):
        for ax, (task, title) in zip(row_axes, tasks):
            rows = [r for r in tables['paired_differences'] if r['cohort'] == cohort and r['task'] == task]
            for representation, color, label in [('restore_changed', '#1b9e77', 'Restore most-changing directions'),
                                                 ('restore_random', '#999999', 'Restore random directions')]:
                records = [next(r for r in rows if r['comparison'] == f'{representation}{k}') for k in ranks]
                values = np.array([r['change_pp'] for r in records])
                ax.plot(ranks, values, 'o-', color=color, label=label)
                ax.vlines(ranks, [r['bootstrap_low_pp'] for r in records],
                          [r['bootstrap_high_pp'] for r in records], color=color, linewidth=1)
            ax.axhline(0, color='#555555', linewidth=1)
            ax.set(xscale='log', xticks=ranks, xticklabels=ranks,
                   xlabel=f'Directions restored from E{early}', ylabel=f'Accuracy change vs E{late} (pp)',
                   title=f'{cohort} · {title}')
            ax.legend(frameon=False, fontsize=8)
            ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle(f'42M wide · Restore E{early} coordinates in E{late} embeddings', fontsize=16)
    fig.savefig(folder / 'restore_early_subspaces.png', dpi=180, facecolor='white')
    plt.close(fig)


def analyze_epoch_changes(config):
    store = ArtifactStore(config['store'])
    output = Path(config['output']).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f'Choose a fresh output directory: {output}')
    annotations = Path(config['labels']).resolve(strict=True)
    atlas = Path(config['atlas_directory']).resolve(strict=True)
    baseline = Path(config['baseline_metrics']).resolve(strict=True)
    ranks = config['subspace_ranks']
    if ranks != sorted(set(ranks)) or any(not isinstance(k, int) or not 0 < k < 512 for k in ranks):
        raise ValueError('Provide sorted unique integer subspace ranks between 1 and 511')
    models = []
    for collection in config['collections']:
        source = store.read('collections', collection, verify=False)
        training = store.read('checkpoints', source['recipe']['checkpoint_id'])['recipe']['training']
        index = json.loads((store.path('collections', collection) / 'index.json').read_text())
        if training['family'] != 'NuCLR' or index['dimension'] != 512:
            raise ValueError('Expected 512-dimensional NuCLR 42M-wide collections')
        models.append(dict(collection=collection, epoch=training['completed_epochs']))
    models.sort(key=lambda model: model['epoch'])
    if len(models) < 2 or len({m['epoch'] for m in models}) != len(models):
        raise ValueError('Need at least two distinct checkpoint epochs')
    for model in models[1:]:
        verify_pooling(store, models[0]['collection'], model['collection'], dataset=None)
    recipe = dict(operation='wide42m_epoch_subspace_change_v1', models=models,
        annotations=dict(path=str(annotations), sha256=file_digest(annotations)),
        atlas_files={name: file_digest(atlas / name) for name in ('allen_structure_tree.csv', 'beryl.npy')},
        baseline_metrics=dict(path=str(baseline), sha256=file_digest(baseline)),
        cohorts=list(DATASETS), subspace_ranks=ranks, seed=config['seed'],
        geometry='Matched positive-rate neurons within each dataset. Center, normalize total RMS spread, orthogonally align each later epoch to E5. PCA of matched-neuron differences.',
        changing_subspace='E5 vs E20 endpoint drift directions, refitted on all positive-rate neurons excluding every held-out animal, separately for each task fold.',
        evaluation='Original cohorts and five stratified animal folds seed42. Original equal-prior auto-shrinkage LDA reproduces saved scores. Equal-prior OAS LDA provides rotation-invariant comparisons.',
        interventions='Decode top-k drift directions, their complement, and matched random directions at E5 and E20. Replace E20 top-k or random coordinates with matched E5 values and refit OAS probes.',
        recovery='Fit the original task probe on source-epoch labeled training neurons. Regress its contrast scores from target-epoch embeddings using all positive-rate training-animal neurons. Evaluate this linear readout on held-out animals. Both directions E5/E20.',
        uncertainty='2000 paired animal-bootstrap draws conditional on fixed OOF predictions; exploratory comparisons, no multiplicity correction or seed uncertainty.',
        implementation=implementation_stamp())
    with store.build('analyses', recipe, '42M wide epoch subspaces and readout recovery',
                     [dict(kind='collections', id=m['collection']) for m in models]) as (stage, aid):
        if stage is not None:
            matrices, reference = {}, None
            for model in models:
                print(f"Loading E{model['epoch']} Allen embeddings", flush=True)
                values, rows = load_unit_means(store, [model['collection']], max_rows=config['max_rows'],
                    row_filter=lambda row: row['dataset_id'] in DATASETS.values())
                if reference is None:
                    reference = add_coding_labels(rows, annotations)
                else:
                    values = values[matched_order(reference, rows)]
                matrices[model['epoch']] = values
            mapping = beryl_gray_mapping(atlas)
            region_selected, region_coverage = region_cohorts(reference, mapping)
            cell_selected, cell_coverage = cell_cohorts(reference)
            with baseline.open() as stream:
                old_scores = {(r['task'], r['cohort'], r['model']): float(r['balanced_accuracy']) for r in csv.DictReader(stream)}
            tables = {name: [] for name in ('geometry', 'change_spectrum', 'metrics', 'class_recall',
                                            'paired_differences', 'recovery', 'readout_overlap')}
            for cohort, dataset in DATASETS.items():
                indices = np.array([i for i, row in enumerate(reference) if row['dataset_id'] == dataset])
                local_index = np.full(len(reference), -1, dtype=int)
                local_index[indices] = np.arange(len(indices))
                rows = [reference[i] for i in indices]
                local_matrices = {epoch: values[indices].astype(np.float64) for epoch, values in matrices.items()}
                rates = np.array([row['firing_rate_hz'] for row in rows])
                if not np.isfinite(rates).all() or np.any(rates < 0):
                    raise ValueError('Invalid firing rate')
                fit_selected = np.flatnonzero(rates > 0)
                print(f'{cohort}: geometry on {len(fit_selected):,} positive-rate neurons', flush=True)
                geometry, spectrum, archive = describe_changes(local_matrices, rows, fit_selected, ranks)
                tables['geometry'].extend(dict(cohort=cohort, **r) for r in geometry)
                tables['change_spectrum'].extend(dict(cohort=cohort, **r) for r in spectrum)
                folder = stage / cohort
                folder.mkdir()
                np.savez_compressed(folder / 'descriptive_change_subspaces.npz', **archive)
                for task, selected in [('cell_type', local_index[cell_selected[cohort]]),
                                       ('brain_region', local_index[region_selected[dataset]])]:
                    labels = np.array([rows[i]['cell_type'] if task == 'cell_type'
                                       else mapping[rows[i]['brain_region']] for i in selected])
                    print(f'{cohort} {task}: {len(selected):,} neurons, {len(np.unique(labels))} classes', flush=True)
                    result, predictions, projections = evaluate_epoch_subspaces(
                        local_matrices, rows, selected, labels, fit_selected, ranks, config['seed'])
                    for row in result['metrics']:
                        if row['method'] == 'original_lda':
                            old = old_scores[task, cohort, f"42M wide E{row['epoch']}"]
                            if not np.isclose(row['balanced_accuracy'], old, rtol=0, atol=1e-12):
                                raise ValueError(f'Original {cohort}/{task}/E{row["epoch"]} baseline failed replication')
                    for name, records in result.items():
                        tables[name].extend(dict(cohort=cohort, task=task, **r) for r in records)
                    with (folder / f'{task}_predictions.csv').open('w', newline='') as stream:
                        writer = csv.DictWriter(stream, fieldnames=list(predictions[0]))
                        writer.writeheader()
                        writer.writerows(predictions)
                    np.savez_compressed(folder / f'{task}_fold_projections.npz', **projections)
                    print('  Baselines exactly reproduced; held-out subspace tests complete', flush=True)
                del local_matrices
            tables.update(region_coverage=region_coverage, cell_coverage=cell_coverage)
            for name, table in tables.items():
                with (stage / f'{name}.csv').open('w', newline='') as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(table[0]))
                    writer.writeheader()
                    writer.writerows(table)
            if (file_digest(annotations) != recipe['annotations']['sha256']
                    or file_digest(baseline) != recipe['baseline_metrics']['sha256']
                    or any(file_digest(atlas / name) != value for name, value in recipe['atlas_files'].items())):
                raise ValueError('Input annotations or baseline scores changed during analysis')
            plot_results(stage, tables, ranks)
            write_json(stage / 'index.json', dict(plots=['epoch_readouts.png', 'changing_subspaces.png', 'restore_early_subspaces.png'],
                tables=list(tables), cohorts=list(DATASETS), epochs=[m['epoch'] for m in models],
                caveats=['Maximum geometric change need not identify changes most useful for a particular label.',
                    'Restoration mixes matched-neuron coordinates from two epochs; it is a representation intervention, not a biological intervention.',
                    'Recovery uses earlier/later embeddings only during training; held-out predictions use target-epoch embeddings alone.',
                    'Successful readout recovery demonstrates accessible linear signal; failed recovery does not prove irreversible information loss.',
                    'VC cell labels are supplied LOLCAT labels; VB and VC have different class sets and sample sizes.',
                    'OAS and original auto-shrinkage probes use different regularization; both sets of full-space baselines are reported.',
                    'Descriptive geometry exports fit all positive-rate neurons; all evaluation transformations exclude held-out animals.',
                    'Animal holdout applies to analysis fitting, not encoder pretraining.']))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.symlink_to(store.path('analyses', aid), target_is_directory=True)
    print(f'COMPLETED {output}', flush=True)
    return store.path('analyses', aid)
