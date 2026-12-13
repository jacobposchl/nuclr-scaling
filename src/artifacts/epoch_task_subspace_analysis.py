"""Load, summarize, and publish task-specific epoch subspace experiments."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .brain_region_decoding import beryl_gray_mapping, region_cohorts
from .checkpoint_decoding import cell_cohorts
from .collections import load_unit_means
from .embedding_overview import add_coding_labels
from .epoch_subspace_change import DATASETS
from .epoch_task_subspaces import evaluate_task_subspaces
from .rate_variant_comparison import matched_order
from .store import ArtifactStore, file_digest, implementation_stamp, write_json


SPACES = ['cell_early', 'cell_recovered', 'cell_union', 'cell_exclusive', 'region_early', 'region_union']


def accuracy(correct, labels):
    return float(np.mean([correct[labels == label].mean() for label in np.unique(labels)]))


def bootstrap_difference(labels, animals, difference, repeats):
    classes, y = np.unique(labels, return_inverse=True)
    subjects, g = np.unique(animals, return_inverse=True)
    counts = np.zeros((len(subjects), len(classes)))
    gains = np.zeros_like(counts)
    np.add.at(counts, (g, y), 1)
    np.add.at(gains, (g, y), difference)
    weights = np.random.default_rng(42).multinomial(len(subjects), np.full(len(subjects), 1 / len(subjects)), repeats)
    denominator = weights @ counts
    samples = np.divide(weights @ gains, denominator, out=np.full_like(denominator, np.nan), where=denominator > 0)
    return np.quantile(np.nanmean(samples, axis=1), [.025, .975])


def summarize_predictions(predictions, labels, animals, repeats, random_repeats):
    correct = {name: (values == labels).astype(float) for name, values in predictions.items()}
    for space in SPACES:
        for epoch in (5, 20):
            for operation in ('remove', 'restore'):
                correct[f'{operation}_random_{space}_mean_e{epoch}'] = np.mean(
                    [correct[f'{operation}_random_{space}_{r}_e{epoch}'] for r in range(random_repeats)], axis=0)
        correct[f'matched_restore_random_{space}_mean_e20'] = np.mean(
            [correct[f'matched_restore_random_{space}_{r}_e20'] for r in range(random_repeats)], axis=0)
    metrics = [dict(model=name, balanced_accuracy=accuracy(values, labels), neurons=len(labels),
                    animals=len(np.unique(animals)), classes=len(np.unique(labels))) for name, values in correct.items()]
    comparisons = [('epoch_change', 'full_e5', f'full_e{e}') for e in (10, 15, 20)]
    for name in correct:
        if name.startswith(('restore_', 'remove_', 'matched_restore_')):
            epoch = int(name.rsplit('_e', 1)[1])
            comparisons.append(('vs_full', f'full_e{epoch}', name))
    for space in SPACES:
        comparisons.extend([
            ('vs_random', f'restore_random_{space}_mean_e20', f'restore_{space}_e20'),
            ('vs_norm_matched_random', f'matched_restore_random_{space}_mean_e20', f'restore_{space}_e20'),
            ('vs_early', 'full_e5', f'restore_{space}_e20')])
    differences = []
    for comparison, baseline, candidate in comparisons:
        delta = correct[candidate] - correct[baseline]
        low, high = bootstrap_difference(labels, animals, delta, repeats)
        differences.append(dict(comparison=comparison, baseline=baseline, candidate=candidate,
            change_pp=100 * accuracy(delta, labels), bootstrap_low_pp=100 * low, bootstrap_high_pp=100 * high))
    recalls = [dict(model=name, label=label, recall=float(values[labels == label].mean()))
               for name, values in correct.items() for label in np.unique(labels)]
    return metrics, differences, recalls


def conditional_regions(predictions, labels, animals, regions, repeats):
    coverage, results = [], []
    classes = np.unique(labels)
    comparisons = [('full_e5', 'full_e20')] + [('full_e20', f'restore_{s}_e20') for s in SPACES[:4]]
    for region in sorted(set(regions) - {''}):
        take = regions == region
        supported = True
        for label in classes:
            mask = take & (labels == label)
            n, a = int(mask.sum()), len(np.unique(animals[mask]))
            supported &= n >= 5 and a >= 2
            coverage.append(dict(region=region, label=label, neurons=n, animals=a, supported=n >= 5 and a >= 2))
        if not supported:
            continue
        for baseline, candidate in comparisons:
            old = (predictions[baseline][take] == labels[take]).astype(float)
            new = (predictions[candidate][take] == labels[take]).astype(float)
            low, high = bootstrap_difference(labels[take], animals[take], new - old, repeats)
            results.append(dict(region=region, baseline=baseline, candidate=candidate, neurons=int(take.sum()),
                animals=len(np.unique(animals[take])), baseline_accuracy=accuracy(old, labels[take]),
                candidate_accuracy=accuracy(new, labels[take]), change_pp=100 * accuracy(new - old, labels[take]),
                bootstrap_low_pp=100 * low, bootstrap_high_pp=100 * high))
    return coverage, results


def plot_task_results(folder, tables):
    import matplotlib.pyplot as plt

    metrics, geometry, differences = [tables[n] for n in ('metrics', 'geometry', 'paired_differences')]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
    for row, cohort in enumerate(DATASETS):
        for column, task in enumerate(('cell_type', 'brain_region')):
            ax = axes[row, column]
            data = metrics.query('cohort == @cohort and task == @task').set_index('model')
            own = 'cell' if task == 'cell_type' else 'region'
            for prefix, label in [('full', 'Full embedding'), ('only_adaptive', 'Current task subspace'),
                                  (f'only_{own}_early', 'Fixed E5 task subspace'), (f'only_{own}_union', 'E5–E20 task union')]:
                ax.plot([5, 10, 15, 20], [100 * data.loc[f'{prefix}_e{e}', 'balanced_accuracy'] for e in (5, 10, 15, 20)], 'o-', label=label)
            ax.set(title=f'{cohort} · {task.replace("_", " ")}', xlabel='Epoch', ylabel='Held-out balanced accuracy (%)', xticks=[5, 10, 15, 20])
            ax.legend(frameon=False, fontsize=8)
            ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(folder / 'task_subspace_decoding.png', dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout='constrained')
    names = ['Early cell', 'Recovered early cell', 'Cell union', 'Cell outside region union', 'Early region', 'Region union']
    for row, cohort in enumerate(DATASETS):
        for column, task in enumerate(('cell_type', 'brain_region')):
            ax = axes[row, column]
            data = differences.query('cohort == @cohort and task == @task and comparison == "vs_full"').set_index('candidate')
            for offset, prefix, suffix, color, label in [(0, 'restore_', '', '#008577', 'Task directions'),
                    (-.16, 'restore_random_', '_mean', '#999999', 'Random directions'),
                    (.16, 'matched_restore_random_', '_mean', '#b88428', 'Random, matched change size')]:
                values = data.loc[[f'{prefix}{s}{suffix}_e20' for s in SPACES]]
                positions = np.arange(len(SPACES)) + offset
                ax.hlines(positions, values.bootstrap_low_pp, values.bootstrap_high_pp, color=color, linewidth=1)
                ax.plot(values.change_pp, positions, 'o', color=color, markersize=4, label=label)
            ax.axvline(0, color='#444444', linewidth=1)
            ax.set(title=f'{cohort} · {task.replace("_", " ")}', xlabel='E5 restoration effect on E20 accuracy (pp)',
                   yticks=np.arange(len(SPACES)), yticklabels=names)
            ax.invert_yaxis()
            ax.legend(frameon=False, fontsize=8)
            ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(folder / 'task_subspace_restoration.png', dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout='constrained')
    for row, cohort in enumerate(DATASETS):
        for task, space, label, color in [('cell_type', 'cell_early', 'Cell · fixed E5', '#386cb0'),
                ('cell_type', 'cell_union', 'Cell · epoch union', '#67a9cf'),
                ('brain_region', 'region_early', 'Region · fixed E5', '#d95f02'),
                ('brain_region', 'region_union', 'Region · epoch union', '#e6ab02')]:
            data = geometry.query('cohort == @cohort and task == @task and subspace == @space').groupby('epoch').mean(numeric_only=True)
            for column, (metric, title) in enumerate([('crossvalidated_signal', 'Cross-animal class separation'),
                    ('within_class_scatter', 'Within-class variation'), ('signal_to_scatter', 'Separation / variation')]):
                values = data[metric]
                axes[row, column].plot(values.index, values / values.loc[5], 'o-', label=label, color=color)
                axes[row, column].set(title=f'{cohort} · {title}', xlabel='Epoch', ylabel='Relative to E5', xticks=[5, 10, 15, 20])
                axes[row, column].spines[['top', 'right']].set_visible(False)
        axes[row, 2].legend(frameon=False, fontsize=8)
    fig.savefig(folder / 'task_subspace_geometry.png', dpi=180)
    plt.close(fig)


def plot_intervention_summary(folder, metrics):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
    models = ['full_e5', 'full_e20', 'restore_cell_union_e20', 'remove_cell_union_e20',
              'remove_random_cell_union_mean_e20']
    labels = ['E5', 'E20', 'E20 + early\ncell coordinates', 'E20 − cell\ndirections', 'E20 − random\ndirections']
    colors = ['#386cb0', '#555555', '#008577', '#a35b98', '#aaaaaa']
    for row, cohort in enumerate(DATASETS):
        for column, task in enumerate(('cell_type', 'brain_region')):
            data = metrics.query('cohort == @cohort and task == @task').set_index('model')
            values = 100 * data.loc[models, 'balanced_accuracy'].to_numpy()
            ax = axes[row, column]
            bars = ax.bar(range(len(models)), values, color=colors, width=.7)
            ax.bar_label(bars, fmt='%.1f', padding=3, fontsize=10)
            ax.set(title=f'{cohort} · {task.replace("_", " ")}',
                   xticks=range(len(models)), xticklabels=labels,
                   ylabel='Held-out balanced accuracy (%)', ylim=(0, 103))
            ax.tick_params(axis='x', labelsize=8)
            ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(folder / 'task_intervention_summary.png', dpi=180)
    plt.close(fig)


def analyze_task_subspaces(config):
    store = ArtifactStore(config['store'])
    source_folder = Path(config['source_analysis']).resolve(strict=True)
    source = store.read('analyses', source_folder.name)['recipe']
    annotations = Path(source['annotations']['path'])
    atlas = Path(config['atlas_directory']).resolve(strict=True)
    if file_digest(annotations) != source['annotations']['sha256']:
        raise ValueError('Annotations changed since the source analysis')
    if any(file_digest(atlas / name) != value for name, value in source['atlas_files'].items()):
        raise ValueError('Atlas changed since the source analysis')
    if [m['epoch'] for m in source['models']] != [5, 10, 15, 20]:
        raise ValueError('This experiment requires E5, E10, E15, E20')
    output = Path(config['output']).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    recipe = dict(operation='wide42m_task_subspaces_v1', source_analysis=source_folder.name,
        models=source['models'], random_repeats=config['random_repeats'], seed=config['seed'],
        bootstrap_repeats=config['bootstrap_repeats'],
        splits='Original cell-type five animal folds. Assign other animals greedily to balance region counts. Same held-out animals excluded from both task fits and all alignments.',
        alignment='Center and normalize total RMS on positive-rate training-animal neurons; orthogonal Procrustes from each epoch to E5.',
        subspaces='Centered equal-prior OAS LDA weights per task per epoch. Fixed E5, union of native and linearly recovered E5 score directions across four epochs, E20 recovered E5 cell span, and cell union projected orthogonal to region union. Score recovery uses paired positive-rate training-animal neurons. All spans include their full numerical rank; no outcome-selected rank.',
        interventions='Fresh OAS probes: subspace alone at every epoch; remove or replace coordinates at E5/E20 with paired-neuron coordinates from the other endpoint. Random rank-matched spans and E20 random restoration additionally matched to training-population perturbation RMS.',
        geometry='Held-out class-balanced within-class scatter and train/test centered class-centroid dot products in training-fitted fixed spans. Average across five folds; training-selected directions can inflate train/test products. Geometry is descriptive, not an unbiased information measure.',
        uncertainty='2000 paired animal bootstrap draws conditional on fixed OOF predictions; random-control means average correctness across seeds. Exploratory; no correction for multiplicity or encoder pretraining animal overlap.',
        implementation=implementation_stamp())
    with store.build('analyses', recipe, '42M wide task-specific subspace changes E5–E20',
                     [dict(kind='analyses', id=source_folder.name)]) as (stage, aid):
        if stage is not None:
            matrices, reference = {}, None
            for model in source['models']:
                print(f"Loading E{model['epoch']} matched Allen neurons", flush=True)
                values, rows = load_unit_means(store, [model['collection']], max_rows=config['max_rows'],
                    row_filter=lambda r: r['dataset_id'] in DATASETS.values())
                if reference is None:
                    reference = add_coding_labels(rows, annotations)
                else:
                    values = values[matched_order(reference, rows)]
                matrices[model['epoch']] = values
            mapping = beryl_gray_mapping(atlas)
            region_selected, _ = region_cohorts(reference, mapping)
            cell_selected, _ = cell_cohorts(reference)
            tables = {name: [] for name in ('metrics', 'paired_differences', 'class_recall', 'geometry', 'overlap',
                                           'intervention_norms', 'basis_ranks', 'conditional_coverage', 'within_region')}
            for cohort, dataset in DATASETS.items():
                indices = np.array([i for i, r in enumerate(reference) if r['dataset_id'] == dataset])
                lookup = np.full(len(reference), -1, dtype=int)
                lookup[indices] = np.arange(len(indices))
                rows = [reference[i] for i in indices]
                local = {e: x[indices].astype(float) for e, x in matrices.items()}
                selected = dict(cell_type=lookup[cell_selected[cohort]], brain_region=lookup[region_selected[dataset]])
                labels = dict(cell_type=np.array([rows[i]['cell_type'] for i in selected['cell_type']]),
                              brain_region=np.array([mapping[rows[i]['brain_region']] for i in selected['brain_region']]))
                print(f'{cohort}: joint cell-type / region analysis', flush=True)
                predictions, diagnostics, archive, folds = evaluate_task_subspaces(local, rows, selected, labels,
                    config['random_repeats'], config['seed'])
                folder = stage / cohort
                folder.mkdir()
                np.savez_compressed(folder / 'fold_subspaces.npz', **archive)
                for name, records in diagnostics.items():
                    tables[name].extend(dict(cohort=cohort, **r) for r in records)
                for task, chosen in selected.items():
                    animals = np.array([rows[i]['subject_uid'] for i in chosen])
                    y = labels[task]
                    if any(np.any(p == '') for p in predictions[task].values()):
                        raise ValueError('Missing out-of-fold predictions')
                    metrics, differences, recalls = summarize_predictions(predictions[task], y, animals,
                        config['bootstrap_repeats'], config['random_repeats'])
                    for name, records in [('metrics', metrics), ('paired_differences', differences), ('class_recall', recalls)]:
                        tables[name].extend(dict(cohort=cohort, task=task, **r) for r in records)
                    frame = pd.DataFrame(dict(unit_uid=[rows[i]['unit_uid'] for i in chosen], animal=animals,
                        fold=folds[chosen], true_label=y, **predictions[task]))
                    frame.to_csv(folder / f'{task}_predictions.csv', index=False)
                    if task == 'cell_type':
                        old = pd.read_csv(source_folder / cohort / 'cell_type_predictions.csv').set_index('unit_uid').loc[frame.unit_uid]
                        if not np.array_equal(old.fold, folds[chosen]):
                            raise ValueError('Cell folds differ from original analysis')
                        for e in (5, 10, 15, 20):
                            if not np.array_equal(old[f'isotropic_lda_e{e}'], predictions[task][f'full_e{e}']):
                                raise ValueError('OAS baseline failed exact prediction replication')
                        regions = np.array([mapping[rows[i]['brain_region']] or '' for i in chosen])
                        coverage, conditional = conditional_regions(predictions[task], y, animals, regions, config['bootstrap_repeats'])
                        tables['conditional_coverage'].extend(dict(cohort=cohort, **r) for r in coverage)
                        tables['within_region'].extend(dict(cohort=cohort, **r) for r in conditional)
                print(f'{cohort}: completed; original cell OAS predictions exactly reproduced', flush=True)
                del local
            tables = {name: pd.DataFrame(records) for name, records in tables.items()}
            for name, table in tables.items():
                table.to_csv(stage / f'{name}.csv', index=False)
            plot_task_results(stage, tables)
            plot_intervention_summary(stage, tables['metrics'])
            write_json(stage / 'index.json', dict(epochs=[5, 10, 15, 20], cohorts=list(DATASETS), tables=list(tables),
                plots=['task_subspace_decoding.png', 'task_subspace_restoration.png', 'task_subspace_geometry.png', 'task_intervention_summary.png'],
                caveats=['Region folds are new shared folds; cell folds and OAS baselines exactly reproduce the source.',
                    'Task spans are label-informed; union rank grows with class count and epoch count, not evidence of biological dimensionality.',
                    'Orthogonalizing cell against region weights does not guarantee statistical independence or eliminate region decodability.',
                    'Restoration is a representation intervention requiring both epochs for held-out neurons, not a deployment decoder.',
                    'Within-region checks use the same global cell classifier and regions supporting every cell class with >=5 neurons and >=2 animals each.',
                    'Preserving region performance is not established merely by a confidence interval containing zero.',
                    'Animal holdout applies to analysis, not encoder pretraining.']))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.symlink_to(store.path('analyses', aid), target_is_directory=True)
    print(f'COMPLETED {output}', flush=True)
    return output
