"""Run and visualize the follow-up to the 42M-wide changing-subspace analysis."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from .brain_region_decoding import paired_animal_bootstrap
from .checkpoint_decoding import cell_cohorts
from .collections import load_unit_means
from .embedding_overview import add_coding_labels
from .epoch_cell_geometry import describe_cell_geometry, evaluate_cell_readouts, summarize_contrast
from .epoch_subspace_change import DATASETS
from .rate_variant_comparison import matched_order
from .store import ArtifactStore, file_digest, implementation_stamp, write_json


def summarize_scores(tables, bootstrap_repeats):
    predictions, contrasts = tables['predictions'], tables['contrasts']
    metrics, recall, pair_summary, differences, pair_changes, animal_scores = [], [], [], [], [], []
    for (cohort, epoch, model), group in predictions.groupby(['cohort', 'epoch', 'model']):
        metrics.append(dict(cohort=cohort, epoch=epoch, model=model, neurons=len(group),
            animals=group.animal.nunique(), balanced_accuracy=balanced_accuracy_score(group.true_label, group.predicted)))
        for label, members in group.groupby('true_label'):
            recall.append(dict(cohort=cohort, epoch=epoch, model=model, label=label,
                recall=float(np.mean(members.true_label == members.predicted)), neurons=len(members), animals=members.animal.nunique()))
    for key, group in contrasts.groupby(['cohort', 'epoch', 'model', 'negative', 'positive']):
        info = dict(zip(['cohort', 'epoch', 'model', 'negative', 'positive'], key))
        for units, column in [('training_sd', 'standardized_margin'), ('embedding_rms', 'geometric_margin')]:
            pair_summary.append(dict(**info, units=units,
                **summarize_contrast(group[column].to_numpy(), group.true_label.to_numpy(), key[-2], key[-1])))
        for (animal, label), members in group.groupby(['animal', 'true_label']):
            animal_scores.append(dict(**info, animal=animal, label=label, neurons=len(members),
                mean_standardized_margin=float(members.standardized_margin.mean()),
                sd_standardized_margin=float(members.standardized_margin.std(ddof=0))))
    comparisons = [('epoch_change', 5, 'native', 20, 'native'),
                   ('recovery_gain', 20, 'native', 20, 'recovered_early'),
                   ('linear_vs_rotation', 20, 'aligned_early', 20, 'recovered_early'),
                   ('refit_recovered_boundary', 20, 'recovered_early', 20, 'recovered_refit')]
    for cohort, group in predictions.groupby('cohort'):
        for name, e0, m0, e1, m1 in comparisons:
            a = group[(group.epoch == e0) & (group.model == m0)].set_index('unit_uid').sort_index()
            b = group[(group.epoch == e1) & (group.model == m1)].set_index('unit_uid').loc[a.index]
            low, high = paired_animal_bootstrap(a.true_label.to_numpy(), a.animal.to_numpy(),
                a.predicted.to_numpy(), b.predicted.to_numpy(), repeats=bootstrap_repeats)
            differences.append(dict(cohort=cohort, comparison=name,
                change_pp=100 * (balanced_accuracy_score(b.true_label, b.predicted)
                                 - balanced_accuracy_score(a.true_label, a.predicted)),
                bootstrap_low_pp=100 * low, bootstrap_high_pp=100 * high))
    for (cohort, negative, positive), group in contrasts.groupby(['cohort', 'negative', 'positive']):
        print(f'  Animal-bootstrap score changes: {cohort} {negative}/{positive}', flush=True)
        for name, e0, m0, e1, m1 in comparisons[:3]:
            a = group[(group.epoch == e0) & (group.model == m0)].set_index('unit_uid').sort_index()
            b = group[(group.epoch == e1) & (group.model == m1)].set_index('unit_uid').loc[a.index]
            animals, inverse = np.unique(a.animal, return_inverse=True)
            draws = np.random.default_rng(42).multinomial(len(animals), np.full(len(animals), 1 / len(animals)), bootstrap_repeats)
            labels = a.true_label.to_numpy()
            left, right = a.standardized_margin.to_numpy(), b.standardized_margin.to_numpy()
            base = summarize_contrast(left, labels, negative, positive)
            candidate = summarize_contrast(right, labels, negative, positive)
            sampled = {metric: [] for metric in ('auc', 'dprime')}
            for draw in draws:
                weights = draw[inverse]
                first = summarize_contrast(left, labels, negative, positive, weights)
                second = summarize_contrast(right, labels, negative, positive, weights)
                if first is not None and second is not None:
                    for metric in sampled:
                        sampled[metric].append(second[metric] - first[metric])
            for metric, values in sampled.items():
                low, high = np.quantile(values, [.025, .975])
                pair_changes.append(dict(cohort=cohort, negative=negative, positive=positive,
                    comparison=name, metric=metric, change=candidate[metric] - base[metric],
                    bootstrap_low=low, bootstrap_high=high, valid_draws=len(values)))
    tables.update({name: pd.DataFrame(records) for name, records in dict(metrics=metrics, class_recall=recall,
        contrast_summary=pair_summary, paired_differences=differences, contrast_changes=pair_changes,
        animal_scores=animal_scores).items()})


def plot_diagnostics(folder, tables):
    import matplotlib.pyplot as plt

    styles = [('native', '#386cb0', 'Direct probe'), ('aligned_early', '#999999', 'E5 after rotation alignment'),
              ('recovered_early', '#d95f02', 'Linearly recovered E5'), ('recovered_refit', '#1b9e77', 'Recovered subspace, refit probe')]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout='constrained')
    for row, (cohort, focus) in enumerate([('VC', 'Pvalb'), ('VB', 'Vip')]):
        for model, color, label in styles:
            metrics = tables['metrics'].query('cohort == @cohort and model == @model').sort_values('epoch')
            recalls = tables['class_recall'].query('cohort == @cohort and model == @model and label == @focus').sort_values('epoch')
            axes[row, 0].plot(metrics.epoch, 100 * metrics.balanced_accuracy, 'o-', color=color, label=label)
            axes[row, 1].plot(recalls.epoch, 100 * recalls.recall, 'o-', color=color, label=label)
        for column, title in enumerate(['Cell-type balanced accuracy', f'{focus} recall']):
            axes[row, column].set(title=f'{cohort} · {title}', xlabel='Pretraining epoch', ylabel='Held-out accuracy (%)', xticks=[5, 10, 15, 20])
            axes[row, column].spines[['top', 'right']].set_visible(False)
            axes[row, column].legend(frameon=False, fontsize=8)
    fig.suptitle('42M wide · Transporting the early cell-type readout', fontsize=16)
    fig.savefig(folder / 'readout_transport.png', dpi=180, facecolor='white')
    plt.close(fig)

    pairs = [('VC', 'Pvalb', 'Sst'), ('VC', 'Pvalb', 'Vip'), ('VB', 'Sst', 'Vip')]
    fig, axes = plt.subplots(3, 3, figsize=(15, 11), layout='constrained')
    for row, (cohort, negative, positive) in enumerate(pairs):
        data = tables['contrast_summary'].query('cohort == @cohort and negative == @negative and positive == @positive and units == "embedding_rms"')
        base = data.query('epoch == 5 and model == "native"').iloc[0]
        for model, color, label in styles[:3]:
            values = data.query('model == @model').sort_values('epoch')
            for column, (metric, denominator) in enumerate([('mean_gap', base.mean_gap), ('pooled_sd', base.pooled_sd), ('auc', .01)]):
                plotted = values if metric != 'auc' else tables['contrast_summary'].query(
                    'cohort == @cohort and negative == @negative and positive == @positive and model == @model and units == "training_sd"').sort_values('epoch')
                axes[row, column].plot(plotted.epoch, plotted[metric] / denominator, 'o-', color=color, label=label)
        for column, (title, ylabel) in enumerate([('Projected class separation', 'Mean gap / E5 gap'),
                                                 ('Within-class variability', 'Pooled SD / E5 SD'),
                                                 ('Ranking discrimination', 'Held-out pairwise AUC (%)')]):
            axes[row, column].set(title=f'{cohort} · {negative}/{positive}\n{title}', xlabel='Pretraining epoch', ylabel=ylabel, xticks=[5, 10, 15, 20])
            axes[row, column].spines[['top', 'right']].set_visible(False)
            if column == 2:
                axes[row, column].legend(frameon=False, fontsize=8)
    fig.suptitle('42M wide · Separation and variability along cell-type readouts', fontsize=16)
    fig.savefig(folder / 'cell_separation.png', dpi=180, facecolor='white')
    plt.close(fig)

    fig, axes = plt.subplots(3, 3, figsize=(15, 10), layout='constrained')
    for row, (cohort, negative, positive) in enumerate(pairs):
        data = tables['subspace_geometry'].query('cohort == @cohort and negative == @negative and positive == @positive')
        for space, color, label in [('full', '#555555', 'Full embedding'), ('changed128', '#d95f02', 'Top 128 changing directions'), ('remaining128', '#386cb0', 'Remaining 384 directions')]:
            values = data.query('subspace == @space').sort_values('epoch')
            for column, metric in enumerate(['centroid_distance_squared', 'pooled_within_class_scatter', 'separation_to_scatter']):
                axes[row, column].plot(values.epoch, values[metric] / values.iloc[0][metric], 'o-', color=color, label=label)
        for column, title in enumerate(['Squared class-centroid distance', 'Within-class scatter', 'Separation / scatter']):
            axes[row, column].set(title=f'{cohort} · {negative}/{positive}\n{title}', xlabel='Pretraining epoch', ylabel='Relative to E5', xticks=[5, 10, 15, 20])
            axes[row, column].spines[['top', 'right']].set_visible(False)
            if column == 2:
                axes[row, column].legend(frameon=False, fontsize=8)
    fig.suptitle('42M wide · Matched-cell geometry in changing and remaining subspaces', fontsize=16)
    fig.savefig(folder / 'subspace_geometry.png', dpi=180, facecolor='white')
    plt.close(fig)


def analyze_cell_diagnostics(config):
    store = ArtifactStore(config['store'])
    source_folder = Path(config['source_analysis']).resolve(strict=True)
    source = store.read('analyses', source_folder.name)
    source_recipe = source['recipe']
    annotations = Path(source_recipe['annotations']['path'])
    if file_digest(annotations) != source_recipe['annotations']['sha256']:
        raise ValueError('Cell annotations changed since the source analysis')
    output = Path(config['output']).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f'Choose a fresh output directory: {output}')
    recipe = dict(operation='wide42m_cell_geometry_v1', source_analysis=source_folder.name,
        models=source_recipe['models'], subspace_ranks=config['subspace_ranks'],
        bootstrap_repeats=config['bootstrap_repeats'],
        geometry='Descriptive matched labeled cells in all-neuron Procrustes frames, projected onto the E5-E20 drift basis. Neuron-weighted centroid distance and within-class/within-animal/between-animal scatter.',
        evaluation='Same five animal folds as source. All fitting excludes every neuron from held-out animals. Native equal-prior auto LDA; frozen E5 after rotation/uniform scale alignment; OLS recovery of centered E5 class scores using all positive-rate training-animal neurons.',
        refit='Fit equal-prior OAS LDA on the recovered C-1 dimensional class-score subspace using training labels. The teacher and refit share training labels; outer animals are excluded from all fits.',
        contrasts='All class pairs. Positive-class score minus negative-class score. Geometric units divide by coefficient norm and training-population RMS embedding spread. Standardized units divide by training pooled within-class SD. OOF summaries pool these training-scaled margins.',
        uncertainty='Paired animal bootstrap conditional on fixed OOF scores. Skip draws missing a pair class. Exploratory, no multiple-comparison adjustment or retraining uncertainty.',
        implementation=implementation_stamp())
    with store.build('analyses', recipe, '42M wide cell-type separation and readout transport',
                     [dict(kind='analyses', id=source_folder.name)]) as (stage, aid):
        if stage is not None:
            matrices, reference = {}, None
            for model in recipe['models']:
                print(f"Loading E{model['epoch']} Allen embeddings", flush=True)
                values, rows = load_unit_means(store, [model['collection']], max_rows=config['max_rows'],
                    row_filter=lambda row: row['dataset_id'] in DATASETS.values())
                if reference is None:
                    reference = add_coding_labels(rows, annotations)
                else:
                    values = values[matched_order(reference, rows)]
                matrices[model['epoch']] = values
            cohorts, _ = cell_cohorts(reference)
            records = {name: [] for name in ('predictions', 'contrasts', 'directions', 'training', 'subspace_geometry')}
            for cohort, dataset in DATASETS.items():
                indices = np.array([i for i, row in enumerate(reference) if row['dataset_id'] == dataset])
                lookup = np.full(len(reference), -1, dtype=int)
                lookup[indices] = np.arange(len(indices))
                rows = [reference[i] for i in indices]
                selected = lookup[cohorts[cohort]]
                local = {epoch: values[indices].astype(float) for epoch, values in matrices.items()}
                labels = np.array([rows[i]['cell_type'] for i in selected])
                animals = np.array([rows[i]['subject_uid'] for i in selected])
                fit = np.array([i for i, row in enumerate(rows) if row['firing_rate_hz'] > 0])
                print(f'{cohort}: {len(selected)} labeled neurons, {len(set(animals))} animals', flush=True)
                with np.load(source_folder / cohort / 'descriptive_change_subspaces.npz') as original:
                    geometry = describe_cell_geometry(local, selected, labels, animals, original, config['subspace_ranks'])
                records['subspace_geometry'].extend(dict(cohort=cohort, **row) for row in geometry)
                tables, archive = evaluate_cell_readouts(local, rows, selected, labels, fit)
                previous = pd.read_csv(source_folder / cohort / 'cell_type_predictions.csv').set_index('unit_uid')
                current = pd.DataFrame(tables['predictions'])
                for epoch in (5, 10, 15, 20):
                    predicted = current.query('epoch == @epoch and model == "native"').set_index('unit_uid').loc[previous.index]
                    if not np.array_equal(predicted.predicted, previous[f'original_lda_e{epoch}']):
                        raise ValueError('Native predictions differ from prior analysis')
                    if not np.array_equal(predicted.fold, previous.fold):
                        raise ValueError('Animal folds differ from prior analysis')
                recovered = current.query('epoch == 20 and model == "recovered_early"').set_index('unit_uid').loc[previous.index]
                if not np.array_equal(recovered.predicted, previous.recover_e5_from_e20):
                    raise ValueError('Recovered predictions differ from prior analysis')
                for name, values in tables.items():
                    records[name].extend(dict(cohort=cohort, **row) for row in values)
                np.savez_compressed(stage / f'{cohort}_fold_readouts.npz', **archive)
                del local
                print(f'{cohort}: all prior native and recovered predictions exactly reproduced', flush=True)
            tables = {name: pd.DataFrame(values) for name, values in records.items()}
            summarize_scores(tables, config['bootstrap_repeats'])
            for name, table in tables.items():
                table.to_csv(stage / f'{name}.csv', index=False)
            plot_diagnostics(stage, tables)
            write_json(stage / 'index.json', dict(plots=['readout_transport.png', 'cell_separation.png', 'subspace_geometry.png'],
                tables=list(tables), caveats=['Cell types have limited animal support and differ across VC/VB; VC uses supplied LOLCAT labels.',
                    'Cohort geometric summaries are descriptive; only score-based results are held-out animal evaluations.',
                    'Readout recovery uses extra paired-epoch training information; it establishes linear accessibility, not equality of training procedures.',
                    'Readout-specific separation and scatter are measured along different fitted directions for different models.',
                    'AUC across folds uses training-SD-normalized margins; geometric summaries use training-RMS-normalized distances.',
                    'Within-animal vs between-animal scatter is neuron-weighted and does not establish a causal cell-type mechanism.',
                    'Animal holdout concerns analysis fitting, not encoder pretraining.']))
            if file_digest(annotations) != source_recipe['annotations']['sha256']:
                raise ValueError('Cell annotations changed during analysis')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.symlink_to(store.path('analyses', aid), target_is_directory=True)
    print(f'COMPLETED {output}', flush=True)
    return output
