"""Nested animal-held-out E20 region probes on matched historical cohorts."""

from pathlib import Path

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from .brain_region_decoding import beryl_gray_mapping, region_cohorts
from .collections import load_unit_means
from .epoch_task_subspace_analysis import accuracy, bootstrap_difference
from .nested_cell_probes import candidate_grid, evaluate_nested_probes
from .store import ArtifactStore, file_digest, implementation_stamp, write_json


DATASETS = {'VC': 'allen_visual_coding', 'VB': 'allen_visual_behavior', 'IBL': 'ibl_brain_wide_bench_2026'}
MODELS = ['baseline_auto', 'baseline_oas', 'tuned_lda', 'tuned_logistic', 'nested_best']
NAMES = ['Original\nauto LDA', 'OAS\nLDA', 'Tuned\nLDA', 'Tuned\nlogistic', 'Inner-selected\nfamily']


def fit_region_fold(store_root, recipe, cohort, fold, values, reference, candidates):
    """Cache each expensive outer fold independently so interrupted runs can resume."""
    store = ArtifactStore(store_root)
    fold_recipe = dict(recipe, operation='region_regularization_fold_v1', cohort=cohort, outer_fold=int(fold))
    with store.build('analyses', fold_recipe, f'{cohort} E20 nested region fold {fold}',
                     [dict(kind='analyses', id=recipe['source_analysis']),
                      dict(kind='collections', id=recipe['collection'])]) as (stage, aid):
        if stage is not None:
            labels = reference.true_label.to_numpy(dtype=str)
            animals = reference.animal.to_numpy(dtype=str)
            folds = reference.fold.to_numpy()
            predicted, _, records, archive = evaluate_nested_probes(values, labels, animals, folds,
                candidates, recipe['inner_splits'], recipe['seed'], folds_to_run=[fold],
                max_iter=recipe['max_iter'], progress_label=cohort, allow_balanced_fallback=True, refit_tolerance=recipe['refit_tolerance'], warm_start_search=True)
            test = folds == fold
            if not np.array_equal(predicted['baseline_auto'][test], reference.loc[test, '42M wide E20']):
                raise ValueError(f'{cohort}/{fold}: original auto-LDA predictions failed exact replication')
            classes = archive[f'fold{fold}_classes']
            for name in MODELS:
                scores = values[test] @ archive[f'fold{fold}_{name}_weights'].T + archive[f'fold{fold}_{name}_intercept']
                recovered = classes[scores.argmax(axis=1)]
                if not np.array_equal(recovered, predicted[name][test]):
                    raise ValueError('Saved raw-coordinate readout does not reproduce predictions')
            frame = reference.loc[test, ['unit_uid', 'animal', 'true_label', 'fold']].copy()
            for name in MODELS:
                frame[name] = predicted[name][test]
            frame.to_csv(stage / 'predictions.csv', index=False)
            np.savez_compressed(stage / 'fold_readouts.npz', **archive)
            for name, records_for_table in records.items():
                if name == 'inner_assignments':
                    records_for_table = [dict(outer_fold=r['outer_fold'], inner_fold=r['inner_fold'],
                        unit_uid=reference.unit_uid.iloc[r['row']], animal=animals[r['row']],
                        label=labels[r['row']]) for r in records_for_table]
                pd.DataFrame(records_for_table).to_csv(stage / f'{name}.csv', index=False)
            print(f'{cohort} fold {fold}: cached; original baseline and all readouts verified', flush=True)
    return cohort, int(fold), aid


def summarize_regions(frame, repeats):
    labels, animals = frame.true_label.to_numpy(), frame.animal.to_numpy()
    correct = {name: (frame[name].to_numpy() == labels).astype(float) for name in MODELS}
    metrics, recalls, differences = [], [], []
    for name in MODELS:
        metrics.append(dict(model=name, balanced_accuracy=accuracy(correct[name], labels),
            neurons=len(labels), animals=len(np.unique(animals)), classes=len(np.unique(labels))))
        for label in np.unique(labels):
            mask = labels == label
            recalls.append(dict(model=name, label=label, recall=float(correct[name][mask].mean()),
                neurons=int(mask.sum()), animals=len(np.unique(animals[mask]))))
    for baseline in ('baseline_auto', 'baseline_oas'):
        for candidate in ('tuned_lda', 'tuned_logistic', 'nested_best'):
            delta = correct[candidate] - correct[baseline]
            low, high = bootstrap_difference(labels, animals, delta, repeats)
            differences.append(dict(baseline=baseline, candidate=candidate, change_pp=100 * accuracy(delta, labels),
                bootstrap_low_pp=100 * low, bootstrap_high_pp=100 * high))
    return dict(metrics=metrics, class_recall=recalls, paired_differences=differences)


def plot_regions(folder, tables):
    import matplotlib.pyplot as plt

    metrics = tables['metrics']
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), layout='constrained', sharey=True)
    for ax, cohort in zip(axes, DATASETS):
        data = metrics.query('cohort == @cohort').set_index('model').loc[MODELS]
        bars = ax.bar(range(len(MODELS)), data.balanced_accuracy * 100,
                      color=['#555555', '#999999', '#386cb0', '#e69f00', '#008577'])
        ax.bar_label(bars, fmt='%.1f', padding=3, fontsize=10)
        ax.axhline(100 / data.classes.iloc[0], color='#777777', linestyle='--', linewidth=1, label='Chance')
        ax.set(title=f'{cohort} · {data.classes.iloc[0]} regions · {data.animals.iloc[0]} animals',
               ylim=(0, 100), xticks=range(len(MODELS)), xticklabels=NAMES,
               ylabel='Held-out balanced accuracy (%)')
        ax.tick_params(axis='x', labelsize=8)
        ax.legend(frameon=False, fontsize=8)
        ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(folder / 'region_regularization_comparison.png', dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(3, 2, figsize=(12, 11), layout='constrained')
    for row, cohort in enumerate(DATASETS):
        data = tables['inner_scores'].query('cohort == @cohort and inner_fold == -1')
        for column, family in enumerate(('lda', 'logistic')):
            ax = axes[row, column]
            for scaling, color, label in [('common', '#386cb0', 'Common feature scale'), ('feature', '#e69f00', 'Per-feature scaling')]:
                chosen = data.query('family == @family and scaling == @scaling and kind in ["fixed", "l2"]')
                scores = chosen.groupby('strength').balanced_accuracy.agg(['mean', 'std'])
                ax.plot(scores.index, 100 * scores['mean'], 'o-', color=color, label=label)
                ax.fill_between(scores.index, 100 * (scores['mean'] - scores['std']),
                                100 * (scores['mean'] + scores['std']), color=color, alpha=.12)
            ax.axhline(100 * data.query('name == "lda_auto"').balanced_accuracy.mean(), color='#555555',
                       linestyle='--', label='Original auto LDA')
            ax.set(title=f'{cohort} · {family.upper() if family == "lda" else "Logistic regression"}',
                   xscale='log', xlabel='Covariance shrinkage' if family == 'lda' else 'Inverse L2 penalty (C)',
                   ylabel='Inner-validation balanced accuracy (%)')
            ax.spines[['top', 'right']].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncol=3, frameon=False)
    fig.savefig(folder / 'region_inner_regularization_curves.png', dpi=180)
    plt.close(fig)


def analyze_region_regularization(config):
    store = ArtifactStore(config['store'])
    source_id = config['source_analysis']
    source = store.read('analyses', source_id)['recipe']
    model = next(m for m in source['models'] if m['variant'] == '42m-wide' and int(m['epoch']) == 20)
    output = Path(config['output']).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    atlas = Path(config['atlas_directory'])
    atlas_hashes = {name: file_digest(atlas / name) for name in source['atlas_files']}
    if atlas_hashes != source['atlas_files']:
        raise ValueError('Atlas mapping changed since the historical baseline')
    candidates = candidate_grid(config['shrinkages'], config['inverse_penalties'])
    for candidate in candidates:
        if candidate['family'] == 'logistic':
            candidate['tolerance'] = config['search_tolerance']
    if any(not 0 < x <= 1 for x in config['shrinkages']) or any(x <= 0 for x in config['inverse_penalties']):
        raise ValueError('Invalid regularization grid')
    recipe = dict(operation='wide42m_e20_nested_region_regularization_v1', source_analysis=source_id,
        collection=model['collection_id'], candidates=candidates, inner_splits=config['inner_splits'],
        seed=config['seed'], max_iter=config['max_iter'], bootstrap_repeats=config['bootstrap_repeats'],
        search_tolerance=config['search_tolerance'], refit_tolerance=config['refit_tolerance'],
        atlas_files=atlas_hashes, implementation=implementation_stamp(),
        cohort='Original positive-rate Beryl gray-matter cohorts, >=50 neurons and >=5 animals per region; separate VC, VB, IBL.',
        evaluation='Original five outer animal folds. Three inner animal folds select from pooled inner-OOF balanced accuracy. Full E20 features only. Training-only common or per-feature scaling.',
        inner_split_fallback='Try 100 stratified-group seeds using outer-training labels only; if none has complete training classes, use the first valid shuffled balanced-group split, recording strategy and seed.',
        models='Equal-prior LDA with spherical fixed shrinkage, original auto shrinkage, or OAS; class-balanced L2 multinomial logistic regression. Same grid as cell-type experiment; logistic inner search uses tolerance 1e-5 with warm starts only within each inner-training split and scaling. Final refits start fresh at tolerance 1e-7.',
        uncertainty='Paired animal bootstrap on fixed OOF predictions; conditional on fitted models, no retraining or multiplicity adjustment.',
        caveats=['Previously inspected outer folds are exploratory, not an independent replication.',
                 'Animal holdout applies to probes, not encoder pretraining.',
                 'Different region sets mean absolute accuracy is not directly comparable between datasets.',
                 'Inner curve bands show SD across outer-training problems, not confidence intervals.'])
    print('Loading E20 embeddings and matching original region cohorts', flush=True)
    values, rows = load_unit_means(store, [model['collection_id']], max_rows=config['max_rows'])
    mapping = beryl_gray_mapping(atlas)
    selected, coverage = region_cohorts(rows, mapping)
    lookup = {r['unit_uid']: i for i, r in enumerate(rows)}
    references, features = {}, {}
    for cohort, dataset in DATASETS.items():
        reference = pd.read_csv(store.path('analyses', source_id) / 'predictions' / f'brain_region_{cohort}.csv')
        indices = np.array([lookup[u] for u in reference.unit_uid])
        if set(indices) != set(selected[dataset]) or reference.unit_uid.duplicated().any():
            raise ValueError('Region neuron selection changed')
        if any(rows[i]['subject_uid'] != a or rows[i]['dataset_id'] != dataset
               or mapping[rows[i]['brain_region']] != label
               for i, a, label in zip(indices, reference.animal, reference.true_label)):
            raise ValueError('Region metadata changed')
        references[cohort], features[cohort] = reference, values[indices].astype(float)
        print(f'{cohort}: {len(reference):,} neurons, {reference.animal.nunique()} animals, {reference.true_label.nunique()} regions', flush=True)
    del values, rows
    # Independent outer folds use one BLAS thread each; the encoder/GPU is untouched.
    with parallel_config(backend='loky', inner_max_num_threads=1):
        results = Parallel(n_jobs=config['workers'])(delayed(fit_region_fold)(config['store'], recipe,
            cohort, fold, features[cohort], references[cohort], candidates)
            for cohort in DATASETS for fold in sorted(references[cohort].fold.unique()))
    recipe['fold_artifacts'] = [dict(cohort=c, fold=f, artifact_id=a) for c, f, a in results]
    parents = [dict(kind='analyses', id=a) for _, _, a in results]
    with store.build('analyses', recipe, 'E20 nested brain-region regularization', parents) as (stage, aid):
        if stage is not None:
            tables = {name: [] for name in ('metrics', 'class_recall', 'paired_differences', 'inner_scores', 'selection', 'inner_assignments')}
            for cohort in DATASETS:
                folders = [store.path('analyses', a) for c, _, a in results if c == cohort]
                frames = [pd.read_csv(folder / 'predictions.csv') for folder in folders]
                frame = pd.concat(frames).set_index('unit_uid').loc[references[cohort].unit_uid].reset_index()
                pd.testing.assert_frame_equal(frame[['unit_uid', 'animal', 'true_label', 'fold']],
                    references[cohort][['unit_uid', 'animal', 'true_label', 'fold']])
                if not np.array_equal(frame.baseline_auto, references[cohort]['42M wide E20']):
                    raise ValueError('Historical baseline replication failed')
                destination = stage / cohort
                destination.mkdir()
                frame.to_csv(destination / 'predictions.csv', index=False)
                for name, records in summarize_regions(frame, config['bootstrap_repeats']).items():
                    tables[name].append(pd.DataFrame(records).assign(cohort=cohort))
                for name in ('inner_scores', 'selection', 'inner_assignments'):
                    tables[name].extend(pd.read_csv(folder / f'{name}.csv').assign(cohort=cohort) for folder in folders)
                archive = {}
                for folder in folders:
                    with np.load(folder / 'fold_readouts.npz', allow_pickle=False) as saved:
                        archive.update({key: saved[key] for key in saved.files})
                np.savez_compressed(destination / 'fold_readouts.npz', **archive)
            tables = {name: pd.concat(parts, ignore_index=True) for name, parts in tables.items()}
            for name, table in tables.items():
                table.to_csv(stage / f'{name}.csv', index=False)
            pd.DataFrame(coverage).to_csv(stage / 'region_coverage.csv', index=False)
            plot_regions(stage, tables)
            write_json(stage / 'index.json', dict(epoch=20, cohorts=list(DATASETS), tables=list(tables), caveats=recipe['caveats']))
            print(tables['metrics'][['cohort', 'model', 'balanced_accuracy']].to_string(index=False), flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.symlink_to(store.path('analyses', aid), target_is_directory=True)
    print(f'COMPLETED {output}', flush=True)
    return output
