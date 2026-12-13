"""Compare E20-only nested regularization with cross-epoch subspace removal."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from .collections import load_unit_means
from .embedding_overview import add_coding_labels
from .epoch_subspace_change import DATASETS
from .epoch_task_subspace_analysis import accuracy, bootstrap_difference
from .nested_cell_probes import candidate_grid, evaluate_nested_probes
from .store import ArtifactStore, file_digest, implementation_stamp, write_json


MODEL_NAMES = ['baseline_oas', 'baseline_auto', 'tuned_lda', 'tuned_logistic', 'nested_best', 'cross_epoch_removal']
DISPLAY_NAMES = ['Original\nOAS LDA', 'Original\nauto LDA', 'Tuned\nLDA', 'Tuned\nlogistic', 'Inner-selected\nfamily', 'Cross-epoch\nremoval']


def summarize_probes(predictions, probabilities, labels, animals, repeats):
    classes = np.unique(labels)
    metrics, recalls, differences = [], [], []
    correct = {name: (p == labels).astype(float) for name, p in predictions.items()}
    for name, p in predictions.items():
        auc = np.nan
        if name in probabilities:
            proba = probabilities[name]
            auc = roc_auc_score(labels, proba[:, 1]) if len(classes) == 2 else roc_auc_score(labels, proba, multi_class='ovr', average='macro')
        metrics.append(dict(model=name, balanced_accuracy=float(balanced_accuracy_score(labels, p)),
            macro_auc=float(auc), neurons=len(labels), animals=len(np.unique(animals)), classes=len(classes)))
        for label in classes:
            mask = labels == label
            recalls.append(dict(model=name, label=label, recall=float(correct[name][mask].mean()),
                neurons=int(mask.sum()), animals=len(np.unique(animals[mask]))))
    for baseline in ('baseline_oas', 'cross_epoch_removal'):
        for candidate in ('tuned_lda', 'tuned_logistic', 'nested_best'):
            delta = correct[candidate] - correct[baseline]
            low, high = bootstrap_difference(labels, animals, delta, repeats)
            differences.append(dict(baseline=baseline, candidate=candidate, change_pp=100 * accuracy(delta, labels),
                bootstrap_low_pp=100 * low, bootstrap_high_pp=100 * high))
    return dict(metrics=metrics, class_recall=recalls, paired_differences=differences)


def plot_regularization(folder, tables):
    import matplotlib.pyplot as plt

    metrics, scores, differences = [tables[n] for n in ('metrics', 'inner_scores', 'paired_differences')]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout='constrained', sharey=True)
    for ax, cohort in zip(axes, DATASETS):
        data = metrics.query('cohort == @cohort').set_index('model').loc[MODEL_NAMES]
        bars = ax.bar(range(len(MODEL_NAMES)), data.balanced_accuracy * 100,
                      color=['#555555', '#999999', '#386cb0', '#e69f00', '#008577', '#a35b98'])
        ax.bar_label(bars, fmt='%.1f', padding=3, fontsize=10)
        ax.set(title=f'{cohort} · E20 cell-type decoding', ylim=(0, 103), xticks=range(len(MODEL_NAMES)),
               xticklabels=DISPLAY_NAMES, ylabel='Held-out balanced accuracy (%)')
        ax.tick_params(axis='x', labelsize=8)
        ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(folder / 'regularization_comparison.png', dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
    for row, cohort in enumerate(DATASETS):
        data = scores.query('cohort == @cohort and inner_fold == -1')
        for column, family in enumerate(('lda', 'logistic')):
            ax = axes[row, column]
            for scaling, color, label in [('common', '#386cb0', 'Common feature scale'), ('feature', '#e69f00', 'Per-feature scaling')]:
                selected = data.query('family == @family and scaling == @scaling and kind in ["fixed", "l2"]')
                values = selected.groupby('strength').balanced_accuracy.agg(['mean', 'std'])
                ax.plot(values.index, 100 * values['mean'], 'o-', color=color, label=label)
                ax.fill_between(values.index, 100 * (values['mean'] - values['std']),
                                100 * (values['mean'] + values['std']), color=color, alpha=.12)
            ax.axhline(100 * data.query('name == "lda_oas"').balanced_accuracy.mean(), color='#555555', linestyle='--', label='Original OAS LDA')
            ax.set(title=f'{cohort} · {family.upper() if family == "lda" else "Logistic regression"}', xscale='log',
                   xlabel='Covariance shrinkage' if family == 'lda' else 'Inverse L2 penalty (C)',
                   ylabel='Inner-validation balanced accuracy (%)')
            ax.legend(frameon=False, fontsize=8)
            ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(folder / 'inner_regularization_curves.png', dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout='constrained')
    tuned = ['tuned_lda', 'tuned_logistic', 'nested_best']
    for ax, cohort in zip(axes, DATASETS):
        for offset, baseline, color, label in [(-.1, 'baseline_oas', '#386cb0', 'Compared with original OAS'),
                                               (.1, 'cross_epoch_removal', '#a35b98', 'Compared with cross-epoch removal')]:
            data = differences.query('cohort == @cohort and baseline == @baseline').set_index('candidate').loc[tuned]
            positions = np.arange(3) + offset
            ax.hlines(positions, data.bootstrap_low_pp, data.bootstrap_high_pp, color=color)
            ax.plot(data.change_pp, positions, 'o', color=color, label=label)
        ax.axvline(0, color='#555555', linewidth=1)
        ax.set(title=f'{cohort} · Paired animal bootstrap', xlabel='Balanced accuracy difference (pp)',
               yticks=np.arange(3), yticklabels=['Tuned LDA', 'Tuned logistic', 'Inner-selected family'])
        ax.invert_yaxis()
        ax.spines[['top', 'right']].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncol=2, frameon=False, fontsize=9)
    fig.savefig(folder / 'regularization_differences.png', dpi=180)
    plt.close(fig)


def analyze_cell_regularization(config):
    store = ArtifactStore(config['store'])
    source_folder = Path(config['source_analysis']).resolve(strict=True)
    source = store.read('analyses', source_folder.name)['recipe']
    geometry = store.read('analyses', source['source_analysis'])['recipe']
    annotations = Path(geometry['annotations']['path'])
    if file_digest(annotations) != geometry['annotations']['sha256']:
        raise ValueError('Annotations changed since the reference analysis')
    model = next(m for m in source['models'] if m['epoch'] == 20)
    candidates = candidate_grid(config['shrinkages'], config['inverse_penalties'])
    if any(not 0 < x <= 1 for x in config['shrinkages']) or any(x <= 0 for x in config['inverse_penalties']):
        raise ValueError('Invalid regularization grid')
    output = Path(config['output']).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    recipe = dict(operation='wide42m_e20_nested_cell_regularization_v1', source_analysis=source_folder.name,
        model=model, candidates=candidates, inner_splits=config['inner_splits'], seed=config['seed'],
        max_iter=config['max_iter'], bootstrap_repeats=config['bootstrap_repeats'],
        inputs='Only E20 features and training cell labels are used by new models. Prior predictions provide outer fold IDs and reporting baselines only.',
        outer='Same five animal folds as the source cell analysis. Every neuron from an outer test animal is excluded from all fitting and hyperparameter selection.',
        inner='Three stratified animal folds within outer training. Choose by pooled inner-OOF balanced accuracy, separately for each family and jointly across families. Deterministic tie order prefers stronger regularization and common scaling.',
        scaling='Fit labeled-training mean and either common RMS per feature or per-feature SD inside each inner fit and outer refit.',
        probes='Equal-prior LDA with fixed spherical shrinkage, OAS, or original auto shrinkage; L2 logistic regression with class-balanced training weights. Default decision boundaries, no test-side threshold selection.',
        uncertainty='2000 paired animal-bootstrap draws on fixed outer-OOF predictions; conditional on selected/fitted models, no retraining or multiplicity adjustment. Previously inspected outer folds are exploratory evaluation, not a new untouched test set.',
        implementation=implementation_stamp())
    with store.build('analyses', recipe, 'E20-only nested cell-type regularization',
                     [dict(kind='analyses', id=source_folder.name), dict(kind='collections', id=model['collection'])]) as (stage, aid):
        if stage is not None:
            print('Loading E20 Allen embeddings only', flush=True)
            values, rows = load_unit_means(store, [model['collection']], max_rows=config['max_rows'],
                row_filter=lambda r: r['dataset_id'] in DATASETS.values())
            rows = add_coding_labels(rows, annotations)
            lookup = {r['unit_uid']: i for i, r in enumerate(rows)}
            if len(lookup) != len(rows):
                raise ValueError('Duplicate neuron IDs')
            tables = {name: [] for name in ('metrics', 'class_recall', 'paired_differences', 'inner_scores', 'selection', 'inner_assignments')}
            for cohort, dataset in DATASETS.items():
                previous = pd.read_csv(source_folder / cohort / 'cell_type_predictions.csv')
                indices = np.array([lookup[u] for u in previous.unit_uid])
                labels = previous.true_label.to_numpy()
                animals = previous.animal.to_numpy()
                folds = previous.fold.to_numpy()
                if any(rows[i]['cell_type'] != y or rows[i]['subject_uid'] != a or rows[i]['dataset_id'] != dataset
                       or rows[i]['firing_rate_hz'] <= 0 for i, y, a in zip(indices, labels, animals)):
                    raise ValueError('Reference labels, animals, or neuron cohort changed')
                print(f'{cohort}: {len(labels)} labeled neurons, {len(np.unique(animals))} animals', flush=True)
                predicted, probabilities, diagnostics, archive = evaluate_nested_probes(
                    values[indices].astype(float), labels, animals, folds, candidates,
                    config['inner_splits'], config['seed'], max_iter=config['max_iter'])
                if any(np.any(p == '') for p in predicted.values()) or any(not np.isfinite(p).all() for p in probabilities.values()):
                    raise ValueError('Missing outer out-of-fold predictions')
                if not np.array_equal(predicted['baseline_oas'], previous.full_e20):
                    raise ValueError('Original OAS baseline predictions failed exact replication')
                original = pd.read_csv(store.path('analyses', source['source_analysis']) / cohort / 'cell_type_predictions.csv').set_index('unit_uid').loc[previous.unit_uid]
                if not np.array_equal(predicted['baseline_auto'], original.original_lda_e20):
                    raise ValueError('Original auto-LDA baseline predictions failed exact replication')
                predicted['cross_epoch_removal'] = previous.remove_cell_union_e20.to_numpy()
                result = summarize_probes(predicted, probabilities, labels, animals, config['bootstrap_repeats'])
                for name, records in dict(result, **diagnostics).items():
                    if name == 'inner_assignments':
                        records = [dict(outer_fold=r['outer_fold'], inner_fold=r['inner_fold'],
                            unit_uid=previous.unit_uid.iloc[r['row']], animal=animals[r['row']], label=labels[r['row']]) for r in records]
                    tables[name].extend(dict(cohort=cohort, **r) for r in records)
                folder = stage / cohort
                folder.mkdir()
                frame = pd.DataFrame(dict(unit_uid=previous.unit_uid, animal=animals, true_label=labels, fold=folds, **predicted))
                for name, proba in probabilities.items():
                    for column, label in enumerate(np.unique(labels)):
                        frame[f'{name}_probability_{label}'] = proba[:, column]
                frame.to_csv(folder / 'predictions.csv', index=False)
                np.savez_compressed(folder / 'fold_readouts.npz', **archive)
                print(f'{cohort}: original OAS and auto-LDA predictions exactly reproduced', flush=True)
                for record in result['metrics']:
                    print(f"  {record['model']}: {100 * record['balanced_accuracy']:.2f}%", flush=True)
            tables = {name: pd.DataFrame(records) for name, records in tables.items()}
            for name, table in tables.items():
                table.to_csv(stage / f'{name}.csv', index=False)
            plot_regularization(stage, tables)
            write_json(stage / 'index.json', dict(epoch=20, cohorts=list(DATASETS), tables=list(tables),
                plots=['regularization_comparison.png', 'inner_regularization_curves.png', 'regularization_differences.png'],
                caveats=['All new models use E20 only; the historical removal comparator used labels and paired embeddings across four epochs.',
                    'Outer folds have been examined in prior experiments. Nested tuning prevents direct outer-test hyperparameter selection but does not make this an independent replication.',
                    'Uncertainty is conditional on fitted OOF models; VB has only 44 Vip neurons and VC uses supplied LOLCAT labels.',
                    'Inner curve bands show SD across outer-training problems, not confidence intervals.',
                    'Global multiclass AUC is macro one-versus-rest; probability calibration can vary across fitted outer folds.',
                    'Animal holdout concerns probe fitting, not encoder pretraining.']))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.symlink_to(store.path('analyses', aid), target_is_directory=True)
    print(f'COMPLETED {output}', flush=True)
    return output
