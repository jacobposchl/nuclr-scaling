"""Matched animal-held-out linear probes across transferred checkpoint variants."""

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score

from .brain_region_decoding import (
    animal_folds, beryl_gray_mapping, paired_animal_bootstrap, region_cohorts, region_probe,
)
from .checkpoint_decoding import DATASETS, cell_cohorts
from .collections import load_unit_means
from .embedding_overview import add_coding_labels
from .store import ArtifactStore, digest


VARIANTS = ('10m-vb', '10m-vc', '10m-ibl', '10m-scaled', '42m-deep', '42m-wide', '95m-wide')
VARIANT_NAMES = ('10M VB', '10M VC', '10M IBL', '10M scaled', '42M deep', '42M wide', '95M wide')


def prepare_cohorts(store, collection_id, labels_path, atlas_directory):
    store.read('collections', collection_id)
    folder = store.path('collections', collection_id)
    index = json.loads((folder / 'index.json').read_text())
    original = [r for session in index['sessions']
                for r in json.loads((folder / session['shard'] / 'units.json').read_text())]
    if len({r['unit_uid'] for r in original}) != len(original):
        raise ValueError('Duplicate neuron identities')
    rows = add_coding_labels(original, labels_path)
    mapping = beryl_gray_mapping(atlas_directory)
    regions, region_coverage = region_cohorts(rows, mapping)
    cells, cell_coverage = cell_cohorts(rows)
    definitions = [('brain_region', DATASETS[dataset], selected) for dataset, selected in regions.items()]
    definitions += [('cell_type', cohort, selected) for cohort, selected in cells.items()]
    tasks = []
    for task, cohort, selected in definitions:
        labels = np.array([mapping[rows[i]['brain_region']] if task == 'brain_region'
                           else rows[i]['cell_type'] for i in selected])
        groups = np.array([rows[i]['subject_uid'] for i in selected])
        folds = animal_folds(labels, groups)
        fold_ids = np.full(len(selected), -1, dtype=int)
        for fold, (_, test) in enumerate(folds):
            if np.any(fold_ids[test] != -1):
                raise ValueError('A neuron occurs in multiple test folds')
            fold_ids[test] = fold
        if np.any(fold_ids == -1):
            raise ValueError('Missing held-out predictions')
        tasks.append(dict(task=task, cohort=cohort, key=f'{task}/{cohort}', selected=selected,
                          labels=labels, groups=groups, folds=folds, fold_ids=fold_ids))
    return rows, digest(original), tasks, region_coverage, cell_coverage


def decode_features(values, task, model):
    labels = task['labels']
    predicted, fold_ids, records = region_probe(np.asarray(values, dtype=np.float64), labels, task['folds'])
    if not np.array_equal(fold_ids, task['fold_ids']):
        raise ValueError('Probe folds differ across models')
    metric = dict(task=task['task'], cohort=task['cohort'], model=model, neurons=len(labels),
                  animals=len(set(task['groups'])), classes=len(set(labels)), dimensions=values.shape[1],
                  balanced_accuracy=float(balanced_accuracy_score(labels, predicted)),
                  macro_f1=float(f1_score(labels, predicted, average='macro')), chance=1 / len(set(labels)))
    folds = []
    for record in records:
        record['test_classes'] = record.pop('test_regions')
        folds.append(dict(task=task['task'], cohort=task['cohort'], model=model, **record))
    recalls = [dict(task=task['task'], cohort=task['cohort'], model=model, label=label,
                    recall=float(value), neurons=int((labels == label).sum()),
                    animals=len(set(task['groups'][labels == label])))
               for label, value in zip(np.unique(labels), recall_score(labels, predicted, average=None, zero_division=0))]
    print(f"{model} | {task['key']}: balanced accuracy {100 * metric['balanced_accuracy']:.2f}%", flush=True)
    return dict(metric=metric, fold_metrics=folds, class_recall=recalls, predicted=predicted)


def fit_variant(store_root, entry, metadata_identity, tasks):
    store = ArtifactStore(store_root)
    values, rows = load_unit_means(store, [entry['collection_id']], max_rows=int(entry['neurons']))
    for row in rows:
        row.pop('collection_id')
    if digest(rows) != metadata_identity:
        raise ValueError(f"{entry['variant']}: neuron identities, ordering, or metadata differ")
    if values.shape != (int(entry['neurons']), int(entry['dimension'])):
        raise ValueError('Unexpected embedding dimensions')
    name = f"{VARIANT_NAMES[VARIANTS.index(entry['variant'])]} E{int(entry['epoch'])}"
    print(f"Fitting {name}: {values.shape[1]} embedding dimensions", flush=True)
    return {task['key']: decode_features(values[task['selected']], task, name) for task in tasks}


def save_results(folder, rows, tasks, results, region_coverage, cell_coverage, model_names):
    folder = Path(folder)
    metrics = [record['metric'] for result in results for record in result.values()]
    fold_metrics = [row for result in results for record in result.values() for row in record['fold_metrics']]
    recalls = [row for result in results for record in result.values() for row in record['class_recall']]
    differences = []
    prediction_folder = folder / 'predictions'
    prediction_folder.mkdir()
    for task in tasks:
        models = {result[task['key']]['metric']['model']: result[task['key']]['predicted']
                  for result in results if task['key'] in result}
        for name in model_names:
            baseline = models['Firing rate only']
            predicted = models[name]
            low, high = paired_animal_bootstrap(task['labels'], task['groups'], baseline, predicted)
            differences.append(dict(task=task['task'], cohort=task['cohort'], reference='Firing rate only',
                candidate=name, difference=float(balanced_accuracy_score(task['labels'], predicted)
                                                 - balanced_accuracy_score(task['labels'], baseline)),
                bootstrap_low=float(low), bootstrap_high=float(high)))
        filename = task['key'].replace('/', '_').replace(' + ', '_plus_') + '.csv'
        with (prediction_folder / filename).open('w', newline='') as stream:
            fields = ['unit_uid', 'animal', 'dataset', 'source_region', 'true_label', 'fold', *models]
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for j, i in enumerate(task['selected']):
                writer.writerow(dict(unit_uid=rows[i]['unit_uid'], animal=task['groups'][j],
                    dataset=rows[i]['dataset_id'], source_region=rows[i]['brain_region'],
                    true_label=task['labels'][j], fold=int(task['fold_ids'][j]),
                    **{name: predictions[j] for name, predictions in models.items()}))
    for filename, table in [('metrics.csv', metrics), ('fold_metrics.csv', fold_metrics),
                            ('class_recall.csv', recalls), ('paired_differences.csv', differences),
                            ('region_coverage.csv', region_coverage), ('cell_coverage.csv', cell_coverage)]:
        with (folder / filename).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    return metrics


def render_scores(folder, metrics, model_names):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    model_colors = {name: plt.get_cmap('tab20')(i % 20) for i, name in enumerate(model_names)}
    model_colors.update({'Firing rate only': '#999999', 'Dataset only': '#bbbbbb', 'Rate + dataset': '#777777'})
    for task, title, cohorts in [('brain_region', 'Brain-region linear decoding', ('VB', 'VC', 'IBL')),
                                 ('cell_type', 'Cell-type linear decoding', ('VB', 'VC', 'VB + VC'))]:
        fig, axes = plt.subplots(1, 3, figsize=(19, 7), layout='constrained', sharex=True)
        for ax, cohort in zip(axes, cohorts):
            table = {r['model']: r for r in metrics if r['task'] == task and r['cohort'] == cohort}
            names = [*model_names, *[name for name in ('Firing rate only', 'Dataset only', 'Rate + dataset') if name in table]]
            values = [100 * table[name]['balanced_accuracy'] for name in names]
            bars = ax.barh(range(len(names)), values, color=[model_colors[name] for name in names], height=.65)
            ax.bar_label(bars, fmt='%.1f', padding=4, fontsize=10)
            ax.invert_yaxis()
            first = table[names[0]]
            ax.axvline(100 * first['chance'], color='#555555', linestyle='--', linewidth=1, label='Chance')
            ax.set(yticks=range(len(names)), yticklabels=names, xlim=(0, 105), xticks=[0, 25, 50, 75, 100],
                   xlabel='Held-out-animal balanced accuracy (%)',
                   title=f"{cohort} · {first['classes']} classes · {first['neurons']:,} neurons")
            ax.spines[['top', 'right']].set_visible(False)
            ax.legend(frameon=False, loc='lower right', fontsize=9)
        fig.suptitle(title, fontsize=20)
        fig.savefig(Path(folder) / f'{task}_decoding.png', dpi=220, facecolor='white')
        plt.close(fig)
