"""Matched VC cell-type decoding across VC-only and joint pretrained encoders."""

import csv
import json
from pathlib import Path
from .lifecycle import resolve_path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score

from .brain_region_decoding import animal_folds, paired_animal_bootstrap, region_probe
from .collections import load_unit_means
from .embedding_overview import add_coding_labels
from .rate_variant_comparison import matched_order
from .store import file_digest, implementation_stamp, write_json
from .vc_region_decoding import DATASET, verify_pooling


def cell_type_cohort(rows):
    selected = np.array([i for i, row in enumerate(rows) if row['dataset_id'] == DATASET
                         and row['cell_type'] in {'Sst', 'Vip', 'Pvalb'} and row['firing_rate_hz'] > 0])
    coverage = []
    for label in ['Pvalb', 'Sst', 'Vip']:
        members = [rows[i] for i in selected if rows[i]['cell_type'] == label]
        animals = len({row['subject_uid'] for row in members})
        if animals < 5:
            raise ValueError(f'{label} needs at least five labeled animals; found {animals}')
        coverage.append(dict(cell_type=label, neurons=len(members), animals=animals))
    return selected, coverage


def analyze_cell_types(store, collections, labels_path):
    labels_path = resolve_path(labels_path).resolve(strict=True)
    annotation_digest = file_digest(labels_path)
    names = list(collections)
    reference_collection = collections[names[0]]
    for collection in list(collections.values())[1:]:
        verify_pooling(store, reference_collection, collection)
    recipe = dict(operation='vc_cell_type_decoding_v1', models=collections,
                  annotations=dict(path=str(labels_path), sha256=annotation_digest, column='lolcat_celltype'),
                  selection='positive firing rate; Pvalb/Sst/Vip only; wt is unlabeled, excluded',
                  validation='five stratified animal folds, seed42; same folds across models',
                  probe='LDA auto shrinkage, equal class priors, no tuning',
                  variant_representation='content coordinates only',
                  uncertainty='2000 paired animal bootstrap draws on fixed OOF predictions',
                  implementation=implementation_stamp())
    with store.build('analyses', recipe, 'VC cell-type decoding',
                     [dict(kind='collections', id=value) for value in collections.values()]) as (stage, aid):
        if stage is None:
            return aid
        predictions, fold_metrics = {}, []
        reference = None
        for name, collection in collections.items():
            x, rows = load_unit_means(store, [collection], max_rows=50000,
                                     row_filter=lambda row: row['dataset_id'] == DATASET)
            if reference is None:
                reference = add_coding_labels(rows, labels_path)
                if file_digest(labels_path) != annotation_digest:
                    raise ValueError('Annotations changed during analysis')
                selected, coverage = cell_type_cohort(reference)
                labels = np.array([reference[i]['cell_type'] for i in selected])
                subjects = np.array([reference[i]['subject_uid'] for i in selected])
                folds = animal_folds(labels, subjects)
                rate = np.array([[reference[i]['firing_rate_hz']] for i in selected])
                features = [('Firing rate only', rate), (name, x[selected])]
            else:
                x = x[matched_order(reference, rows)]
                features = [(name, x[selected])]
            for model, values in features:
                print(f'FIT {model}: {len(labels)} neurons, {len(set(subjects))} animals', flush=True)
                predicted, fold_ids, records = region_probe(values.astype(np.float64), labels, folds)
                predictions[model] = predicted
                for record in records:
                    record['test_classes'] = record.pop('test_regions')
                    fold_metrics.append(dict(model=model, **record))
        metrics, recalls, differences = [], [], []
        classes = np.unique(labels)
        for name, predicted in predictions.items():
            record = dict(model=name, neurons=len(labels), animals=len(set(subjects)),
                          balanced_accuracy=float(balanced_accuracy_score(labels, predicted)),
                          macro_f1=float(f1_score(labels, predicted, average='macro')), chance=1 / len(classes))
            metrics.append(record)
            print(json.dumps(record), flush=True)
            for label, recall in zip(classes, recall_score(labels, predicted, labels=classes, average=None)):
                recalls.append(dict(model=name, cell_type=label, recall=float(recall)))
        for baseline, candidate in [(names[0], names[1]), (names[0], names[2]), (names[1], names[2]),
                                    *[('Firing rate only', name) for name in names]]:
            low, high = paired_animal_bootstrap(labels, subjects, predictions[baseline], predictions[candidate])
            differences.append(dict(reference=baseline, candidate=candidate,
                balanced_accuracy_difference=float(balanced_accuracy_score(labels, predictions[candidate]) -
                                                   balanced_accuracy_score(labels, predictions[baseline])),
                bootstrap_low=float(low), bootstrap_high=float(high)))
        prediction_rows = [dict(unit_uid=reference[i]['unit_uid'], animal=subjects[j],
            region=reference[i]['brain_region'], cell_type=labels[j], fold=int(fold_ids[j]),
            **{name: values[j] for name, values in predictions.items()}) for j, i in enumerate(selected)]
        for filename, table in [('metrics.csv', metrics), ('class_recall.csv', recalls),
                                ('paired_differences.csv', differences), ('coverage.csv', coverage),
                                ('fold_metrics.csv', fold_metrics), ('predictions.csv', prediction_rows)]:
            with (stage / filename).open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(table[0]))
                writer.writeheader()
                writer.writerows(table)
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), layout='constrained')
        colors = ['#999999', '#8d65b3', '#386cb0', '#1b9e77']
        ticks = ['FR only', 'VC only\nepoch 10', 'Joint original\nepoch 10', 'Joint variant\nepoch 10']
        bars = axes[0].bar(range(4), [r['balanced_accuracy'] * 100 for r in metrics], color=colors)
        axes[0].bar_label(bars, fmt='%.1f%%', padding=4)
        axes[0].axhline(100 / 3, linestyle='--', color='#777777', label='Chance')
        axes[0].set(xticks=range(4), xticklabels=ticks, ylabel='Balanced accuracy (%)',
                    title='VC cell type · held-out animals', ylim=(0, 100))
        axes[0].legend(frameon=False)
        for k, name in enumerate(predictions):
            values = [next(r['recall'] for r in recalls if r['model'] == name and r['cell_type'] == label)
                      for label in classes]
            axes[1].bar(np.arange(3) + (k - 1.5) * .2, np.array(values) * 100, width=.2,
                        color=colors[k], label=ticks[k].replace('\n', ' '))
        axes[1].set(xticks=range(3), xticklabels=classes, ylabel='Recall (%)', title='Recall by cell type', ylim=(0, 100))
        axes[1].legend(frameon=False, fontsize=8)
        for ax in axes:
            ax.spines[['top', 'right']].set_visible(False)
        fig.savefig(stage / 'vc_cell_type_decoding.png', dpi=180, facecolor='white', bbox_inches='tight')
        plt.close(fig)
        write_json(stage / 'index.json', dict(plots=['vc_cell_type_decoding.png'], metrics='metrics.csv',
            caveats=['Labels from supplied lolcat_celltype CSV; not independent biological ground truth.',
                     'Animals held out from decoder fitting only, not encoder pretraining.',
                     'Each labeled animal contributes one cell type; animal effects remain a confound.',
                     'Single pretrained seed; intervals condition on fixed encoders and OOF predictions.',
                     'Joint models have more total training updates than VC-only.']))
    return aid
