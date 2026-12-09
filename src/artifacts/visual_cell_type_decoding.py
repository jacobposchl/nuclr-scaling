"""Post-pretraining visual-cortex cell-type decoding within and across datasets."""

import csv
import json
from pathlib import Path
from .lifecycle import resolve_path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score

from .brain_region_decoding import animal_folds, beryl_gray_mapping, paired_animal_bootstrap, region_probe
from .collections import load_unit_means
from .embedding_overview import add_coding_labels
from .rate_variant_comparison import matched_order
from .store import file_digest, implementation_stamp, write_json
from .vc_region_decoding import verify_pooling


VB = 'allen_visual_behavior'
VC = 'allen_visual_coding'
ORIGINAL = 'Joint original E10'
VARIANT = 'Joint variant E10'
VC_ONLY = 'VC only E10'


def visual_cohorts(rows, mapping):
    unknown = {r['brain_region'] for r in rows} - mapping.keys()
    if unknown:
        raise ValueError(f'Unknown atlas regions: {sorted(unknown)}')
    visual = [i for i, r in enumerate(rows) if (mapping[r['brain_region']] or '').startswith('VIS')
              and r['firing_rate_hz'] > 0]
    coverage = []
    for dataset in sorted({r['dataset_id'] for r in rows}):
        members = [rows[i] for i in visual if rows[i]['dataset_id'] == dataset]
        for label in sorted({r['cell_type'] for r in members}):
            group = [r for r in members if r['cell_type'] == label]
            coverage.append(dict(dataset=dataset, cell_type=label, neurons=len(group),
                                 animals=len({r['subject_uid'] for r in group})))
    definitions = [('VC', {VC}, {'Pvalb', 'Sst', 'Vip'}), ('VB', {VB}, {'Sst', 'Vip'}),
                   ('VB + VC', {VB, VC}, {'Sst', 'Vip'})]
    cohorts = {}
    for name, datasets, labels in definitions:
        selected = np.array([i for i in visual if rows[i]['dataset_id'] in datasets
                             and rows[i]['cell_type'] in labels], dtype=int)
        for label in labels:
            animals = {rows[i]['subject_uid'] for i in selected if rows[i]['cell_type'] == label}
            if len(animals) < 5:
                raise ValueError(f'{name}/{label} needs five labeled animals; found {len(animals)}')
        cohorts[name] = selected
    return cohorts, coverage


def plot_scores(path, metrics):
    import matplotlib.pyplot as plt

    colors = {'Firing rate only': '#999999', VC_ONLY: '#8d65b3', ORIGINAL: '#386cb0', VARIANT: '#1b9e77',
              'Dataset only': '#ddaa55', 'Rate + dataset': '#b88455'}
    short = {'Firing rate only': 'FR only', VC_ONLY: 'VC only', ORIGINAL: 'Joint\noriginal',
             VARIANT: 'Joint\nvariant', 'Dataset only': 'Dataset\nonly', 'Rate + dataset': 'FR +\ndataset'}
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), layout='constrained', sharey=True)
    for ax, cohort in zip(axes, ['VC', 'VB', 'VB + VC']):
        table = [r for r in metrics if r['cohort'] == cohort]
        bars = ax.bar(range(len(table)), [100 * r['balanced_accuracy'] for r in table],
                      color=[colors[r['model']] for r in table])
        ax.bar_label(bars, fmt='%.1f%%', padding=3, fontsize=9)
        ax.axhline(100 / table[0]['classes'], color='#777777', linestyle='--', label='Chance')
        ax.set(xticks=range(len(table)), xticklabels=[short[r['model']] for r in table], ylim=(0, 100),
               title=f"{cohort} · {table[0]['neurons']:,} neurons · {table[0]['classes']} types")
        ax.tick_params(axis='x', labelsize=9)
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(frameon=False, fontsize=9)
    axes[0].set_ylabel('Held-out-animal balanced accuracy (%)')
    fig.suptitle('Visual cortex cell-type decoding · epoch 10')
    fig.savefig(path, dpi=180, facecolor='white', bbox_inches='tight')
    plt.close(fig)


def analyze_visual_cell_types(store, collections, labels_path, atlas_directory):
    labels_path, atlas = resolve_path(labels_path).resolve(strict=True), resolve_path(atlas_directory).resolve(strict=True)
    mapping = beryl_gray_mapping(atlas)
    annotation_digest = file_digest(labels_path)
    verify_pooling(store, collections[ORIGINAL], collections[VARIANT], dataset=None)
    verify_pooling(store, collections[ORIGINAL], collections[VC_ONLY])
    recipe = dict(operation='visual_cortex_cell_type_decoding_v1', models=collections,
        annotations=dict(path=str(labels_path), sha256=annotation_digest, column='lolcat_celltype'),
        atlas_files={name: file_digest(atlas / name) for name in ['allen_structure_tree.csv', 'beryl.npy']},
        selection='Post-pretraining Beryl VIS regions, positive firing rate, explicit cell types only',
        cohorts={'VC': ['Pvalb', 'Sst', 'Vip'], 'VB': ['Sst', 'Vip'], 'VB + VC': ['Sst', 'Vip']},
        validation='five stratified animal folds per cohort, seed42; same folds across models',
        probe='LDA auto shrinkage, equal class priors, no tuning',
        controls=['raw firing rate', 'dataset identity and raw rate + dataset in pooled cohort'],
        variant_representation='content coordinates only',
        uncertainty='2000 paired animal bootstrap draws on fixed OOF predictions',
        implementation=implementation_stamp())
    with store.build('analyses', recipe, 'Visual cortex cell-type decoding',
                     [dict(kind='collections', id=value) for value in collections.values()]) as (stage, aid):
        if stage is None:
            return aid
        is_visual = lambda row: (mapping.get(row['brain_region']) or '').startswith('VIS')
        x, rows = load_unit_means(store, [collections[ORIGINAL]], max_rows=100000, row_filter=is_visual)
        reference = add_coding_labels(rows, labels_path)
        if file_digest(labels_path) != annotation_digest:
            raise ValueError('Annotations changed during analysis')
        cohorts, coverage = visual_cohorts(reference, mapping)
        matrices = {ORIGINAL: x}
        x, rows = load_unit_means(store, [collections[VARIANT]], max_rows=100000, row_filter=is_visual)
        matrices[VARIANT] = x[matched_order(reference, rows)]
        vc_reference = [r for r in reference if r['dataset_id'] == VC]
        x, rows = load_unit_means(store, [collections[VC_ONLY]], max_rows=50000, row_filter=is_visual)
        vc_x = x[matched_order(vc_reference, rows)]
        vc_indices = {r['unit_uid']: i for i, r in enumerate(vc_reference)}
        metrics, recalls, differences, prediction_rows, fold_metrics = [], [], [], [], []
        for cohort, selected in cohorts.items():
            labels = np.array([reference[i]['cell_type'] for i in selected])
            groups = np.array([reference[i]['subject_uid'] for i in selected])
            folds = animal_folds(labels, groups)
            rate = np.array([[reference[i]['firing_rate_hz']] for i in selected])
            features = {'Firing rate only': rate}
            if cohort == 'VB + VC':
                dataset = np.array([[float(reference[i]['dataset_id'] == VC)] for i in selected])
                features.update({'Dataset only': dataset, 'Rate + dataset': np.column_stack([rate, dataset])})
            if cohort == 'VC':
                features[VC_ONLY] = vc_x[[vc_indices[reference[i]['unit_uid']] for i in selected]]
            features.update({name: values[selected] for name, values in matrices.items()})
            predictions = {}
            for name, values in features.items():
                predicted, fold_ids, records = region_probe(values.astype(np.float64), labels, folds)
                predictions[name] = predicted
                record = dict(cohort=cohort, model=name, neurons=len(labels), animals=len(set(groups)),
                    classes=len(set(labels)), balanced_accuracy=float(balanced_accuracy_score(labels, predicted)),
                    macro_f1=float(f1_score(labels, predicted, average='macro')))
                metrics.append(record)
                print(json.dumps(record), flush=True)
                for row in records:
                    row['test_classes'] = row.pop('test_regions')
                    fold_metrics.append(dict(cohort=cohort, model=name, **row))
                for label, recall in zip(np.unique(labels), recall_score(labels, predicted, average=None)):
                    recalls.append(dict(cohort=cohort, model=name, cell_type=label, recall=float(recall)))
                prediction_rows.extend(dict(cohort=cohort, model=name, unit_uid=reference[i]['unit_uid'],
                    animal=groups[j], dataset=reference[i]['dataset_id'], region=reference[i]['brain_region'],
                    cell_type=labels[j], fold=int(fold_ids[j]), predicted=predicted[j]) for j, i in enumerate(selected))
            pairs = [(ORIGINAL, VARIANT), ('Firing rate only', ORIGINAL), ('Firing rate only', VARIANT)]
            if cohort == 'VC':
                pairs += [(VC_ONLY, ORIGINAL), (VC_ONLY, VARIANT)]
            if cohort == 'VB + VC':
                pairs += [('Rate + dataset', ORIGINAL), ('Rate + dataset', VARIANT)]
            for baseline, candidate in pairs:
                low, high = paired_animal_bootstrap(labels, groups, predictions[baseline], predictions[candidate])
                differences.append(dict(cohort=cohort, reference=baseline, candidate=candidate,
                    balanced_accuracy_difference=float(balanced_accuracy_score(labels, predictions[candidate]) -
                                                       balanced_accuracy_score(labels, predictions[baseline])),
                    bootstrap_low=float(low), bootstrap_high=float(high)))
        for filename, table in [('metrics.csv', metrics), ('class_recall.csv', recalls),
                                ('paired_differences.csv', differences), ('coverage.csv', coverage),
                                ('fold_metrics.csv', fold_metrics), ('predictions.csv', prediction_rows)]:
            with (stage / filename).open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(table[0]))
                writer.writeheader()
                writer.writerows(table)
        plot_scores(stage / 'visual_cell_type_decoding.png', metrics)
        write_json(stage / 'index.json', dict(plots=['visual_cell_type_decoding.png'], metrics='metrics.csv',
            caveats=['IBL visual cortex included in coverage but has no cell-type labels for supervised evaluation.',
                'VB has Sst/Vip labels, VC has Pvalb/Sst/Vip; pooled comparison uses shared Sst/Vip only.',
                'VB optotagging and supplied VC lolcat_celltype labels have different provenance.',
                'VB has only 35 labeled visual Vip neurons; class-balanced scores remain uncertain.',
                'Held-out animals refer to decoder fitting, not encoder pretraining.',
                'Fixed pretrained seeds and OOF predictions; joint models have more training updates than VC-only.',
                'Pooled evaluation is mixed-dataset animal generalization, not held-out-dataset transfer.']))
    return aid
