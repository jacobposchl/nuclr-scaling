"""Matched biological decoding for a baseline and content-only variant."""

from collections import Counter
import csv
import json
from pathlib import Path
from .lifecycle import resolve_path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score

from .brain_region_decoding import (
    animal_folds, beryl_gray_mapping, paired_animal_bootstrap, region_cohorts, region_probe,
)
from .collections import load_unit_means
from .embedding_overview import add_coding_labels
from .rate_variant_comparison import matched_order
from .store import file_digest, implementation_stamp, write_json
from .vc_region_decoding import verify_pooling


DATASETS = {'allen_visual_behavior': 'VB', 'allen_visual_coding': 'VC',
            'ibl_brain_wide_bench_2026': 'IBL'}
# Include VISa/VISrl, which the atlas places under PTLp, but never visceral VISC.
VISUAL_AREAS = {'VISp', 'VISal', 'VISam', 'VISl', 'VISpm', 'VISrl', 'VISli', 'VISa', 'VISpl', 'VISpor'}


def shared_region_cohorts(rows, mapping):
    cohorts, coverage = region_cohorts(rows, mapping)
    if set(cohorts) != set(DATASETS):
        raise ValueError('Shared-region comparison requires all three datasets')
    shared = set.intersection(*[{mapping[rows[i]['brain_region']] for i in indices}
                                for indices in cohorts.values()]) & VISUAL_AREAS
    if len(shared) < 2:
        raise ValueError('Fewer than two visual areas meet support thresholds in every dataset')
    cohorts = {dataset: np.array([i for i in indices if mapping[rows[i]['brain_region']] in shared])
               for dataset, indices in cohorts.items()}
    for row in coverage:
        row['meets_dataset_support'] = row['included']
        row['included'] = row['included'] and row['region'] in shared
    return cohorts, coverage, sorted(shared)


def cell_cohorts(rows):
    definitions = [('VB', {'allen_visual_behavior'}, {'Sst', 'Vip'}),
                   ('VC', {'allen_visual_coding'}, {'Pvalb', 'Sst', 'Vip'}),
                   ('VB + VC', {'allen_visual_behavior', 'allen_visual_coding'}, {'Sst', 'Vip'})]
    cohorts, coverage = {}, []
    for name, datasets, labels in definitions:
        selected = np.array([i for i, row in enumerate(rows) if row['dataset_id'] in datasets
                             and row['cell_type'] in labels and row['firing_rate_hz'] > 0], dtype=int)
        for label in sorted(labels):
            members = [rows[i] for i in selected if rows[i]['cell_type'] == label]
            animals = len({row['subject_uid'] for row in members})
            if animals < 5:
                raise ValueError(f'{name}/{label} requires five labeled animals; found {animals}')
            coverage.append(dict(cohort=name, label=label, neurons=len(members), animals=animals))
        cohorts[name] = selected
    return cohorts, coverage


def plot_scores(path, metrics, task, names, visual_only=False, shared_visual_regions=False):
    import matplotlib.pyplot as plt

    colors = {'Firing rate only': '#aaaaaa', names[0]: '#386cb0', names[1]: '#1b9e77',
              'Dataset only': '#ddaa55', 'Rate + dataset': '#b88455'}
    short = {'Firing rate only': 'FR only', names[0]: names[0].replace(' epoch ', '\nepoch '),
             names[1]: names[1].replace(' epoch ', '\nepoch '),
             'Dataset only': 'Dataset', 'Rate + dataset': 'FR +\ndataset'}
    cohorts = list(dict.fromkeys(row['cohort'] for row in metrics if row['task'] == task))
    fig, axes = plt.subplots(1, len(cohorts), figsize=(17, 5), layout='constrained', sharey=True)
    for ax, cohort in zip(np.atleast_1d(axes), cohorts):
        table = [row for row in metrics if row['task'] == task and row['cohort'] == cohort]
        bars = ax.bar(range(len(table)), [100 * row['balanced_accuracy'] for row in table],
                      color=[colors[row['model']] for row in table])
        ax.bar_label(bars, fmt='%.1f%%', padding=3, fontsize=9)
        ax.axhline(100 / table[0]['classes'], color='#777777', linestyle='--', label='Chance')
        ax.set(xticks=range(len(table)), xticklabels=[short[row['model']] for row in table],
               ylim=(0, 100), title=f"{cohort} · {table[0]['classes']} classes · {table[0]['neurons']:,} neurons")
        ax.tick_params(axis='x', labelsize=9)
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(frameon=False, fontsize=9)
    axes[0].set_ylabel('Held-out-animal balanced accuracy (%)')
    title = 'Brain-region decoding' if task == 'brain_region' else 'Cell-type decoding'
    prefix = 'Shared visual areas · ' if shared_visual_regions else 'Visual cortex · ' if visual_only else ''
    fig.suptitle(prefix + title)
    fig.savefig(path, dpi=180, facecolor='white', bbox_inches='tight')
    plt.close(fig)


def evaluate_checkpoint_pair(store, collections, labels_path, atlas_directory, visual_only=False,
                             shared_visual_regions=False):
    names = list(collections)
    if len(names) != 2:
        raise ValueError('Expected baseline followed by content-only variant')
    verify_pooling(store, collections[names[0]], collections[names[1]], dataset=None)
    labels_path, atlas = resolve_path(labels_path).resolve(strict=True), resolve_path(atlas_directory).resolve(strict=True)
    mapping = beryl_gray_mapping(atlas)
    recipe = dict(operation='matched_checkpoint_biological_decoding_v1', models=collections,
        labels=dict(path=str(labels_path), sha256=file_digest(labels_path)),
        atlas_files={name: file_digest(atlas / name) for name in ['allen_structure_tree.csv', 'beryl.npy']},
        selection=('Shared supported visual areas only' if shared_visual_regions else
                   'Beryl visual areas only' if visual_only else 'All regions')
                  + '; same neurons and pooling windows; positive firing rate',
        tasks=['brain_region'] if shared_visual_regions else ['brain_region', 'cell_type'],
        region_selection='Beryl gray-matter regions with >=50 neurons and >=5 animals per dataset',
        cell_selection=None if shared_visual_regions else
                       'VB Sst/Vip; VC Pvalb/Sst/Vip; pooled shared Sst/Vip; exclude unlabeled',
        classification='LDA auto shrinkage, equal class priors, no tuning; five stratified animal folds seed42',
        controls='Raw firing rate' if shared_visual_regions else
                 'Raw firing rate; dataset and rate+dataset for pooled cell types',
        variant_features='255 content coordinates only; baseline 256 coordinates',
        uncertainty='2000 paired animal bootstrap draws on fixed OOF predictions',
        implementation=implementation_stamp())
    with store.build('analyses', recipe, 'Transferred checkpoint biological decoding',
                     [dict(kind='collections', id=value) for value in collections.values()]) as (stage, aid):
        if stage is None:
            return aid
        matrices, reference = {}, None
        for name, collection in collections.items():
            x, rows = load_unit_means(store, [collection], max_rows=200000)
            if reference is None:
                reference = add_coding_labels(rows, labels_path)
                matrices[name] = x
            else:
                matrices[name] = x[matched_order(reference, rows)]
            if not np.isfinite(x).all():
                raise ValueError(f'Nonfinite embeddings: {name}')
        if matrices[names[0]].shape[1] != 256 or matrices[names[1]].shape[1] != 255:
            raise ValueError('Expected baseline 256 dimensions and variant 255 content dimensions')
        if file_digest(labels_path) != recipe['labels']['sha256']:
            raise ValueError('Cell-type annotations changed during analysis')
        if visual_only or shared_visual_regions:
            unknown = {row['brain_region'] for row in reference} - mapping.keys()
            if unknown:
                raise ValueError(f'Unknown atlas regions: {sorted(unknown)}')
            selected = np.array([i for i, row in enumerate(reference)
                                 if mapping[row['brain_region']] in VISUAL_AREAS], dtype=int)
            reference = [reference[i] for i in selected]
            matrices = {name: values[selected] for name, values in matrices.items()}
            if {row['dataset_id'] for row in reference} != set(DATASETS):
                raise ValueError('Expected visual-cortex neurons from all three datasets')
        shared_labels = None
        if shared_visual_regions:
            regions, region_coverage, shared_labels = shared_region_cohorts(reference, mapping)
            cells, cell_coverage = {}, []
            print(f'SHARED VISUAL AREAS: {", ".join(shared_labels)}', flush=True)
        else:
            regions, region_coverage = region_cohorts(reference, mapping)
            cells, cell_coverage = cell_cohorts(reference)
        tasks = [('brain_region', DATASETS[dataset], selected) for dataset, selected in regions.items()]
        tasks += [('cell_type', name, selected) for name, selected in cells.items()]
        metrics, predictions, recalls, differences, fold_metrics = [], [], [], [], []
        for task, cohort, selected in tasks:
            y = np.array([reference[i]['cell_type'] if task == 'cell_type'
                          else mapping[reference[i]['brain_region']] for i in selected])
            groups = np.array([reference[i]['subject_uid'] for i in selected])
            folds = animal_folds(y, groups)
            rate = np.array([[reference[i]['firing_rate_hz']] for i in selected])
            features = {'Firing rate only': rate}
            if cohort == 'VB + VC':
                dataset = np.array([[float(reference[i]['dataset_id'] == 'allen_visual_coding')] for i in selected])
                features.update({'Dataset only': dataset, 'Rate + dataset': np.column_stack([rate, dataset])})
            features.update({name: values[selected] for name, values in matrices.items()})
            predicted_by_model = {}
            for name, values in features.items():
                print(f'FIT {task} {cohort} {name}: {len(y):,} neurons, {len(set(y))} classes', flush=True)
                predicted, fold_ids, records = region_probe(values.astype(np.float64), y, folds)
                predicted_by_model[name] = predicted
                record = dict(task=task, cohort=cohort, model=name, neurons=len(y), animals=len(set(groups)),
                    classes=len(set(y)), balanced_accuracy=float(balanced_accuracy_score(y, predicted)),
                    macro_f1=float(f1_score(y, predicted, average='macro')), chance=1 / len(set(y)))
                metrics.append(record)
                print(json.dumps(record), flush=True)
                for row in records:
                    row['test_classes'] = row.pop('test_regions')
                    fold_metrics.append(dict(task=task, cohort=cohort, model=name, **row))
                for label, score in zip(np.unique(y), recall_score(y, predicted, average=None, zero_division=0)):
                    recalls.append(dict(task=task, cohort=cohort, model=name, label=label, recall=float(score),
                                        neurons=int(np.sum(y == label)), animals=len(set(groups[y == label]))))
                predictions.extend(dict(task=task, cohort=cohort, model=name, unit_uid=reference[i]['unit_uid'],
                    animal=groups[j], dataset=reference[i]['dataset_id'], source_region=reference[i]['brain_region'],
                    true_label=y[j], fold=int(fold_ids[j]), predicted=predicted[j]) for j, i in enumerate(selected))
            pairs = [(names[0], names[1]), *[('Firing rate only', name) for name in names]]
            if cohort == 'VB + VC':
                pairs += [('Dataset only', name) for name in names]
                pairs += [('Rate + dataset', name) for name in names]
            for baseline, candidate in pairs:
                low, high = paired_animal_bootstrap(y, groups, predicted_by_model[baseline], predicted_by_model[candidate])
                differences.append(dict(task=task, cohort=cohort, reference=baseline, candidate=candidate,
                    difference=float(balanced_accuracy_score(y, predicted_by_model[candidate]) -
                                     balanced_accuracy_score(y, predicted_by_model[baseline])),
                    bootstrap_low=float(low), bootstrap_high=float(high)))
        for filename, table in [('metrics.csv', metrics), ('class_recall.csv', recalls),
                                ('paired_differences.csv', differences), ('cell_coverage.csv', cell_coverage),
                                ('region_coverage.csv', region_coverage), ('fold_metrics.csv', fold_metrics),
                                ('predictions.csv', predictions)]:
            if not table:
                continue
            with (stage / filename).open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(table[0]))
                writer.writeheader()
                writer.writerows(table)
        for task in recipe['tasks']:
            plot_scores(stage / f'{task}_decoding.png', metrics, task, names, visual_only=visual_only,
                        shared_visual_regions=shared_visual_regions)
        write_json(stage / 'index.json', dict(plots=[f'{task}_decoding.png' for task in recipe['tasks']],
            shared_visual_regions=shared_labels,
            metrics='metrics.csv', matched_neurons=len(reference), dataset_neurons=dict(Counter(r['dataset_id'] for r in reference)),
            caveats=['Animal holdout applies to decoder fitting only, not encoder pretraining.',
                'Separate within-dataset decoders; not held-out-dataset transfer.',
                'Region class sets are identical across datasets.' if shared_visual_regions else
                'Region class sets differ by dataset; compare models within each dataset.',
                *([] if shared_visual_regions else [
                    'VB optotagging and VC supplied LOLCAT labels differ in provenance; IBL has no cell-type labels.',
                    'Pooled cell-type decoding uses shared Sst/Vip labels and is not held-out-dataset transfer.']),
                'Baseline has 30 epochs and variant 29; this is not an exactly matched training-length ablation.',
                'Intervals condition on fixed encoders and OOF predictions; no between-seed uncertainty.']))
    return aid
