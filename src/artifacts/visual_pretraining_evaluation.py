"""Matched biological and firing-rate probes for visual-only pretraining."""

import csv
import json
from pathlib import Path
from .lifecycle import resolve_path

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, r2_score, recall_score
from sklearn.model_selection import GroupKFold

from .brain_region_decoding import animal_folds, beryl_gray_mapping, paired_animal_bootstrap, region_cohorts, region_probe
from .collections import load_unit_means
from .embedding_overview import add_coding_labels
from .rate_variant_comparison import matched_order
from .store import file_digest, implementation_stamp, write_json
from .visual_cell_type_decoding import ORIGINAL, VARIANT, VC_ONLY, VC, visual_cohorts


VISUAL = 'Visual-only variant E10'
DATASETS = {'allen_visual_behavior': 'VB', 'allen_visual_coding': 'VC', 'ibl_brain_wide_bench_2026': 'IBL'}


def verify_window_subset(store, reference, candidate):
    """Allow fewer sessions/units, but require identical pooling times in shared sessions."""
    def bounds(collection):
        root = store.path('collections', collection)
        index = json.loads((root / 'index.json').read_text())
        return {(r['dataset_id'], r['session_id']): (r['windows'], file_digest(root / r['shard'] / 'windows.json'))
                for r in index['sessions']}
    original, selected = bounds(reference), bounds(candidate)
    if not selected or not selected.keys() <= original.keys():
        raise ValueError('Candidate sessions must be a nonempty subset of reference sessions')
    if any(original[key] != value for key, value in selected.items()):
        raise ValueError('Pooling windows differ between compared models')


def plot_decoding(path, metrics, task):
    import matplotlib.pyplot as plt

    cohorts = list(dict.fromkeys(r['cohort'] for r in metrics if r['task'] == task))
    colors = {'Firing rate only': '#aaaaaa', VC_ONLY: '#8d65b3', ORIGINAL: '#386cb0', VARIANT: '#1b9e77',
              VISUAL: '#df7843', 'Dataset only': '#ddaa55', 'Rate + dataset': '#b88455'}
    short = {'Firing rate only': 'FR', VC_ONLY: 'VC-only\noriginal', ORIGINAL: 'All-region\noriginal',
             VARIANT: 'All-region\nvariant', VISUAL: 'VIS-only\nvariant',
             'Dataset only': 'Dataset', 'Rate + dataset': 'FR +\ndataset'}
    fig, axes = plt.subplots(1, len(cohorts), figsize=(18, 5), layout='constrained', sharey=True)
    for ax, cohort in zip(np.atleast_1d(axes), cohorts):
        table = [r for r in metrics if r['task'] == task and r['cohort'] == cohort]
        bars = ax.bar(range(len(table)), [100 * r['balanced_accuracy'] for r in table],
                      color=[colors[r['model']] for r in table])
        ax.bar_label(bars, fmt='%.1f%%', padding=3, fontsize=9)
        ax.axhline(100 / table[0]['classes'], color='#777777', linestyle='--', label='Chance')
        ax.set(xticks=range(len(table)), xticklabels=[short[r['model']] for r in table], ylim=(0, 100),
               title=f"{cohort} · {table[0]['neurons']:,} neurons · {table[0]['classes']} classes")
        ax.tick_params(axis='x', labelsize=8)
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(frameon=False, fontsize=9)
    axes[0].set_ylabel('Held-out-animal balanced accuracy (%)')
    fig.suptitle(f"Visual cortex · {'cell type' if task == 'cell_type' else 'visual area'} decoding · epoch 10")
    fig.savefig(path, dpi=180, facecolor='white', bbox_inches='tight')
    plt.close(fig)


def evaluate_visual_pretraining(store, collections, labels_path, atlas_directory):
    atlas, labels_path = resolve_path(atlas_directory), resolve_path(labels_path).resolve(strict=True)
    mapping = beryl_gray_mapping(atlas)
    for name in [ORIGINAL, VARIANT]:
        verify_window_subset(store, collections[name], collections[VISUAL])
    verify_window_subset(store, collections[ORIGINAL], collections[VC_ONLY])
    recipe = dict(operation='visual_only_pretraining_evaluation_v1', models=collections,
        labels=dict(path=str(labels_path), sha256=file_digest(labels_path)),
        atlas_files={n: file_digest(atlas / n) for n in ['allen_structure_tree.csv', 'beryl.npy']},
        selection='same positive-rate visual neurons present in visual-only run; exact unit/animal/rate/window matching',
        classification='equal-prior LDA auto shrinkage; five stratified animal folds seed42; no tuning',
        region_selection='Beryl VIS areas with >=50 neurons and >=5 animals per dataset',
        firing_rate='raw-Hz OLS with intercept; five GroupKFold animal folds; per dataset and pooled',
        variant_features='255 content coordinates only',
        uncertainty='2000 paired animal bootstrap draws on fixed OOF predictions',
        implementation=implementation_stamp())
    with store.build('analyses', recipe, 'Visual-only pretraining evaluation',
                     [dict(kind='collections', id=value) for value in collections.values()]) as (stage, aid):
        if stage is None:
            return aid
        new_x, new_rows = load_unit_means(store, [collections[VISUAL]], max_rows=100000)
        if any(not (mapping.get(r['brain_region']) or '').startswith('VIS') for r in new_rows):
            raise ValueError('Visual-only collection contains a nonvisual neuron')
        wanted = {r['unit_uid'] for r in new_rows}
        matrices = {}
        for name in [ORIGINAL, VARIANT]:
            x, rows = load_unit_means(store, [collections[name]], max_rows=100000,
                                     row_filter=lambda row: row['unit_uid'] in wanted)
            if name == ORIGINAL:
                reference = add_coding_labels(rows, labels_path)
                if file_digest(labels_path) != recipe['labels']['sha256']:
                    raise ValueError('Annotations changed during analysis')
                matrices[name] = x
            else:
                matrices[name] = x[matched_order(reference, rows)]
        matrices[VISUAL] = new_x[matched_order(reference, new_rows)]
        if new_x.shape[1] != 255 or matrices[VARIANT].shape[1] != 255:
            raise ValueError('Variants must use content coordinates only')
        vc_rows = [r for r in reference if r['dataset_id'] == VC]
        vc_uids = {r['unit_uid'] for r in vc_rows}
        x, rows = load_unit_means(store, [collections[VC_ONLY]], max_rows=50000,
                                 row_filter=lambda row: row['unit_uid'] in vc_uids)
        vc_x = x[matched_order(vc_rows, rows)]
        vc_indices = {r['unit_uid']: i for i, r in enumerate(vc_rows)}
        cell_cohorts, cell_coverage = visual_cohorts(reference, mapping)
        area_cohorts, area_coverage = region_cohorts(reference, mapping)
        tasks = [('cell_type', name, selected) for name, selected in cell_cohorts.items()]
        tasks += [('visual_area', DATASETS[dataset], selected) for dataset, selected in area_cohorts.items()]
        metrics, predictions, recalls, differences = [], [], [], []
        for task, cohort, selected in tasks:
            labels = np.array([reference[i]['cell_type'] if task == 'cell_type'
                               else mapping[reference[i]['brain_region']] for i in selected])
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
            predicted_by_model = {}
            for name, values in features.items():
                predicted, fold_ids, _ = region_probe(values.astype(np.float64), labels, folds)
                predicted_by_model[name] = predicted
                record = dict(task=task, cohort=cohort, model=name, neurons=len(labels), animals=len(set(groups)),
                    classes=len(set(labels)), balanced_accuracy=float(balanced_accuracy_score(labels, predicted)),
                    macro_f1=float(f1_score(labels, predicted, average='macro')))
                metrics.append(record)
                print(json.dumps(record), flush=True)
                for label, score in zip(np.unique(labels), recall_score(labels, predicted, average=None)):
                    recalls.append(dict(task=task, cohort=cohort, model=name, label=label, recall=float(score)))
                predictions.extend(dict(task=task, cohort=cohort, model=name, unit_uid=reference[i]['unit_uid'],
                    animal=groups[j], dataset=reference[i]['dataset_id'], true_label=labels[j],
                    fold=int(fold_ids[j]), predicted=predicted[j]) for j, i in enumerate(selected))
            for baseline in features:
                if baseline == VISUAL:
                    continue
                low, high = paired_animal_bootstrap(labels, groups, predicted_by_model[baseline], predicted_by_model[VISUAL])
                differences.append(dict(task=task, cohort=cohort, reference=baseline, candidate=VISUAL,
                    difference=float(balanced_accuracy_score(labels, predicted_by_model[VISUAL]) -
                                     balanced_accuracy_score(labels, predicted_by_model[baseline])),
                    bootstrap_low=float(low), bootstrap_high=float(high)))
        rates = np.array([r['firing_rate_hz'] for r in reference])
        datasets = np.array([r['dataset_id'] for r in reference])
        subjects = np.array([r['subject_uid'] for r in reference])
        rate_metrics, rate_predictions = [], []
        for cohort in ['Combined', *DATASETS]:
            selected = np.flatnonzero((rates > 0) & (True if cohort == 'Combined' else datasets == cohort))
            folds = list(GroupKFold(5).split(selected, groups=subjects[selected]))
            for name, values in matrices.items():
                x, y = values[selected].astype(np.float64), rates[selected]
                predicted = np.empty(len(y)); assignments = np.empty(len(y), dtype=int)
                for fold, (train, test) in enumerate(folds):
                    predicted[test] = LinearRegression().fit(x[train], y[train]).predict(x[test])
                    assignments[test] = fold
                record = dict(cohort=DATASETS.get(cohort, cohort), model=name, neurons=len(y),
                              animals=len(set(subjects[selected])), raw_hz_r2=float(r2_score(y, predicted)))
                print(json.dumps(record), flush=True)
                rate_metrics.append(record)
                rate_predictions.extend(dict(cohort=record['cohort'], model=name, unit_uid=reference[i]['unit_uid'],
                    animal=subjects[i], true_hz=float(y[j]), predicted_hz=float(predicted[j]), fold=int(assignments[j]))
                    for j, i in enumerate(selected))
        for filename, table in [('metrics.csv', metrics), ('class_recall.csv', recalls),
                                ('paired_differences.csv', differences), ('cell_coverage.csv', cell_coverage),
                                ('area_coverage.csv', area_coverage), ('predictions.csv', predictions),
                                ('rate_metrics.csv', rate_metrics), ('rate_predictions.csv', rate_predictions)]:
            with (stage / filename).open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(table[0]))
                writer.writeheader(); writer.writerows(table)
        for task in ['cell_type', 'visual_area']:
            plot_decoding(stage / f'{task}_decoding.png', metrics, task)
        write_json(stage / 'index.json', dict(plots=['cell_type_decoding.png', 'visual_area_decoding.png'],
            metrics='metrics.csv', rate_metrics='rate_metrics.csv', matched_neurons=len(reference),
            caveats=['Held-out animals are excluded from decoder fitting, not encoder pretraining.',
                'IBL has no cell-type labels. VB uses optotagging labels and VC uses supplied LOLCAT annotations.',
                'Pooled Sst/Vip classes differ in dataset prevalence; dataset controls are required.',
                'Models differ in training population context and total optimizer updates; not an isolated ablation.',
                'Old embedding inference used all recorded units; new inference uses visual units only.',
                'Single pretrained seeds; bootstrap intervals condition on fixed fitted OOF predictions.',
                'Seven IBL visual neurons from singleton-visual sessions excluded from all comparisons.']))
    return aid
