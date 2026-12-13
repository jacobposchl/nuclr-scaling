"""Reuse verified probe predictions and compare matched checkpoint epochs."""

from collections import defaultdict
import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score

from .brain_region_decoding import paired_animal_bootstrap
from .variant_probe_decoding import VARIANTS, VARIANT_NAMES


def load_reference_results(folder, rows, tasks):
    folder = Path(folder)
    tables = {}
    integer_fields = {'neurons', 'animals', 'classes', 'dimensions', 'fold', 'test_neurons', 'test_classes'}
    float_fields = {'balanced_accuracy', 'macro_f1', 'chance', 'recall'}
    for filename in ('metrics', 'fold_metrics', 'class_recall'):
        with (folder / f'{filename}.csv').open() as stream:
            records = list(csv.DictReader(stream))
        grouped = defaultdict(list)
        for record in records:
            record = {k: int(v) if k in integer_fields else float(v) if k in float_fields else v
                      for k, v in record.items()}
            grouped[(f"{record['task']}/{record['cohort']}", record['model'])].append(record)
        tables[filename] = grouped
    results = defaultdict(dict)
    for task in tasks:
        filename = task['key'].replace('/', '_').replace(' + ', '_plus_') + '.csv'
        with (folder / 'predictions' / filename).open() as stream:
            saved = list(csv.DictReader(stream))
        if len(saved) != len(task['selected']):
            raise ValueError('Reference and new probe populations differ')
        for j, (i, old) in enumerate(zip(task['selected'], saved)):
            expected = dict(unit_uid=rows[i]['unit_uid'], animal=task['groups'][j],
                            dataset=rows[i]['dataset_id'], source_region=rows[i]['brain_region'],
                            true_label=task['labels'][j], fold=str(task['fold_ids'][j]))
            if any(old[field] != value for field, value in expected.items()):
                raise ValueError('Reference neuron identity, annotation, animal, or test fold differs')
        for key, records in tables['metrics'].items():
            if key[0] != task['key']:
                continue
            if len(records) != 1:
                raise ValueError('Duplicate reference metric')
            model, metric = key[1], records[0]
            predicted = np.array([r[model] for r in saved])
            if (not np.isclose(balanced_accuracy_score(task['labels'], predicted), metric['balanced_accuracy'])
                    or not np.isclose(f1_score(task['labels'], predicted, average='macro'), metric['macro_f1'])):
                raise ValueError('Reference metric and saved predictions disagree')
            results[model][task['key']] = dict(metric=metric, predicted=predicted,
                fold_metrics=tables['fold_metrics'][key], class_recall=tables['class_recall'][key])
    return dict(results)



def compare_epochs(folder, tasks, results, entries):
    from itertools import combinations

    epochs = {variant: sorted(int(e['epoch']) for e in entries if e['variant'] == variant)
              for variant in VARIANTS if any(e['variant'] == variant for e in entries)}
    table = []
    for task in tasks:
        predictions = {result[task['key']]['metric']['model']: result[task['key']]['predicted']
                       for result in results if task['key'] in result}
        for variant, available in epochs.items():
            name = VARIANT_NAMES[VARIANTS.index(variant)]
            for first, last in combinations(available, 2):
                early, late = predictions[f'{name} E{first}'], predictions[f'{name} E{last}']
                early_score = float(balanced_accuracy_score(task['labels'], early))
                late_score = float(balanced_accuracy_score(task['labels'], late))
                low, high = paired_animal_bootstrap(task['labels'], task['groups'], early, late)
                table.append(dict(task=task['task'], cohort=task['cohort'], variant=variant,
                    epoch_from=first, epoch_to=last, neurons=len(early), animals=len(set(task['groups'])),
                    classes=len(set(task['labels'])), from_balanced_accuracy=early_score,
                    to_balanced_accuracy=late_score, change_pp=100 * (late_score - early_score),
                    bootstrap_low_pp=100 * low, bootstrap_high_pp=100 * high))
    if not table:
        raise ValueError('No matched epoch pairs to compare')
    with (Path(folder) / 'epoch_comparison.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    return table


def render_epoch_comparison(folder, metrics, entries, baseline_metrics=(), *, matching_dataset_only=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    variants = [v for v in VARIANTS if any(e['variant'] == v for e in entries)]
    per_dataset = {'10m-vb': 'VB', '10m-vc': 'VC', '10m-ibl': 'IBL'}
    if matching_dataset_only and baseline_metrics:
        raise ValueError('Use per-dataset epoch curves or fixed baselines, not both')
    colors = dict(zip(VARIANTS, ['#4477aa', '#66ccee', '#228833', '#aa3377', '#b59a18', '#ee7733', '#884499']))
    epochs = sorted({int(e['epoch']) for e in entries})
    legend = [Line2D([], [], color=colors[v], marker='D' if v == '42m-deep' else 'o', linewidth=2,
                     label=VARIANT_NAMES[VARIANTS.index(v)]) for v in variants
              if not matching_dataset_only or v not in per_dataset]
    if matching_dataset_only and any(v in per_dataset for v in variants):
        legend.append(Line2D([], [], color='#333333', marker='o', linestyle='--', linewidth=1.8,
                             label='10M per-dataset'))
    baselines = {(r['task'], r['cohort']): r for r in baseline_metrics}
    if len(baselines) != len(baseline_metrics):
        raise ValueError('Provide at most one baseline per task and cohort')
    if baselines:
        legend.append(Line2D([], [], color='#333333', linestyle='--', linewidth=1.8,
                             label='NuCLR E10 (per-dataset)'))
    for task, title, cohorts in [('brain_region', 'Brain-region linear decoding', ('VB', 'VC', 'IBL')),
                                 ('cell_type', 'Cell-type linear decoding', ('VB', 'VC', 'VB + VC'))]:
        fig, axes = plt.subplots(1, 3, figsize=(18, 6.5))
        fig.subplots_adjust(left=.055, right=.985, top=.78, bottom=.12, wspace=.25)
        for ax, cohort in zip(axes, cohorts):
            table = {r['model']: r for r in metrics if r['task'] == task and r['cohort'] == cohort}
            all_values = []
            for variant in variants:
                if matching_dataset_only and variant in per_dataset and per_dataset[variant] != cohort:
                    continue
                name = VARIANT_NAMES[VARIANTS.index(variant)]
                available = sorted(int(e['epoch']) for e in entries if e['variant'] == variant)
                scores = [100 * table[f'{name} E{epoch}']['balanced_accuracy'] for epoch in available]
                all_values.extend(scores)
                is_reference = matching_dataset_only and variant in per_dataset
                ax.plot(available, scores, color='#333333' if is_reference else colors[variant],
                        linestyle='--' if is_reference else '-',
                        marker='D' if variant == '42m-deep' else 'o',
                        markersize=7 if variant == '42m-deep' else 6, linewidth=2.2,
                        zorder=4 if variant == '42m-deep' else 3)
            first = next(iter(table.values()))
            baseline = baselines.get((task, cohort))
            if baseline is not None:
                if any(baseline[field] != first[field] for field in ('neurons', 'animals', 'classes')):
                    raise ValueError(f'Baseline population differs for {task}/{cohort}')
                score = 100 * baseline['balanced_accuracy']
                all_values.append(score)
                ax.axhline(score, color='#333333', linestyle='--', linewidth=1.8)
            # Panel-specific ranges keep epoch changes readable without mixing class sets.
            span = max(all_values) - min(all_values)
            padding = max(2., span * .18)
            ax.set(xticks=epochs, xlabel='Pretraining epoch',
                   ylabel='Held-out-animal balanced accuracy (%)',
                   ylim=(max(0, min(all_values)-padding), min(100, max(all_values)+padding)),
                   title=f"{cohort} · {first['classes']} classes · {first['neurons']:,} neurons")
            ax.spines[['top', 'right']].set_visible(False)
            ax.grid(axis='y', color='#dddddd', linewidth=.6)
            ax.set_axisbelow(True)
        fig.suptitle(title, fontsize=21, y=.97)
        fig.legend(handles=legend, loc='upper center', bbox_to_anchor=(.5, .91), ncols=min(5, len(legend)),
                   frameon=False, fontsize=12)
        fig.savefig(Path(folder) / f'{task}_decoding_epochs.png', dpi=220, facecolor='white')
        plt.close(fig)
