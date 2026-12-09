"""Source-only linear decoders evaluated on another dataset's shared labels."""

import csv
import itertools
from pathlib import Path
from .lifecycle import resolve_path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score

from .brain_region_decoding import beryl_gray_mapping, region_cohorts
from .checkpoint_decoding import shared_region_cohorts
from .collections import load_unit_means
from .embedding_overview import add_coding_labels
from .rate_variant_comparison import matched_order
from .store import file_digest, implementation_stamp, write_json
from .vc_region_decoding import verify_pooling


DATASETS = {'allen_visual_behavior': 'VB', 'allen_visual_coding': 'VC',
            'ibl_brain_wide_bench_2026': 'IBL'}
COLORS = ['#386cb0', '#1b9e77', '#8261b3', '#df8b34']
RATE_MODEL = 'Firing rate only'


def transfer_cohorts(rows, mapping, shared_visual_regions=False):
    if shared_visual_regions:
        regions, region_coverage, _ = shared_region_cohorts(rows, mapping)
    else:
        regions, region_coverage = region_cohorts(rows, mapping)
    if set(regions) != set(DATASETS):
        raise ValueError('Transfer comparison requires all three datasets')
    cell_indices, cell_coverage = {}, []
    for dataset in ([] if shared_visual_regions else list(DATASETS)[:2]):
        cell_indices[dataset] = np.array([i for i, row in enumerate(rows)
            if row['dataset_id'] == dataset and row['firing_rate_hz'] > 0
            and row['cell_type'] in {'Sst', 'Vip'}], dtype=int)
        for label in ['Sst', 'Vip']:
            members = [rows[i] for i in cell_indices[dataset] if rows[i]['cell_type'] == label]
            animals = len({row['subject_uid'] for row in members})
            if animals < 5:
                raise ValueError(f'{dataset}/{label} requires five labeled animals; found {animals}')
            cell_coverage.append(dict(dataset=dataset, label=label, neurons=len(members), animals=animals))
    tasks = []
    for task, cohorts in [('brain_region', regions), ('cell_type', cell_indices)]:
        if not cohorts:
            continue
        labels = np.array([mapping[row['brain_region']] if task == 'brain_region'
                           else row['cell_type'] for row in rows], dtype=object)
        for left, right in itertools.combinations(cohorts, 2):
            shared = sorted(set(labels[cohorts[left]]) & set(labels[cohorts[right]]))
            if len(shared) < 2:
                raise ValueError(f'{task}: fewer than two shared labels for {left}/{right}')
            selected = {ds: cohorts[ds][np.isin(labels[cohorts[ds]], shared)] for ds in [left, right]}
            for source, target in [(left, right), (right, left)]:
                train, test = selected[source], selected[target]
                source_animals = {rows[i]['subject_uid'] for i in train}
                target_animals = {rows[i]['subject_uid'] for i in test}
                if source_animals & target_animals:
                    raise ValueError('An animal belongs to both source and target cohorts')
                tasks.append(dict(task=task, source=source, target=target, classes=shared,
                    train=train, test=test, y_train=labels[train].astype(str), y_test=labels[test].astype(str),
                    source_animals=len(source_animals), target_animals=len(target_animals)))
    return tasks, region_coverage, cell_coverage


def transfer_predictions(train_x, train_labels, test_x):
    """Fit every parameter on source neurons; never center or adapt to the target."""
    train_x, test_x = np.asarray(train_x, dtype=np.float64), np.asarray(test_x, dtype=np.float64)
    if train_x.ndim != 2 or test_x.ndim != 2 or train_x.shape[1] != test_x.shape[1]:
        raise ValueError('Source and target must have matching feature dimensions')
    if not np.isfinite(train_x).all() or not np.isfinite(test_x).all():
        raise ValueError('Transfer features must be finite')
    classes = np.unique(train_labels)
    if len(classes) < 2:
        raise ValueError('Need at least two source classes')
    model = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto',
                                      priors=np.full(len(classes), 1 / len(classes)))
    model.fit(train_x, train_labels)
    return model.predict(test_x)


def bootstrap_target_scores(labels, groups, predictions, repeats=2000):
    """Paired target-animal draws, keeping the full class set in every draw."""
    classes, y = np.unique(labels, return_inverse=True)
    subjects, g = np.unique(groups, return_inverse=True)
    counts = np.zeros((len(subjects), len(classes)))
    np.add.at(counts, (g, y), 1)
    rng = np.random.default_rng(42)
    accepted, remaining = [], repeats
    for _ in range(20):
        weights = rng.multinomial(len(subjects), np.full(len(subjects), 1 / len(subjects)), remaining)
        valid = (weights @ counts > 0).all(axis=1)
        accepted.append(weights[valid])
        remaining -= int(valid.sum())
        if not remaining:
            break
    if remaining:
        raise ValueError('Too few target-animal bootstrap draws include all labels')
    weights = np.concatenate(accepted)
    denominators = weights @ counts
    draws = {}
    for name, predicted in predictions.items():
        correct = np.zeros_like(counts)
        np.add.at(correct, (g, y), predicted == labels)
        draws[name] = ((weights @ correct) / denominators).mean(axis=1)
    return draws


def plot_transfer(folder, models, metrics, differences, shared_visual_regions=False):
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    names = list(models)
    datasets = list(DATASETS)
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), layout='constrained')
    if shared_visual_regions:
        fig.suptitle(f"Shared visual cortex · {metrics[0]['classes']} areas", fontsize=16)
    for ax, name in zip(axes.flat, names):
        matrix = np.full((3, 3), np.nan)
        records = {(r['source'], r['target']): r for r in metrics
                   if r['task'] == 'brain_region' and r['model'] == name}
        for i, source in enumerate(datasets):
            for j, target in enumerate(datasets):
                if i != j:
                    matrix[i, j] = 100 * records[source, target]['balanced_accuracy']
        cmap = plt.get_cmap('viridis').copy()
        cmap.set_bad('#eeeeee')
        mesh = ax.imshow(matrix, cmap=cmap, norm=Normalize(0, 100))
        for i in range(3):
            for j in range(3):
                ax.text(j, i, '—' if i == j else f'{matrix[i, j]:.1f}%', ha='center', va='center',
                        color='#888888' if i == j else 'white' if matrix[i, j] < 55 else '#222222', fontsize=15)
        ax.set(title=name, xticks=range(3), xticklabels=list(DATASETS.values()),
               yticks=range(3), yticklabels=list(DATASETS.values()), xlabel='Test dataset', ylabel='Train dataset')
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    fig.colorbar(mesh, ax=axes, label=('Visual-area' if shared_visual_regions else 'Brain-region')
                 + ' balanced accuracy (%)', shrink=.8)
    fig.savefig(folder / 'brain_region_transfer.png', dpi=180, bbox_inches='tight')
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout='constrained', sharey=True, sharex=True)
    if shared_visual_regions:
        fig.suptitle('Shared visual cortex', fontsize=16)
    order = [(a, b) for a in datasets for b in datasets if a != b]
    for ax, (baseline, candidate), color in zip(axes, [names[:2], names[2:]], [COLORS[1], COLORS[3]]):
        records = [next(r for r in differences if r['task'] == 'brain_region' and
                   r['source'] == a and r['target'] == b and r['baseline'] == baseline
                   and r['candidate'] == candidate) for a, b in order]
        value = np.array([r['difference'] * 100 for r in records])
        ax.hlines(range(6), [r['bootstrap_low'] * 100 for r in records],
                  [r['bootstrap_high'] * 100 for r in records], color=color, linewidth=2)
        ax.scatter(value, range(6), color=color, s=45, zorder=3)
        ax.axvline(0, color='#888888', linestyle='--', linewidth=1)
        ax.set(title=f'{candidate}\nminus {baseline}', xlabel='Balanced accuracy change (percentage points)',
               yticks=range(6), yticklabels=[f'{DATASETS[a]} → {DATASETS[b]}' for a, b in order])
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='x', alpha=.15)
    axes[0].invert_yaxis()
    fig.savefig(folder / 'brain_region_transfer_gain.png', dpi=180, bbox_inches='tight')
    plt.close(fig)

    if not any(r['task'] == 'cell_type' for r in metrics):
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout='constrained', sharey=True)
    for ax, (source, target) in zip(axes, [datasets[:2], datasets[1::-1]]):
        table = [next(r for r in metrics if r['task'] == 'cell_type' and r['source'] == source
                      and r['target'] == target and r['model'] == name) for name in [RATE_MODEL, *names]]
        bars = ax.bar(range(5), [100 * r['balanced_accuracy'] for r in table], color=['#aaaaaa', *COLORS])
        ax.vlines(range(5), [100 * r['bootstrap_low'] for r in table],
                  [100 * r['bootstrap_high'] for r in table], color='#222222', linewidth=1)
        ax.bar_label(bars, fmt='%.1f%%', padding=4, fontsize=9)
        ax.axhline(50, color='#777777', linestyle='--', linewidth=1)
        ax.set(title=f'Train {DATASETS[source]} → test {DATASETS[target]} · Sst / Vip',
               xticks=range(5), xticklabels=['FR only', 'Local\nNuCLR E10', 'Local\nRD E10',
                                           'Transferred\nNuCLR E30', 'Transferred\nRD E29'], ylim=(0, 105))
        ax.tick_params(axis='x', labelsize=9)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Cell-type balanced accuracy (%)')
    fig.savefig(folder / 'cell_type_transfer.png', dpi=180, bbox_inches='tight')
    plt.close(fig)


def analyze_cross_dataset_decoding(store, models, labels_path, atlas_directory, shared_visual_regions=False):
    names = list(models)
    if len(names) != 4:
        raise ValueError('Provide local baseline/RD and transferred baseline/RD, in that order')
    for cid in list(models.values())[1:]:
        verify_pooling(store, models[names[0]], cid, dataset=None)
    atlas = resolve_path(atlas_directory).resolve(strict=True)
    annotation = None
    if not shared_visual_regions:
        if labels_path is None:
            raise ValueError('Cell-type decoding requires a label CSV')
        labels_path = resolve_path(labels_path).resolve(strict=True)
        annotation = dict(path=str(labels_path), sha256=file_digest(labels_path))
    mapping = beryl_gray_mapping(atlas)
    recipe = dict(operation='four_model_cross_dataset_decoding_v1', models=models,
        annotations=annotation,
        atlas_files={n: file_digest(atlas / n) for n in ['allen_structure_tree.csv', 'beryl.npy']},
        selection='Same positive-rate neurons and pooling windows across models; '
                  + ('shared visual areas only' if shared_visual_regions else 'all regions'),
        regions=('Beryl visual-area labels supported in ALL THREE datasets; identical class set in all directions; '
                 if shared_visual_regions else 'Pairwise shared Beryl gray-matter labels; ')
                + '>=50 neurons and >=5 animals in each dataset',
        cell_types=None if shared_visual_regions else
                   'Shared Sst/Vip only; >=5 labeled animals per class/dataset; VB optotagging, VC LOLCAT CSV',
        validation='Train on all selected source neurons; test on selected neurons from another dataset',
        classifier='Source-only LDA auto-shrinkage, equal class priors, no tuning or target adaptation',
        features='Baseline 256 coordinates; RD 255 content coordinates; raw-Hz-only reference',
        uncertainty='2000 paired target-animal bootstrap draws seed42, retain all classes in each draw; '
                    'condition on fitted source decoder and pretrained encoder',
        implementation=implementation_stamp())
    with store.build('analyses', recipe, 'Cross-dataset shared visual-area decoding' if shared_visual_regions
                     else 'Cross-dataset brain-region and cell-type decoding',
                     [dict(kind='collections', id=cid) for cid in models.values()]) as (stage, aid):
        if stage is None:
            return aid
        reference, predictions = None, {}
        for model_name, cid in models.items():
            x, rows = load_unit_means(store, [cid], max_rows=200000, row_filter=lambda r: r['firing_rate_hz'] > 0)
            if reference is None:
                reference = rows if shared_visual_regions else add_coding_labels(rows, labels_path)
                tasks, region_coverage, cell_coverage = transfer_cohorts(reference, mapping, shared_visual_regions)
                rates = np.array([[r['firing_rate_hz']] for r in reference])
                for number, task in enumerate(tasks):
                    predictions[number] = {RATE_MODEL: transfer_predictions(
                        rates[task['train']], task['y_train'], rates[task['test']])}
                    print(f"COHORT {task['task']} {DATASETS[task['source']]} → {DATASETS[task['target']]}: "
                          f"{len(task['classes'])} classes, {len(task['train']):,} source / {len(task['test']):,} target neurons", flush=True)
            else:
                x = x[matched_order(reference, rows)]
            expected = 255 if model_name in [names[1], names[3]] else 256
            if x.shape[1] != expected:
                raise ValueError(f'{model_name} requires {expected} embedding coordinates')
            for number, task in enumerate(tasks):
                predicted = transfer_predictions(x[task['train']], task['y_train'], x[task['test']])
                predictions[number][model_name] = predicted
                print(f"FIT {model_name} | {task['task']} | {DATASETS[task['source']]} → {DATASETS[task['target']]} "
                      f"balanced_accuracy={balanced_accuracy_score(task['y_test'], predicted):.4f}", flush=True)
        if annotation is not None and file_digest(labels_path) != annotation['sha256']:
            raise ValueError('Cell-type annotations changed during analysis')
        metrics, differences, recalls, confusions, cohorts = [], [], [], [], []
        prediction_fields = ['task', 'source', 'target', 'unit_uid', 'animal', 'true_label', RATE_MODEL, *names]
        with (stage / 'predictions.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=prediction_fields)
            writer.writeheader()
            for number, task in enumerate(tasks):
                context = {key: task[key] for key in ['task', 'source', 'target']}
                selected, y, labels = task['test'], task['y_test'], task['classes']
                groups = np.array([reference[i]['subject_uid'] for i in selected])
                draws = bootstrap_target_scores(y, groups, predictions[number])
                cohorts.append(dict(**context, labels=';'.join(labels), classes=len(labels),
                    source_neurons=len(task['train']), target_neurons=len(selected),
                    source_animals=task['source_animals'], target_animals=task['target_animals']))
                for model_name, predicted in predictions[number].items():
                    low, high = np.quantile(draws[model_name], [.025, .975])
                    metrics.append(dict(**context, model=model_name, classes=len(labels),
                        source_neurons=len(task['train']), target_neurons=len(selected),
                        source_animals=task['source_animals'], target_animals=task['target_animals'],
                        balanced_accuracy=float(balanced_accuracy_score(y, predicted)),
                        macro_f1=float(f1_score(y, predicted, labels=labels, average='macro', zero_division=0)),
                        chance=1 / len(labels), bootstrap_low=float(low), bootstrap_high=float(high)))
                    counts = confusion_matrix(y, predicted, labels=labels)
                    for j, label in enumerate(labels):
                        recalls.append(dict(**context, model=model_name, label=label, neurons=int(counts[j].sum()),
                            animals=len(set(groups[y == label])), recall=float(counts[j, j] / counts[j].sum())))
                        confusions.extend(dict(**context, model=model_name, true_label=label, predicted_label=other,
                            neurons=int(counts[j, k])) for k, other in enumerate(labels))
                for baseline, candidate in [names[:2], names[2:], *[(RATE_MODEL, name) for name in names]]:
                    low, high = np.quantile(draws[candidate] - draws[baseline], [.025, .975])
                    delta = (balanced_accuracy_score(y, predictions[number][candidate])
                             - balanced_accuracy_score(y, predictions[number][baseline]))
                    differences.append(dict(**context, baseline=baseline, candidate=candidate,
                        difference=float(delta), bootstrap_low=float(low), bootstrap_high=float(high)))
                writer.writerows(dict(**context, unit_uid=reference[i]['unit_uid'], animal=groups[j], true_label=y[j],
                    **{name: predicted[j] for name, predicted in predictions[number].items()}) for j, i in enumerate(selected))
        for filename, table in [('metrics.csv', metrics), ('paired_differences.csv', differences),
                                ('class_recall.csv', recalls), ('confusion_counts.csv', confusions),
                                ('cohorts.csv', cohorts), ('region_coverage.csv', region_coverage),
                                ('cell_coverage.csv', cell_coverage)]:
            if not table:
                continue
            with (stage / filename).open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(table[0]))
                writer.writeheader()
                writer.writerows(table)
        plot_transfer(stage, models, metrics, differences, shared_visual_regions)
        write_json(stage / 'index.json', dict(models=models, matched_neurons=len(reference),
            shared_visual_regions=tasks[0]['classes'] if shared_visual_regions else None,
            plots=['brain_region_transfer.png', 'brain_region_transfer_gain.png']
                  + ([] if shared_visual_regions else ['cell_type_transfer.png']),
            metrics='metrics.csv', paired_differences='paired_differences.csv', cohorts='cohorts.csv',
            caveats=['Target datasets were held out of decoder fitting, not encoder pretraining.',
                *(['The same supported visual areas are decoded in every transfer direction.'] if shared_visual_regions else [
                    'Pairwise region sets differ: compare models within the same directed transfer task.',
                    'Cell-type label provenance differs between VB optotagging and VC LOLCAT annotations.']),
                'Bootstrap intervals reflect target-animal sampling only, not source fitting or training-seed uncertainty.',
                'Transferred baseline E30 and RD E29 differ by one epoch; local and transferred runs use different batch settings.']))
    return aid
