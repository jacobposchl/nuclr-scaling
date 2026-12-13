"""Four-way readout ablation using saved animal-held-out tuning predictions."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score
from threadpoolctl import threadpool_limits

from .allen_vis_readouts import evaluate, head, logistic, logits
from .allen_vis_replication import table
from .store import ArtifactStore, file_digest, implementation_stamp, write_json


METHODS = [
    ('default', 'Default (C=1)', '#d43c39'),
    ('regularization_only', 'Regularization only', '#27854a'),
    ('threshold_only', 'Thresholds only (C=1)', '#d88a16'),
    ('joint', 'Regularization + thresholds', '#2468b4'),
]
CONTRASTS = {
    'regularization_vs_default': {'regularization_only': 1, 'default': -1},
    'threshold_vs_default': {'threshold_only': 1, 'default': -1},
    'joint_vs_default': {'joint': 1, 'default': -1},
    'joint_vs_threshold': {'joint': 1, 'threshold_only': -1},
    'joint_vs_regularization': {'joint': 1, 'regularization_only': -1},
    'interaction': {'joint': 1, 'threshold_only': -1, 'regularization_only': -1, 'default': 1},
}


def choose_penalty(objectives, penalties):
    tied = np.flatnonzero(np.isclose(objectives, np.max(objectives), atol=1e-12, rtol=0))
    return min(tied, key=lambda i: penalties[i])


def analyze_epoch(source, destination, entry, repeats):
    short, epoch = entry['dataset'], entry['epoch']
    root = Path(source) / 'epochs' / short / f'E{epoch}'
    output = Path(destination) / 'epochs' / short / f'E{epoch}'
    output.mkdir(parents=True)
    data = dict(np.load(root / 'cell_data.npz'))
    oof = dict(np.load(root / 'tuning_oof.npz'))
    candidates = pd.read_csv(root / 'tuning_candidates.csv')
    folds = pd.read_csv(Path(source) / 'cohorts' / f'{short}_tuning_folds.csv')
    if folds.groupby('animal').fold.nunique().max() != 1:
        raise ValueError('A training animal spans CV folds')
    if set(folds.animal) & set(data['animals']):
        raise ValueError('Eval animals entered tuning')
    np.testing.assert_array_equal(oof['truth'], data['train_y'])
    np.testing.assert_array_equal(oof['truth'], folds.label)
    np.testing.assert_array_equal(oof['folds'], folds.fold)
    np.testing.assert_array_equal(oof['classes'], np.unique(data['train_y']))
    if not np.isfinite(oof['logits']).all() or np.any(oof['folds'] < 0):
        raise ValueError('Invalid OOF cache')
    classes, penalties = oof['classes'], candidates.C.to_numpy()
    default_indices = np.flatnonzero(penalties == 1)
    if len(default_indices) != 1:
        raise ValueError('The penalty grid must contain C=1 exactly once')
    default_index = int(default_indices[0])
    raw_objectives, offset_objectives = [], []
    for values, offsets in zip(oof['logits'], oof['offsets']):
        raw_objectives.append(balanced_accuracy_score(oof['truth'], classes[values.argmax(1)]))
        offset_objectives.append(balanced_accuracy_score(oof['truth'], classes[(values + offsets).argmax(1)]))
    np.testing.assert_allclose(offset_objectives, candidates.oof_balanced_accuracy, atol=1e-12)
    regularization_index = choose_penalty(raw_objectives, penalties)
    joint_index = choose_penalty(offset_objectives, penalties)
    if joint_index != int(oof['selected']):
        raise ValueError('Joint selection does not reproduce the source analysis')
    default = dict(np.load(root / 'cell_type_default.npz'))
    joint = dict(np.load(root / 'cell_type_tuned.npz'))
    for saved in [default, joint]:
        for name in ['truth', 'animals', 'unit_uid']:
            np.testing.assert_array_equal(saved[name], data[name])
        np.testing.assert_array_equal(saved['classes'], classes)
    np.testing.assert_array_equal(joint['offsets'], oof['offsets'][joint_index])
    regularization_C = penalties[regularization_index]
    with threadpool_limits(limits=1):
        if regularization_C == 1:
            regularized = default
        elif regularization_index == joint_index:
            regularized = joint
        else:
            regularized = head(logistic(data['training'], data['train_y'], regularization_C))
        variants = {
            'default': (default, default_index, np.zeros(len(classes))),
            'regularization_only': (regularized, regularization_index, np.zeros(len(classes))),
            'threshold_only': (default, default_index, oof['offsets'][default_index]),
            'joint': (joint, joint_index, oof['offsets'][joint_index]),
        }
        metrics, per_class, draws, predictions = [], [], {}, {}
        key = dict(dataset=short, epoch=epoch)
        for method, (readout, index, offsets) in variants.items():
            scores = logits(data['query'], readout) + offsets
            predicted = classes[scores.argmax(1)]
            stats, class_stats, matrix, bootstrap = evaluate(
                data['truth'], predicted, data['animals'], classes, repeats)
            np.testing.assert_allclose(stats['balanced_accuracy'],
                balanced_accuracy_score(data['truth'], predicted), atol=1e-12)
            np.testing.assert_allclose(stats['macro_f1'],
                f1_score(data['truth'], predicted, average='macro', zero_division=0), atol=1e-12)
            if method in {'default', 'joint'}:
                np.testing.assert_array_equal(predicted, readout['prediction'])
                np.testing.assert_allclose(scores, readout['scores'], atol=1e-10, rtol=1e-9)
            objective = offset_objectives[index] if method in {'threshold_only', 'joint'} else raw_objectives[index]
            metrics.append(dict(**key, method=method, selected_C=penalties[index],
                                oof_balanced_accuracy=objective, **stats))
            per_class.extend(dict(**key, method=method, **row) for row in class_stats)
            draws[method], predictions[method] = bootstrap, predicted
            np.savez_compressed(output / f'{method}.npz',
                **{name: readout[name] for name in ['coef', 'intercept', 'classes']},
                offsets=offsets, selected_C=penalties[index], scores=scores,
                prediction=predicted, truth=data['truth'], animals=data['animals'],
                unit_uid=data['unit_uid'], confusion=matrix, bootstrap=bootstrap)
    # evaluate() resets its RNG on an identical cohort: these draws are paired.
    observed = {r['method']: r['balanced_accuracy'] for r in metrics}
    effects = []
    for name, weights in CONTRASTS.items():
        samples = sum(weight * draws[method] for method, weight in weights.items())
        low, high = np.quantile(samples, [.025, .975])
        effects.append(dict(**key, contrast=name,
            delta_balanced_accuracy=sum(weight * observed[method] for method, weight in weights.items()),
            ci_low=float(low), ci_high=float(high)))
    candidate_rows = [dict(**key, C=penalty, default_threshold_oof_bacc=raw_objectives[i],
        tuned_threshold_oof_bacc=offset_objectives[i], regularization_only_selected=i == regularization_index,
        joint_selected=i == joint_index) for i, penalty in enumerate(penalties)]
    for name, rows in [('metrics', metrics), ('per_class', per_class),
                       ('paired_effects', effects), ('tuning_candidates', candidate_rows)]:
        table(output / f'{name}.csv', rows)
    return short, epoch


def validate(folder, source, entries):
    """Reconstruct scores and check the comparison preserves the original cohorts."""
    metrics = pd.read_csv(folder / 'metrics.csv')
    original = pd.read_csv(source / 'metrics.csv')
    independent_fits = 0
    for entry in entries:
        short, epoch = entry['dataset'], entry['epoch']
        root = folder / 'epochs' / short / f'E{epoch}'
        source_root = source / 'epochs' / short / f'E{epoch}'
        data = dict(np.load(source_root / 'cell_data.npz'))
        default = dict(np.load(root / 'default.npz'))
        threshold = dict(np.load(root / 'threshold_only.npz'))
        np.testing.assert_array_equal(default['coef'], threshold['coef'])
        np.testing.assert_array_equal(default['intercept'], threshold['intercept'])
        rows = metrics.query('dataset == @short and epoch == @epoch')
        if len(rows) != 4:
            raise ValueError('Incomplete readout comparison')
        for row in rows.itertuples():
            saved = dict(np.load(root / f'{row.method}.npz'))
            for name in ['truth', 'animals', 'unit_uid']:
                np.testing.assert_array_equal(saved[name], data[name])
            raw = data['query'] @ saved['coef'].T + saved['intercept']
            if len(saved['classes']) == 2:
                raw = np.column_stack((np.zeros(len(raw)), raw[:, 0]))
            predicted = saved['classes'][(raw + saved['offsets']).argmax(1)]
            np.testing.assert_array_equal(predicted, saved['prediction'])
            np.testing.assert_allclose(row.balanced_accuracy,
                balanced_accuracy_score(saved['truth'], predicted), atol=1e-12)
            if row.method in {'default', 'regularization_only'}:
                np.testing.assert_array_equal(saved['offsets'], 0)
            if row.method in {'default', 'joint'}:
                method = 'default' if row.method == 'default' else 'tuned'
                previous = original.query('dataset == @short and epoch == @epoch and task == "cell_type" and method == @method').iloc[0]
                np.testing.assert_allclose(row.balanced_accuracy, previous.balanced_accuracy, atol=1e-12)
                np.testing.assert_allclose(row.macro_f1, previous.macro_f1, atol=1e-12)
        # Recompute OOF predictions from embeddings for each dataset at E5.
        if epoch == 5:
            oof = dict(np.load(source_root / 'tuning_oof.npz'))
            candidates = pd.read_csv(root / 'tuning_candidates.csv')
            selected = candidates[candidates.regularization_only_selected | candidates.joint_selected | (candidates.C == 1)]
            for index, row in selected.iterrows():
                for fold in np.unique(oof['folds']):
                    train, valid = oof['folds'] != fold, oof['folds'] == fold
                    fitted = logistic(data['training'][train], data['train_y'][train], row.C)
                    np.testing.assert_allclose(logits(data['training'][valid], head(fitted)),
                                               oof['logits'][index, valid], atol=1e-9, rtol=1e-9)
                    independent_fits += 1
    return dict(checkpoints=len(entries), readouts=len(metrics),
                independent_oof_refits=independent_fits, original_results_reproduced=True,
                fixed_cohorts_and_animal_folds=True, tuning_uses_pretrain_only=True,
                paired_intervals='Animal bootstrap conditional on fitted models; excludes tuning uncertainty')


def render(folder):
    from .allen_vis_figures import epochs_axis, save
    import matplotlib.pyplot as plt

    output = folder / 'figures'
    output.mkdir()
    metrics = pd.read_csv(folder / 'metrics.csv')
    per_class = pd.read_csv(folder / 'per_class.csv')
    plt.rcParams.update({'font.size': 11, 'axes.titlesize': 13,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout='constrained')
    for ax, short in zip(axes, ['VB', 'VC']):
        for method, label, color in METHODS:
            rows = metrics.query('dataset == @short and method == @method').sort_values('epoch')
            ax.plot(rows.epoch, 100 * rows.balanced_accuracy, color=color, label=label,
                    lw=2, marker='o', markersize=3)
        ax.axhline(50 if short == 'VB' else 100 / 3, color='.5', ls=':', lw=1)
        ax.set(title=short, ylabel='Balanced accuracy (%)', ylim=(25, 102))
        epochs_axis(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncol=2, frameon=False, fontsize=10)
    save(fig, output, '01_regularization_vs_thresholds.png')

    fig, axes = plt.subplots(3, 2, figsize=(12, 10), layout='constrained')
    for col, short in enumerate(['VB', 'VC']):
        for row, (cell, display) in enumerate([('Sst', 'SST'), ('Vip', 'VIP'), ('Pvalb', 'PV')]):
            ax = axes[row, col]
            if short == 'VB' and cell == 'Pvalb':
                ax.set_visible(False)
                continue
            for method, label, color in METHODS:
                values = per_class.query('dataset == @short and cell_type == @cell and method == @method').sort_values('epoch')
                ax.plot(values.epoch, 100 * values.f1, color=color, label=label, lw=1.8,
                        marker='o', markersize=2.5)
            ax.set(title=f'{short} · {display}', ylabel='Per-class F1 (%)', ylim=(0, 102))
            epochs_axis(ax)
    fig.legend(handles, labels, loc='outside upper center', ncol=2, frameon=False, fontsize=10)
    save(fig, output, '02_per_class_f1_tuning.png')


def run(store_path, source_id, workers):
    store = ArtifactStore(store_path)
    manifest = store.read('analyses', source_id, verify=True)
    source = store.path('analyses', source_id)
    original = manifest['recipe']
    entries = original['entries']
    paths = [Path(__file__), Path('scripts/analyze_allen_vis_tuning.py'),
             Path('src/artifacts/allen_vis_readouts.py'), Path('src/artifacts/allen_vis_figures.py')]
    recipe = dict(operation='allen_vis_regularization_threshold_ablation_v1', source=source_id,
        regions=original['config']['regions'], inverse_penalties=original['config']['inverse_penalties'],
        bootstrap_repeats=original['config']['bootstrap_repeats'],
        methods=dict(default='C=1, default decision rule',
            regularization_only='Select C by pooled pretrain-animal OOF balanced accuracy with default thresholds',
            threshold_only='C=1, tune additive class offsets on its pretrain-animal OOF scores',
            joint='Select C and offsets together; exactly reproduce the source tuned probe'),
        tie_break='Within 1e-12 of maximum OOF balanced accuracy, choose the smallest C',
        selection='Same source C grid and fixed animal folds; eval animals never select parameters',
        interaction='Joint gain minus the sum of the two standalone gains; not a unique causal attribution',
        intervals='Paired 2000-draw class-stratified animal bootstrap, conditional on fitted probes',
        source_hashes={str(p): file_digest(p) for p in paths}, implementation=implementation_stamp())
    with store.build('analyses', recipe, 'Regularization versus threshold tuning on six VIS regions',
                     [dict(kind='analyses', id=source_id)]) as (folder, artifact_id):
        if folder is not None:
            write_json(folder / 'recipe.json', recipe)
            for path in paths:
                relative = path.relative_to(Path.cwd()) if path.is_absolute() else path
                target = folder / 'sources' / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
                tasks = [pool.submit(analyze_epoch, str(source), str(folder), entry,
                                     recipe['bootstrap_repeats']) for entry in entries]
                for i, task in enumerate(as_completed(tasks), 1):
                    short, epoch = task.result()
                    if i % 10 == 0 or i == len(tasks):
                        print(f'Completed {i}/{len(tasks)} checkpoints; latest {short} E{epoch}', flush=True)
            for name in ['metrics', 'per_class', 'paired_effects', 'tuning_candidates']:
                frames = [pd.read_csv(folder / 'epochs' / e['dataset'] / f"E{e['epoch']}" / f'{name}.csv') for e in entries]
                pd.concat(frames, ignore_index=True).to_csv(folder / f'{name}.csv', index=False)
            with threadpool_limits(limits=1):
                write_json(folder / 'validation.json', validate(folder, source, entries))
            render(folder)
    output = store.path('analyses', artifact_id)
    store.read('analyses', artifact_id, verify=True)
    work = store.root / '.working' / 'allen-vis-tuning-ablation'
    work.mkdir(exist_ok=True)
    write_json(work / 'latest.json', dict(artifact_id=artifact_id, path=str(output)))
    return output


def publish_readout_comparison(store_path, ablation_id):
    from .allen_vis_figures import readout_comparison

    store = ArtifactStore(store_path)
    ablation = store.read('analyses', ablation_id, verify=True)
    original_id = ablation['recipe']['source']
    original = store.read('analyses', original_id, verify=True)
    ablation_path, original_path = (store.path('analyses', identity) for identity in [ablation_id, original_id])
    tables = {}
    for name in ['metrics', 'per_class']:
        tuned = pd.read_csv(ablation_path / f'{name}.csv')
        baseline = pd.read_csv(original_path / f'{name}.csv').query('task == "cell_type"').copy()
        keys = ['dataset', 'epoch', 'method'] + (['cell_type'] if name == 'per_class' else [])
        metrics = ['precision', 'recall', 'f1', 'neurons'] if name == 'per_class' else ['balanced_accuracy', 'macro_f1']
        shared = baseline[baseline.method.isin(['default', 'tuned'])].copy()
        shared['method'] = shared.method.replace({'tuned': 'joint'})
        paired = tuned.merge(shared, on=keys, suffixes=('_ablation', '_original'), validate='one_to_one')
        if len(paired) != len(shared):
            raise ValueError('Missing common readouts between source analyses')
        for metric in metrics:
            np.testing.assert_allclose(paired[metric + '_ablation'], paired[metric + '_original'], atol=1e-12)
        tables[name] = pd.concat([tuned[keys + metrics],
                                 baseline.query('method == "lda"')[keys + metrics]], ignore_index=True)
        counts = tables[name].groupby([k for k in keys if k != 'method']).method.nunique()
        if not (counts == 5).all() or tables[name].duplicated(keys).any():
            raise ValueError('Every panel/checkpoint must contain exactly five readouts')
    paths = [Path(__file__), Path('src/artifacts/allen_vis_figures.py'), Path('scripts/plot_allen_vis_readouts.py')]
    recipe = dict(operation='allen_vis_five_readout_figure_v1', ablation=ablation_id,
                  original=original_id, regions=original['recipe']['config']['regions'],
                  metric='Per-class F1; logistic tuning uses pretrain-animal OOF balanced accuracy',
                  source_hashes={str(p): file_digest(p) for p in paths})
    parents = [dict(kind='analyses', id=identity) for identity in [ablation_id, original_id]]
    with store.build('analyses', recipe, 'Five cell-type readouts across VB and VC training', parents) as (folder, identity):
        if folder is not None:
            write_json(folder / 'recipe.json', recipe)
            for name, frame in tables.items():
                frame.sort_values(['dataset', 'epoch', 'method']).to_csv(folder / f'{name}.csv', index=False)
            output = folder / 'figures'
            output.mkdir()
            readout_comparison(tables['per_class'], output)
            for path in paths:
                relative = path.relative_to(Path.cwd()) if path.is_absolute() else path
                target = folder / 'sources' / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
    store.read('analyses', identity, verify=True)
    output = store.path('analyses', identity)
    work = store.root / '.working' / 'allen-vis-readout-comparison'
    work.mkdir(exist_ok=True)
    write_json(work / 'latest.json', dict(artifact_id=identity, path=str(output)))
    return output
