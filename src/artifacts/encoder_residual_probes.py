"""Test predictive value beyond a second encoder using animal-held-out residuals."""

import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, r2_score
from sklearn.model_selection import GroupKFold

from .brain_region_decoding import animal_folds, paired_animal_bootstrap
from .encoder_similarity import DATASET_LABELS, matched_embeddings
from .region_probe_directions import fit_region_readout
from .store import ArtifactStore, implementation_stamp, write_json


def ridge_path(x, y, query, penalties):
    """Ridge predictions with penalties relative to mean feature variance."""
    mean_x, mean_y = x.mean(0), y.mean(0)
    centered = x - mean_x
    gram = centered.T @ centered
    values, vectors = np.linalg.eigh(gram)
    values = np.maximum(values, 0)
    scale = np.trace(gram) / x.shape[1]
    if scale <= 0:
        raise ValueError('Constant source embeddings')
    right = vectors.T @ (centered.T @ (y - mean_y))
    left = (query - mean_x) @ vectors
    return [left @ (right / (values[:, None] + penalty * scale)) + mean_y
            for penalty in penalties]


def select_mapping_penalty(x, y, groups, penalties):
    losses = np.zeros(len(penalties))
    for train, test in GroupKFold(3).split(x, groups=groups):
        for j, prediction in enumerate(ridge_path(x[train], y[train], x[test], penalties)):
            losses[j] += np.sum((y[test] - prediction) ** 2)
    return penalties[int(np.argmin(losses))]


def evaluate_residuals(x, y, rows, selected, labels, task, penalties):
    animals = np.array([r['subject_uid'] for r in rows])
    groups = animals[selected]
    classification = task != 'firing_rate'
    folds = (animal_folds(labels, groups) if classification else
             list(GroupKFold(5).split(selected, groups=groups)))
    names = ['VB-only', '10M scaled', 'Scaled residual', 'VB + residual', 'VB + scaled']
    predictions = {name: np.empty(len(selected), dtype=labels.dtype) for name in names}
    fold_ids = np.full(len(selected), -1)
    diagnostics = []
    for fold, (train, test) in enumerate(folds):
        held_out = np.unique(groups[test])
        fit = np.flatnonzero(~np.isin(animals, held_out))
        assert not set(animals[fit]) & set(held_out)
        penalty = select_mapping_penalty(x[fit], y[fit], animals[fit], penalties)
        fitted = ridge_path(x[fit], y[fit], x[selected], [penalty])[0]
        residual = y[selected] - fitted
        features = [x[selected], y[selected], residual,
                    np.column_stack((x[selected], residual)),
                    np.column_stack((x[selected], y[selected]))]
        for name, values in zip(names, features):
            if classification:
                model = fit_region_readout(values[train], labels[train], np.unique(labels))
            else:
                # Tune the scalar-target ridge probe only on training animals.
                alpha = select_mapping_penalty(values[train], labels[train, None],
                                               groups[train], penalties)
                predictions[name][test] = ridge_path(values[train], labels[train, None],
                                                     values[test], [alpha])[0][:, 0]
                continue
            predictions[name][test] = model.predict(values[test])
        fold_ids[test] = fold
        total = np.sum((y[selected[test]] - y[fit].mean(0)) ** 2)
        diagnostics.append(dict(task=task, fold=fold, mapping_penalty=penalty,
            fit_neurons=len(fit), test_neurons=len(test),
            reconstruction_r2=1 - float(np.sum(residual[test] ** 2) / total),
            residual_variance_fraction=float(np.var(residual[test], axis=0).sum()
                / np.var(y[selected[test]], axis=0).sum())))
        print(f'  {task}: fold {fold + 1}/5, reconstruction R2={diagnostics[-1]["reconstruction_r2"]:.3f}', flush=True)
    if np.any(fold_ids < 0) or any(not np.isfinite(p).all() for p in predictions.values() if p.dtype.kind == 'f'):
        raise ValueError('Missing or invalid predictions')
    score = balanced_accuracy_score if classification else r2_score
    metrics = [dict(task=task, representation=name, neurons=len(labels), animals=len(np.unique(groups)),
                    metric='balanced_accuracy' if classification else 'r2', score=float(score(labels, p)),
                    chance=1 / len(np.unique(labels)) if classification else '')
               for name, p in predictions.items()]
    differences = []
    if classification:
        for name in names[1:]:
            low, high = paired_animal_bootstrap(labels, groups, predictions['VB-only'], predictions[name])
            differences.append(dict(task=task, candidate=name,
                gain_pp=100 * (score(labels, predictions[name]) - score(labels, predictions['VB-only'])),
                low_pp=100 * low, high_pp=100 * high))
    records = [dict(task=task, unit_uid=rows[i]['unit_uid'], animal=groups[j], fold=fold_ids[j],
                    label=labels[j], **{name: p[j] for name, p in predictions.items()})
               for j, i in enumerate(selected)]
    return metrics, diagnostics, differences, records


def compare_encoder_residuals(config):
    output = Path(config['output'])
    if output.exists():
        raise FileExistsError(output)
    store = ArtifactStore(config['store'])
    tables = {name: [] for name in ('metrics', 'mapping_folds', 'paired_differences', 'predictions')}
    populations = []
    for dataset in config['datasets']:
        print(f'{DATASET_LABELS[dataset]}: loading matched visual neurons', flush=True)
        (x, y), rows, identity = matched_embeddings(store, config['collections'], dataset_id=dataset)
        areas = np.array([r['area'] for r in rows])
        animals = np.array([r['subject_uid'] for r in rows])
        allowed = [a for a in np.unique(areas) if np.sum(areas == a) >= 50
                   and len(np.unique(animals[areas == a])) >= 5]
        region = np.flatnonzero(np.isin(areas, allowed))
        tasks = [('brain_region', region, areas[region]),
                 ('firing_rate', np.arange(len(rows)), np.array([r['firing_rate_hz'] for r in rows]))]
        if dataset == 'allen_visual_behavior':
            cell = np.flatnonzero([r.get('cell_type') in ('Sst', 'Vip') for r in rows])
            labels = np.array([rows[i]['cell_type'] for i in cell])
            if any(len(np.unique(animals[cell][labels == label])) < 5 for label in ('Sst', 'Vip')):
                raise ValueError('Insufficient cell-type animal support')
            tasks.append(('cell_type', cell, labels))
        populations.append(dict(dataset=dataset, identity=identity, neurons=len(rows),
                                animals=len(np.unique(animals))))
        for task, selected, labels in tasks:
            result = evaluate_residuals(x, y, rows, selected, labels, task, config['penalties'])
            for name, records in zip(tables, result):
                tables[name].extend(dict(dataset=DATASET_LABELS[dataset], **r) for r in records)
    output.mkdir(parents=True)
    for name, records in tables.items():
        with (output / f'{name}.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    write_json(output / 'summary.json', dict(config=config, populations=populations,
        implementation=implementation_stamp(),
        mapping='Affine ridge VB-only to scaled; penalty chosen by 3-fold animal CV within each outer training set. All positive-rate visual neurons from training animals used, including unlabeled neurons.',
        evaluation='Five animal-held-out folds. Region: >=50 neurons and >=5 animals per area. VB cell type: source optotagging Sst/Vip. Classifier: equal-prior auto-shrinkage LDA; rate: inner animal-CV ridge. No test animals used to fit mappings or probes.',
        uncertainty='2000 paired animal bootstrap draws conditional on fixed out-of-fold predictions.',
        caveats=['Both encoders frozen; probe-held-out animals are not necessarily pretraining-held-out.',
                 'IBL is unseen by VB-only, but included in scaled pretraining.',
                 'Residual means not linearly predicted by this fitted map, not information-theoretically unique.',
                 'VB + residual and VB + scaled span identical linear information; regularized probes can differ.',
                 'Both models are 10M E10: comparison changes training data, not model parameter count.']))
    plot_residuals(output, tables['metrics'])
    print(f'COMPLETED {output}', flush=True)


def plot_residuals(output, metrics):
    import matplotlib.pyplot as plt
    panels = list(dict.fromkeys((r['dataset'], r['task']) for r in metrics))
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), layout='constrained')
    axes = axes.ravel()
    for ax in axes[len(panels):]:
        ax.set_visible(False)
    for ax, (dataset, task) in zip(axes, panels):
        table = [r for r in metrics if (r['dataset'], r['task']) == (dataset, task)]
        bars = ax.bar(range(len(table)), [r['score'] for r in table],
                      color=['#386cb0', '#1b9e77', '#d95f02', '#7570b3', '#999999'])
        ax.bar_label(bars, fmt='%.3f', padding=3, fontsize=9)
        ax.set(xticks=range(len(table)), xticklabels=['VB', 'Scaled', 'Residual', 'VB +\nresidual', 'VB +\nscaled'],
               title=f'{dataset} · {task.replace("_", " ")}', ylim=(-.04, 1.05),
               ylabel='Balanced accuracy' if task != 'firing_rate' else 'R²')
        if task != 'firing_rate':
            ax.axhline(float(table[0]['chance']), color='black', linestyle='--', linewidth=1)
    fig.savefig(output / 'residual_probes.png', dpi=180)
    plt.close(fig)
