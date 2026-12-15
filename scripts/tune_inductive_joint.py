"""Tune joint 10M readouts on pretraining animals and evaluate fixed unseen animals.

Run as a module on the same store as decode_inductive_scaling. The parent
supplies frozen baseline heads, matched indices and the exact checkpoint IDs.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import multiprocessing
import os
from pathlib import Path
import warnings

import numpy as np
from scipy.optimize import minimize
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from scripts.decode_inductive_scaling import RUNS, matched_index
from scripts.decode_scaling_logistic import DATASET, LOGISTIC, score, table


BASE = 'a621fdf7914c9b0073cc7c5f7a83a09410f5d2e394532c83d9f381d939d4664f'
ALLEN = '14a6a53eb5156d34f4388663a1745a67b20f22aca3fe6bc3244816655a8b9309'
GRID = [10.**i for i in range(-6, 4)]
TASKS = [(d, t) for d in DATASET for t in ('cell_type', 'region')
         if d != 'IBL' or t == 'region']


def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def check_folds(y, groups, folds, held_out):
    if set(groups) & set(held_out):
        raise ValueError('Evaluation animal in training')
    if len(y) != len(folds) or set(folds) not in ({0, 1}, {0, 1, 2}):
        raise ValueError('Invalid CV assignments')
    for f in np.unique(folds):
        valid = folds == f
        if set(groups[valid]) & set(groups[~valid]) or set(y[valid]) != set(y):
            raise ValueError('Animal leakage or missing class')


def region_folds(y, groups):
    for seed in range(42, 1042):
        cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
        folds = np.full(len(y), -1, dtype=int)
        for i, (_, valid) in enumerate(cv.split(np.zeros(len(y)), y, groups)):
            folds[valid] = i
        if all(set(y[folds == f]) == set(y) for f in range(3)):
            check_folds(y, groups, folds, [])
            return folds, seed
    raise ValueError('No valid stratified animal split')


def cell_folds(y, groups, units, rows):
    saved = {(r['unit_uid'], r['label'], r['animal']): int(r['fold']) for r in rows}
    keys = list(zip(units, y, groups))
    if len(keys) != len(rows) or len(set(keys)) != len(keys) or set(keys) != set(saved):
        raise ValueError('Cell cohort differs from six-area study')
    return np.array([saved[key] for key in keys])


def region_path(x, y, grid):
    """Multinomial logreg. Reparameterize to speed L-BFGS on correlated features.

    Rotation preserves the isotropic L2 penalty. A diagonal change of optimizer
    coordinates rescales BOTH logits and penalty, giving the original raw-space
    objective. All statistics come from this fit's training rows only. Check
    stationarity in original coordinates before accepting a fit.
    """
    n, p = x.shape
    k = int(y.max()) + 1
    center = x.mean(axis=0)
    centered = x - center
    eigen, rotation = np.linalg.eigh((centered.T @ centered) / n)
    design = np.ascontiguousarray(centered @ rotation)
    target = (np.arange(n), y)
    prior = np.bincount(y) / n
    intercept = np.log(prior)
    coef = np.zeros((p, k))
    for c in grid:
        strength = 1. / (n*c)
        scale = (np.maximum(0., eigen[:, None])/k + strength)**-.5

        def objective(theta):
            weights = theta[:-k].reshape(p, k) * scale
            z = design @ weights + theta[-k:]
            z -= z.max(axis=1, keepdims=True)
            loss = -z[target].sum()
            np.exp(z, out=z)
            norm = z.sum(axis=1, keepdims=True)
            loss = (loss + np.log(norm).sum())/n + .5*strength*np.sum(weights**2)
            z /= norm
            z[target] -= 1.
            grad = (design.T @ z / n + strength * weights) * scale
            return loss, np.concatenate((grad.ravel(), z.mean(axis=0)))

        initial = np.concatenate(((coef / scale).ravel(), intercept))
        result = minimize(objective, initial, method='L-BFGS-B', jac=True,
                          options=dict(gtol=1.e-6, ftol=1.e-13, maxiter=2500, maxls=50))
        coef = result.x[:-k].reshape(p, k) * scale
        intercept = result.x[-k:]
        # Chain rule back to weights acting on uncentered, unscaled inputs.
        db = result.jac[-k:]
        dw = rotation @ (result.jac[:-k].reshape(p, k) / scale) + np.outer(center, db)
        err = max(np.max(np.abs(dw)), np.max(np.abs(db)))
        if not result.success or not np.isfinite(err) or err > 1.e-4:
            # Preserve the original convergence requirement even if the change
            # of coordinates makes the transformed tolerance insufficient.
            yield fit_one(x, y, c)
        else:
            w = rotation @ coef
            yield w.T, intercept - center @ w, result.nit, 'lbfgs'


def fit_one(x, y, c):
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        model = LogisticRegression(**dict(LOGISTIC, C=c)).fit(x, y)
    if model.n_iter_.max() >= LOGISTIC['max_iter']:
        raise ValueError('Iteration limit')
    np.testing.assert_array_equal(model.classes_, np.arange(y.max()+1))
    return model.coef_, model.intercept_, int(model.n_iter_.max()), 'newton-cg'


def fits(x, y, grid, cell):
    if cell:
        return (fit_one(x, y, c) for c in grid)
    return region_path(x, y, grid)


def logits(x, model):
    values = x @ model[0].T + model[1]
    if values.shape[1] == 1:
        return np.column_stack((np.zeros(len(x)), values[:, 0]))
    return values


def choice(values):
    # GRID is strictly increasing. Prefer stronger regularization on ties.
    return int(np.flatnonzero(np.isclose(values, max(values), rtol=0., atol=1e-12))[0])


def select(x, y, folds, cell):
    from scripts.tune_allen_logistic_thresholds import tune_offsets, balanced
    k = int(y.max()) + 1
    oof = np.full((len(GRID), len(y), k), np.nan)
    cv_rows = []
    for f in np.unique(folds):
        valid = folds == f
        train = ~valid
        query = x[valid]
        for j, model in enumerate(fits(x[train], y[train], GRID, cell)):
            oof[j, valid] = logits(query, model)
            cv_rows.append(dict(fold=int(f), C=GRID[j], neurons=len(query),
                                solver=model[3], iterations=model[2],
                                raw_ba=balanced(y[valid], oof[j, valid].argmax(1), k)))
    if not np.isfinite(oof).all():
        raise ValueError('Incomplete out-of-fold predictions')
    offsets, raw, adjusted = [], [], []
    for scores in oof:
        shift, best, _ = tune_offsets(scores, y, list(range(k)))
        offsets.append(shift)
        raw.append(balanced(y, scores.argmax(1), k))
        adjusted.append(best)
    default = GRID.index(1.)
    regular, both = choice(raw), choice(adjusted)
    variants = dict(default=(default, False), C_only=(regular, False),
                    offsets_only=(default, True), tuned=(both, True))
    return variants, np.array(offsets), np.array([raw, adjusted]), oof, cv_rows


def read_means(store, entry, dataset):
    import h5py
    from src.artifacts.store import file_digest
    cid = entry['collection_id']
    info = store.read('collections', cid, verify=False)
    if info['recipe']['checkpoint_id'] != entry['checkpoint_id']:
        raise ValueError('Unexpected checkpoint')
    folder = store.path('collections', cid)
    arrays = []
    for row in json.loads((folder/'index.json').read_text())['sessions']:
        if row['dataset_id'] != DATASET[dataset]:
            continue
        shard = row['shard']
        for name in ('embeddings.h5', 'units.json', 'windows.json'):
            if file_digest(folder/shard/name) != info['files'][f'{shard}/{name}']:
                raise ValueError('Collection payload changed')
        with h5py.File(folder/shard/'embeddings.h5', 'r') as handle:
            x, n = handle['unit_mean'][:], handle['observation_count'][:]
        if x.shape != (row['units'], 256) or not np.isfinite(x).all() or not (n == row['windows']).all():
            raise ValueError('Incomplete embeddings')
        arrays.append(x)
    return np.concatenate(arrays)


def probe(x, y, folds, cell, baseline):
    # No evaluation features, predictions or labels enter this function.
    variants, shifts, objective, oof, fold_rows = select(x, y, folds, cell)
    params = {GRID.index(1.): baseline}
    missing = sorted({j for j, _ in variants.values()} - set(params))
    for j, model in zip(missing, fits(x, y, [GRID[j] for j in missing], cell)):
        params[j] = model
    return variants, shifts, objective, oof, fold_rows, params


def evaluate(root, stage, d, entry, task):
    from src.artifacts.store import ArtifactStore
    cid = entry['collection_id']
    base = root/'analyses'/BASE
    tag = f'{d}_{task}'
    data = dict(np.load(base/f'{tag}.npz'))
    ref = dict(np.load(base/f'{tag}_{cid}.npz'))
    test, labels = data['test'], data['labels']
    classes, y = np.unique(labels[~test], return_inverse=True)
    np.testing.assert_array_equal(classes, ref['classes'])
    folds = np.load(stage/f'{tag}_folds.npy')
    means = read_means(ArtifactStore(root / entry['source']), entry, d)
    x = means[data['indices']].astype(float)
    del means
    key = dict(dataset=d, task=task, epoch=entry['epoch'], steps=entry['steps'])
    path = stage/f"{tag}_E{entry['epoch']:02d}"
    path.mkdir()
    with threadpool_limits(limits=1):
        baseline = (ref['coef'], ref['intercept'], 0, 'parent')
        variants, shifts, objective, oof, fold_rows, params = probe(
            x[~test], y, folds, task == 'cell_type', baseline)
        np.savez(path/'cv.npz', C=GRID, logits=oof, offsets=shifts, objective=objective,
                 labels=y, classes=classes, folds=folds)
        table(path/'folds.csv', fold_rows)
        rows = []
        for method, (j, use_offsets) in variants.items():
            offsets = shifts[j] if use_offsets else np.zeros(len(classes))
            model = params[j]
            pred = classes[(logits(x[test], model) + offsets).argmax(axis=1)]
            if method == 'default':
                np.testing.assert_array_equal(pred, ref['predictions'])
            ba, matrix = score(labels[test], pred, classes)
            np.savez_compressed(path/f'{method}.npz', coef=model[0], intercept=model[1],
                                classes=classes, offsets=offsets, C=GRID[j],
                                predictions=pred, confusion=matrix)
            rows.append(dict(**key, method=method, C=GRID[j],
                             cv_ba=objective[int(use_offsets), j], balanced_accuracy=ba,
                             macro_f1=f1_score(labels[test], pred, average='macro'),
                             neurons=int(test.sum()), animals=len(set(data['animals'][test])),
                             nfolds=len(set(folds)), solver=model[3], iterations=model[2],
                             offsets=json.dumps(offsets.tolist()), collection_id=cid))
    return rows


def make_plan(store, prior, rows):
    from src.artifacts.store import digest, file_digest
    path = store.path('analyses', BASE)
    plans = {}
    for d, task in TASKS:
        tag = f'{d}_{task}'
        data = dict(np.load(path/f'{tag}.npz'))
        fields = [data[key].tolist() for key in ('units', 'labels', 'animals', 'test')]
        cohort = digest(fields)
        if {r['cohort_id'] for r in rows if r['dataset'] == d and r['task'] == task} != {cohort}:
            raise ValueError('Wrong parent cohort')
        train = ~data['test']
        y, groups = data['labels'][train], data['animals'][train]
        if task == 'cell_type':
            relative = f'cohorts/{d}_tuning_folds.csv'
            source = store.path('analyses', ALLEN)/relative
            if file_digest(source) != prior['files'][relative]:
                raise ValueError('Saved CV assignments changed')
            folds = cell_folds(y, groups, data['units'][train], read_csv(source))
            origin = f'{ALLEN}/{relative}'
        else:
            folds, seed = region_folds(y, groups)
            origin = f'StratifiedGroupKFold, seed {seed}'
        check_folds(y, groups, folds, data['animals'][~train])
        plans[tag] = dict(cohort=cohort, origin=origin, nfolds=len(set(folds)),
                          n_train=len(y), n_animals=len(set(groups)), folds=folds)
    return plans


def main():
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, required=True)
    args = parser.parse_args()
    if not 1 <= args.workers <= int(os.environ.get('OMP_NUM_THREADS', os.cpu_count() or 1)):
        raise ValueError('Invalid worker count')
    for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[var] = '1'
    root = args.store.resolve()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    store = ArtifactStore(root)
    parent = store.read('analyses', BASE, verify=True)
    prior = store.read('analyses', ALLEN, verify=False)
    if parent['recipe']['readout'] != LOGISTIC:
        raise ValueError('Unmatched default protocol')
    entries = sorted([e for e in parent['recipe']['entries'] if e['model'] == 'joint10'],
                     key=lambda e: e['epoch'])
    run, steps, epochs, _ = RUNS['joint10']
    if [(e['run_id'], e['epoch'], e['steps']) for e in entries] != [(run, i, i*steps) for i in epochs]:
        raise ValueError('Joint checkpoint selection changed')
    rows = [r for r in read_csv(store.path('analyses', BASE)/'metrics.csv') if r['run_id'] == run]
    if len(rows) != len(entries) * len(TASKS):
        raise ValueError('Missing parent results')
    plans = make_plan(store, prior, rows)
    for d in DATASET:
        ref = None
        for entry in entries:
            index = matched_index(ArtifactStore(root / entry['source']), entry['collection_id'], d)
            if not index or (ref is not None and ref != index):
                raise ValueError('Changed neuron or window population')
            ref = index
    scripts = (Path(__file__).stem, 'decode_inductive_scaling', 'decode_scaling_logistic',
               'tune_allen_logistic_thresholds')
    recipe = dict(operation='inductive_joint_probe_tuning_v1', parent=BASE, fold_source=ALLEN,
                  entries=entries, C=GRID, cell_logistic=LOGISTIC, run_id=run,
                  folds={key: {k: v for k, v in plan.items() if k != 'folds'}
                         for key, plan in plans.items()},
                  regions='L2 multinomial on raw neuron means, preconditioned L-BFGS, raw gradient <=1e-4',
                  selection='Maximize pooled pretrain OOF balanced accuracy. Ties lower C. '
                            'Exact binary threshold or 3 coordinate passes for class offsets.',
                  eval='Fixed unseen animals, same units as baseline, no evaluation selection.',
                  scripts={s: file_digest(Path(__file__).with_name(s+'.py')) for s in scripts},
                  implementation=implementation_stamp())
    print('Fold checks passed', recipe['folds'], flush=True)
    write_json(output/'resolved.json', recipe)
    parents = [dict(kind='analyses', id=i) for i in (BASE, ALLEN)]
    parents.extend(dict(kind='collections', id=e['collection_id']) for e in entries)
    with store.build('analyses', recipe, 'Joint 10M pretraining-only probe tuning', parents) as (stage, aid):
        if stage is not None:
            for tag, plan in plans.items():
                np.save(stage/f'{tag}_folds.npy', plan['folds'])
            # Return cell trajectories first, then the two reference checkpoints
            # for all regions, then balance remaining work across datasets.
            ordered = sorted(entries, key=lambda e: e['epoch'] not in (14, 41))
            jobs = [(d, e, task) for task in ('cell_type', 'region') for e in ordered
                    for d in ('IBL', 'VB', 'VC') if (d, task) in TASKS]
            results = []
            with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
                futures = [pool.submit(evaluate, root, stage, *job) for job in jobs]
                try:
                    for i, future in enumerate(as_completed(futures), 1):
                        batch = future.result()
                        results.extend(batch)
                        r = batch[-1]
                        print(f"{i}/{len(jobs)} {r['dataset']} {r['task']} E{r['epoch']} "
                              f"default {batch[0]['balanced_accuracy']:.5f} tuned {r['balanced_accuracy']:.5f}",
                              flush=True)
                        table(output/'pending.csv', results)
                        (output/'pending.csv').replace(output/'progress.csv')
                except BaseException:
                    for f in futures:
                        f.cancel()
                    raise
            results.sort(key=lambda r: (r['dataset'], r['task'], r['epoch'], r['method']))
            if len(results) != 4*len(rows):
                raise ValueError('Missing readouts')
            table(stage/'metrics.csv', results)
            write_json(stage/'index.json', dict(checkpoints=len(entries), tasks=len(TASKS),
                       readouts=len(results), default_predictions_verified=len(rows),
                       cv_fits=len(entries)*len(GRID)*sum(p['nfolds'] for p in plans.values())))
    store.read('analyses', aid, verify=True)
    for name in ('metrics.csv', 'index.json'):
        (output/name).write_bytes((store.path('analyses', aid)/name).read_bytes())
    write_json(output/'eden-result.json', dict(artifactId=aid, resolvedConfig='output/resolved.json'))
    print('Published', aid, flush=True)


if __name__ == '__main__':
    main()
