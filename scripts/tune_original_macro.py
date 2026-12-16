"""Re-evaluate fixed-split 10M readouts with class-balanced, standardized NuCLR probes.

The external animal split and inner animal folds are immutable across epochs.
Threshold means one binary logit cutoff or a vector of multiclass offsets.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
from pathlib import Path
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts.decode_original_regions import check_inventory
from scripts.decode_scaling_logistic import REGIONS, table
from scripts.tune_inductive_joint import (
    ALLEN, BASE, GRID, TASKS, choice, make_plan, matched_index, read_csv, read_means,
)
from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json

REFERENCE = {
    'cell_type': '6d93ac46553ce0d199e1446239e91142d668d59c6786a3ab02055835f64b26e8',
    'region': '57fa4e87440668d99e9f710ab5e1d95c8de55f9a1a66e5ed740fda96f560d8ec',
}
OPTIONS = dict(class_weight='balanced', fit_intercept=True, solver='newton-cg',
               max_iter=1000, tol=1e-4)


def macro(y, pred, k):
    correct = np.bincount(y[y == pred], minlength=k)
    return float(np.mean(2 * correct / (np.bincount(y, minlength=k) +
                                        np.bincount(pred, minlength=k))))


def coordinate(scores, y, shift, c):
    """Sweep a class against its best competitor. Prefix j switches j predictions to c."""
    n, k = scores.shape
    other = scores + shift
    other[:, c] = -np.inf
    rival = other.argmax(axis=1)
    margin = other[np.arange(n), rival] - scores[:, c]
    order = np.argsort(margin, kind='stable')
    m, labels, rival = margin[order], y[order], rival[order]
    # Equal margins switch as one block. Keep the current offset on score ties.
    cuts = np.r_[0, np.flatnonzero(m[1:] > m[:-1])+1, n]
    middle = cuts[1:-1]
    candidates = np.r_[m[0]-1., (m[middle-1]+m[middle])*.5, m[-1]+1.]
    support = np.bincount(y, minlength=k)
    total = np.r_[0, (labels == c).cumsum()] / (support[c] + np.arange(n+1))
    for j in range(k):
        if j == c:
            continue
        lost = rival == j
        calls = np.r_[lost[::-1].cumsum()[::-1], 0]
        hits = np.r_[(lost & (labels == j))[::-1].cumsum()[::-1], 0]
        total += hits / (support[j] + calls)
    objective = total[cuts] * (2./k)
    tied = np.flatnonzero(objective >= objective.max() - 1e-12)
    index = tied[np.argmin(np.abs(candidates[tied] - shift[c]))]
    proposal = shift.copy()
    proposal[c] = candidates[index]
    measured = macro(y, (scores + proposal).argmax(axis=1), k)
    # Adjacent representable logits can lack a representable midpoint.
    if abs(measured - objective[index]) > 1e-10:
        raise ValueError('Offset sweep failed direct F1 check')
    return proposal, measured


def tune(scores, y):
    k = scores.shape[1]
    shift = np.zeros(k)
    best = raw = macro(y, scores.argmax(axis=1), k)
    for _ in range(1 if k == 2 else 3):
        before = best
        for c in ([1] if k == 2 else range(k)):
            proposal, value = coordinate(scores, y, shift, c)
            if value > best + 1e-12:
                shift, best = proposal, value
        if best == before:
            break
    return shift, raw, best


def fit(z, y, c):
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        model = LogisticRegression(C=c, **OPTIONS).fit(z, y)
    if model.n_iter_.max() >= OPTIONS['max_iter']:
        raise ValueError('Iteration limit')
    return model


def logits(z, coef, intercept):
    values = z @ coef.T + intercept
    if values.shape[1] == 1:
        return np.column_stack((np.zeros(len(z)), values.ravel()))
    return values


def select(x, y, folds, folder):
    """Only pretraining animals enter tuning. Refit the scaler inside each fold."""
    k = int(y.max()) + 1
    oof = np.full((len(GRID), len(y), k), np.nan)
    iterations = []
    for fold in np.unique(folds):
        val = folds == fold
        scaler = StandardScaler().fit(x[~val])
        train_z, val_z = scaler.transform(x[~val]), scaler.transform(x[val])
        for j, c in enumerate(GRID):
            head = fit(train_z, y[~val], c)
            oof[j, val] = logits(val_z, head.coef_, head.intercept_)
            iterations.append(int(head.n_iter_.max()))
    if not np.isfinite(oof).all():
        raise ValueError('Missing validation scores')
    shifts, raw, adjusted = map(np.array, zip(*(tune(a, y) for a in oof)))
    default = GRID.index(1.)
    plan = {'original': (default, False), 'C_only': (choice(raw), False),
            'threshold_only': (default, True), 'tuned': (choice(adjusted), True)}
    np.savez(folder/'selection.npz', C=GRID, offsets=shifts, raw=raw, adjusted=adjusted,
             iterations=iterations, labels=y, folds=folds)
    return plan, shifts, raw, adjusted, max(iterations)


def train(x, y, folds, folder):
    plan, shifts, raw, adjusted, max_iter = select(x, y, folds, folder)
    scaler = StandardScaler().fit(x)
    z = scaler.transform(x)
    heads = {j: fit(z, y, GRID[j]) for j in sorted({p[0] for p in plan.values()})}
    for method, (j, adjust) in plan.items():
        h = heads[j]
        np.savez(folder/(method+'.npz'), mean=scaler.mean_, scale=scaler.scale_,
                 coef=h.coef_, intercept=h.intercept_, C=GRID[j],
                 offsets=shifts[j] if adjust else np.zeros(len(h.classes_)),
                 validation_f1=(adjusted if adjust else raw)[j])
    return max([max_iter] + [int(h.n_iter_.max()) for h in heads.values()])


def predict(path, x):
    with np.load(path) as h:
        z = (x - h['mean']) / h['scale']
        score = logits(z, h['coef'], h['intercept']) + h['offsets']
        return score.argmax(1), float(h['C']), float(h['validation_f1'])


def evaluate(root, stage, d, task, entry, cohort):
    name = f'{d}_{task}'
    cid, run, epoch = entry['collection_id'], entry['run_id'], entry['epoch']
    folder = stage / f'{name}_{run}_E{epoch}'
    folder.mkdir()
    store = ArtifactStore(root)
    with np.load(store.path('analyses', BASE)/(name+'.npz')) as data:
        test = data['test']
        labels = data['labels']
        x = read_means(ArtifactStore(root / entry['source']), entry, d)[data['indices']].astype(float)
    classes, y = np.unique(labels, return_inverse=True)
    folds = np.load(stage/(name+'_folds.npy'))
    results, counts = [], []
    with threadpool_limits(limits=1):
        max_iter = train(x[~test], y[~test], folds, folder)
        query, truth = x[test], y[test]
        methods = {m: folder/(m+'.npz') for m in ('original', 'C_only', 'threshold_only', 'tuned')}
        if task == 'cell_type' and entry['model'] == d:
            anchor = stage / f'{name}_{run}_E5'
            for m in ('original', 'tuned'):
                methods['fixed_'+m] = anchor/(m+'.npz')
        for method, model in methods.items():
            pred, c, validation = predict(model, query)
            if method == 'original':
                path = store.path('analyses', REFERENCE[task])/f'{d}_{cid}.npz'
                with np.load(path) as ref, np.load(model) as current:
                    for field in ('mean', 'scale'):
                        np.testing.assert_allclose(current[field], ref[field], rtol=1e-10, atol=1e-10)
                    np.testing.assert_array_equal(ref['truth'], classes[truth])
                    np.testing.assert_array_equal(ref['predictions'], classes[pred])
            np.save(folder/(method+'_pred.npy'), pred)
            k = len(classes)
            score = macro(truth, pred, k)
            np.testing.assert_allclose(score, f1_score(truth, pred, average='macro'), atol=1e-12)
            key = dict(dataset=d, task=task, run_id=run, epoch=epoch, steps=entry['steps'],
                       encoder=entry['model'], method=method)
            results.append(dict(**key, macro_f1=score, C=c, cv_macro_f1=validation, cohort_id=cohort,
                                collection_id=cid, checkpoint_id=entry['checkpoint_id'], max_iter=max_iter))
            for i, label in enumerate(classes):
                counts.append(dict(**key, label=label, actual=int(np.sum(truth == i)),
                                   predicted=int(np.sum(pred == i)), correct=int(np.sum((truth == i) & (pred == i)))))
    return results, counts


def prepare(store):
    parent = store.read('analyses', BASE, verify=False)
    entries = parent['recipe']['entries']
    check_inventory(entries)
    if set(parent['recipe']['allen_areas']) != set(REGIONS):
        raise ValueError('Unexpected visual areas')
    for name in ['metrics.csv'] + [f'{d}_{t}.npz' for d, t in TASKS]:
        if file_digest(store.path('analyses', BASE)/name) != parent['files'][name]:
            raise ValueError('Cohort file changed')
    rows = read_csv(store.path('analyses', BASE)/'metrics.csv')
    plans = make_plan(store, store.read('analyses', ALLEN, verify=False), rows)
    for task, aid in REFERENCE.items():
        r = store.read('analyses', aid, verify=True)['recipe']
        if (r['parent'] != BASE or r['scaler'] != 'StandardScaler' or
                r['classifier'] != dict(OPTIONS, C=1., penalty='l2')):
            raise ValueError(f'Unexpected {task} reference')
    # Repeat the baseline unit/window checks before using the saved indices.
    jobs = []
    for d in ('IBL', 'VB', 'VC'):
        index = None
        for e in entries:
            if e['model'] not in (d, 'joint10'):
                continue
            current = matched_index(ArtifactStore(store.root/e['source']), e['collection_id'], d)
            if not current or (index is not None and current != index):
                raise ValueError('Units, windows or splits changed')
            index = current
            for dataset, task in TASKS:
                if dataset == d:
                    jobs.append((d, task, e, plans[f'{d}_{task}']['cohort']))
    if len(jobs) != 347:
        raise ValueError('Incomplete inventory')
    return plans, entries, jobs


def run(root, stage, output, jobs, workers):
    def anchor(j):
        return j[1] == 'cell_type' and j[2]['model'] == j[0] and j[2]['epoch'] == 5

    results, counts = [], []
    # Freeze both E5 pipelines before scheduling their later evaluations.
    for job in filter(anchor, jobs):
        batch, per_class = evaluate(root, stage, *job)
        results.extend(batch)
        counts.extend(per_class)
    ordered = sorted((j for j in jobs if not anchor(j)), key=lambda j: (
        j[1] != 'cell_type', j[0] != 'IBL', abs(j[2]['steps']-50000)))
    with ProcessPoolExecutor(workers, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(evaluate, root, stage, *j) for j in ordered]
        try:
            for n, f in enumerate(as_completed(futures), 3):
                batch, per_class = f.result()
                results.extend(batch)
                counts.extend(per_class)
                row = batch[0]
                print(f"{n}/347 {row['dataset']} {row['task']} {row['run_id']} E{row['epoch']}", flush=True)
                if n % 5 == 0 or n in (148, 347):
                    table(output/'pending.csv', results)
                    (output/'pending.csv').replace(output/'progress.csv')
        except BaseException:
            for f in futures:
                f.cancel()
            raise
    if len(results) != 1520 or len(counts) != 4*(1398+380)+2*(23*2+43*3):
        raise ValueError('Incomplete task outputs')
    for name, records in [('metrics', results), ('counts', counts)]:
        records.sort(key=lambda r: (r['dataset'], r['task'], r['run_id'], r['epoch'], r['method']))
        table(stage/(name+'.csv'), records)
    write_json(stage/'index.json', dict(evaluations=len(results), baseline_predictions_matched=347,
                                       checkpoints=117, max_iterations=max(r['max_iter'] for r in results)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--store', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--workers', type=int, required=True)
    args = p.parse_args()
    if not 1 <= args.workers <= int(os.environ.get('OMP_NUM_THREADS', os.cpu_count() or 1)):
        raise ValueError('Invalid worker count')
    for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[var] = '1'
    output = args.output
    output.mkdir(exist_ok=True, parents=True)
    store = ArtifactStore(args.store)
    plans, entries, jobs = prepare(store)
    recipe = dict(operation='inductive_original_macro_readouts_v1', parent=BASE,
                  reference=REFERENCE, folds_source=ALLEN, entries=entries, classifier=OPTIONS,
                  scaler='StandardScaler trained inside each animal fold and on full training only',
                  folds={k: {a: b for a, b in plan.items() if a != 'folds'} for k, plan in plans.items()},
                  grid=GRID, default_C=1., selection='Pooled out-of-fold macro F1, smaller C wins ties. '
                  'One binary threshold or three sweeps over class offsets, strict improvements only.',
                  frozen='Single-dataset E5 scaler, weights, bias, offsets and C unchanged',
                  evaluation='Macro F1 pooled over fixed unseen animals. Six Allen areas, ten IBL groups.',
                  script=file_digest(Path(__file__)), implementation=implementation_stamp())
    write_json(output/'resolved.json', recipe)
    print('Verified inputs', recipe['folds'], flush=True)
    parents = [dict(kind='analyses', id=k) for k in (BASE, ALLEN, *REFERENCE.values())]
    parents.extend(dict(kind='collections', id=e['collection_id']) for e in entries)
    with store.build('analyses', recipe, 'NuCLR macro F1 tuning and E5 retention', parents) as (stage, aid):
        if stage is not None:
            for name, plan in plans.items():
                np.save(stage/(name+'_folds.npy'), plan['folds'])
            with threadpool_limits(limits=1):
                run(store.root, stage, output, jobs, args.workers)
    store.read('analyses', aid, verify=True)
    for name in ('metrics.csv', 'counts.csv', 'index.json'):
        (output/name).write_bytes((store.path('analyses', aid)/name).read_bytes())
    write_json(output/'eden-result.json', dict(artifactId=aid, resolvedConfig='output/resolved.json'))
    print('Verified', aid, flush=True)


if __name__ == '__main__':
    main()
