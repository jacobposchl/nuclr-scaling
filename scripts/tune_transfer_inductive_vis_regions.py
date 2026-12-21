"""Tuned six-area region probes transferred across datasets in joint NuCLR (E14, E41).

Extends ``scripts/transfer_inductive_vis_regions.py`` (published defaults stay as they
are) with the matched December 16-17 readout tuning used for slides 27-36
(commit 6c7ed98, ``tune_original_macro.py``; Job 87a660a5):

* Probe: training-only StandardScaler and class-balanced L2 logistic regression
  (newton-cg, tol 1e-4, iteration limit 1000, intercept). Default C = 1.
* Tuning uses only the *source* dataset's pretraining animals. Three
  StratifiedGroupKFold animal folds; the scaler and classifier are refit inside
  every fold. C ranges over 1e-6 ... 1e3 (powers of ten); the objective is pooled
  out-of-fold six-class macro F1 and smaller C wins ties.
* Score offsets: one additive offset per class logit, prediction by a single
  argmax. Up to three coordinate sweeps, strict improvements only (verbatim from
  6c7ed98).
* Arms: default (C = 1, no offsets), C only, offsets only (C = 1), C + offsets.
* Each source probe is frozen (scaler, weights, bias, offsets) and applied to
  held-out target animals. VB and VC refit controls are the same VB and VC
  source probes scored on their own held-out animals. Target data never enter
  tuning.

Bootstrap draws reuse the default analysis's per-target generators (seed and
seed + 1), so every arm, condition and checkpoint on a target shares the
same resampled animals as the published defaults.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import warnings

for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_var, '4')

import numpy as np

from scripts.transfer_inductive_vis_regions import (
    CONDITIONS, DATASET, EPOCHS, REGIONS, STEPS_PER_EPOCH, TARGETS, animal_confusions, check_expected,
    cohort, confusion, coverage, entries, identity, interval, load, multiplicities, name, resampled,
    scores, summarize, verify_point, vis_mapping, write_rows,
)

GRID = [10. ** i for i in range(-6, 4)]
DEFAULT_C = 1.
ARMS = ('default', 'C_only', 'offsets_only', 'C_offsets')
OPTIONS = dict(class_weight='balanced', fit_intercept=True, solver='newton-cg', max_iter=1000, tol=1e-4)
NFOLDS = 3
FOLD_SEEDS = range(42, 1042)
# Published default analysis (Job b4bdf5a2): its predictions must be reproduced exactly.
DEFAULT_ANALYSIS = 'c54d30e3f3d4363aca207a892bcbbeb6cafa017fbce42b1ebe8eb3ca527a24ea'


# ---------------------------------------------------------------- folds

def fold_problems(y, groups, folds, k):
    """Return (training-fold problems, validation-fold problems) for a fold assignment."""
    train, valid = [], []
    for f in range(NFOLDS):
        v = folds == f
        if not v.any() or set(groups[v]) & set(groups[~v]):
            raise ValueError('Animal shared between training and validation folds')
        if set(y[~v]) != set(range(k)):
            train.append(f)
        if set(y[v]) != set(range(k)):
            valid.append(f)
    return train, valid


def animal_folds(y, groups, k=len(REGIONS)):
    """First StratifiedGroupKFold seed whose folds keep every class in every training fold.

    Prefer the prior rule (every class in every validation fold too). If no seed satisfies
    it, as for IBL VISal with two animals across three folds, accept a split where every
    training fold has all classes and the pooled out-of-fold predictions cover every class.
    """
    from sklearn.model_selection import StratifiedGroupKFold
    relaxed = None
    for seed in FOLD_SEEDS:
        cv = StratifiedGroupKFold(n_splits=NFOLDS, shuffle=True, random_state=seed)
        folds = np.full(len(y), -1, dtype=int)
        for i, (_, v) in enumerate(cv.split(np.zeros(len(y)), y, groups)):
            folds[v] = i
        if (folds < 0).any():
            continue
        train, valid = fold_problems(y, groups, folds, k)
        if train:
            continue
        if not valid:
            return folds, seed, 'every class in every training and validation fold'
        if relaxed is None:
            relaxed = (folds, seed, 'every class in every training fold; validation folds '
                       f'{valid} lack a class, pooled out-of-fold predictions cover all classes')
    if relaxed is None:
        raise ValueError('No animal split keeps every class in every training fold')
    return relaxed


# ---------------------------------------------------------------- offsets (verbatim from 6c7ed98)

def macro(y, pred, k):
    correct = np.bincount(y[y == pred], minlength=k)
    return float(np.mean(2 * correct / (np.bincount(y, minlength=k) +
                                        np.bincount(pred, minlength=k))))


def coordinate(scores_, y, shift, c):
    """Sweep a class against its best competitor. Prefix j switches j predictions to c."""
    n, k = scores_.shape
    other = scores_ + shift
    other[:, c] = -np.inf
    rival = other.argmax(axis=1)
    margin = other[np.arange(n), rival] - scores_[:, c]
    order = np.argsort(margin, kind='stable')
    m, labels, rival = margin[order], y[order], rival[order]
    # Equal margins switch as one block. Keep the current offset on score ties.
    cuts = np.r_[0, np.flatnonzero(m[1:] > m[:-1]) + 1, n]
    middle = cuts[1:-1]
    candidates = np.r_[m[0] - 1., (m[middle - 1] + m[middle]) * .5, m[-1] + 1.]
    support = np.bincount(y, minlength=k)
    total = np.r_[0, (labels == c).cumsum()] / (support[c] + np.arange(n + 1))
    for j in range(k):
        if j == c:
            continue
        lost = rival == j
        calls = np.r_[lost[::-1].cumsum()[::-1], 0]
        hits = np.r_[(lost & (labels == j))[::-1].cumsum()[::-1], 0]
        total += hits / (support[j] + calls)
    objective = total[cuts] * (2. / k)
    tied = np.flatnonzero(objective >= objective.max() - 1e-12)
    index = tied[np.argmin(np.abs(candidates[tied] - shift[c]))]
    proposal = shift.copy()
    proposal[c] = candidates[index]
    measured = macro(y, (scores_ + proposal).argmax(axis=1), k)
    # Adjacent representable logits can lack a representable midpoint.
    if abs(measured - objective[index]) > 1e-10:
        raise ValueError('Offset sweep failed direct F1 check')
    return proposal, measured


def tune(scores_, y):
    k = scores_.shape[1]
    shift = np.zeros(k)
    best = raw = macro(y, scores_.argmax(axis=1), k)
    for _ in range(1 if k == 2 else 3):
        before = best
        for c in ([1] if k == 2 else range(k)):
            proposal, value = coordinate(scores_, y, shift, c)
            if value > best + 1e-12:
                shift, best = proposal, value
        if best == before:
            break
    return shift, raw, best


def choice(values):
    """GRID is strictly increasing. Prefer stronger regularization on ties."""
    values = np.asarray(values, dtype=float)
    return int(np.flatnonzero(np.isclose(values, values.max(), rtol=0., atol=1e-12))[0])


# ---------------------------------------------------------------- fitting

def fit_head(z, y, c):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        model = LogisticRegression(C=c, **OPTIONS).fit(z, y)
    if model.n_iter_.max() >= OPTIONS['max_iter']:
        raise ValueError('Iteration limit reached')
    if not np.array_equal(model.classes_, np.arange(len(REGIONS))):
        raise ValueError('Classifier classes differ from the fixed six areas')
    return model


def oof_logits(x, y, folds):
    """Pooled out-of-fold logits for every C; scaler and head refit inside each fold."""
    from sklearn.preprocessing import StandardScaler
    oof = np.full((len(GRID), len(y), len(REGIONS)), np.nan)
    iterations = np.zeros((NFOLDS, len(GRID)), dtype=int)
    for f in range(NFOLDS):
        v = folds == f
        scaler = StandardScaler().fit(x[~v])
        zt, zv = scaler.transform(x[~v]), scaler.transform(x[v])
        for j, c in enumerate(GRID):
            head = fit_head(zt, y[~v], c)
            oof[j, v] = zv @ head.coef_.T + head.intercept_
            iterations[f, j] = int(head.n_iter_.max())
    if not np.isfinite(oof).all():
        raise ValueError('Missing out-of-fold scores')
    return oof, iterations


def select(oof, y):
    shifts, raw, adjusted = map(np.array, zip(*(tune(a, y) for a in oof)))
    d = GRID.index(DEFAULT_C)
    plan = {'default': (d, False), 'C_only': (choice(raw), False),
            'offsets_only': (d, True), 'C_offsets': (choice(adjusted), True)}
    return plan, shifts, raw, adjusted


def final_heads(x, y, plan, shifts, default_model):
    """Refit on all source pretraining animals. C = 1 reuses the published default fit."""
    from sklearn.preprocessing import StandardScaler
    sc = default_model.named_steps['scaler']
    if list(default_model.named_steps['classifier'].classes_) != list(REGIONS):
        raise ValueError('Default head class order differs from the fixed six areas')
    scaler = StandardScaler().fit(x)
    np.testing.assert_allclose(scaler.mean_, sc.mean_, rtol=0, atol=1e-12)
    np.testing.assert_allclose(scaler.scale_, sc.scale_, rtol=0, atol=1e-12)
    z = scaler.transform(x)
    fits = {GRID.index(DEFAULT_C): default_model.named_steps['classifier']}
    for j in sorted({j for j, _ in plan.values()} - set(fits)):
        fits[j] = fit_head(z, y, GRID[j])
    heads = {}
    for arm, (j, adjust) in plan.items():
        h = fits[j]
        heads[arm] = dict(mean=scaler.mean_, scale=scaler.scale_, coef=h.coef_, intercept=h.intercept_,
                          offsets=shifts[j] if adjust else np.zeros(len(REGIONS)), C=GRID[j],
                          iterations=int(np.max(h.n_iter_)))
    return heads


def predict(head, x):
    z = (x - head['mean']) / head['scale']
    return (z @ head['coef'].T + head['intercept'] + head['offsets']).argmax(1)


# ---------------------------------------------------------------- comparisons

def arm_differences(results, boots):
    """Paired within-draw differences between arms on the same condition and checkpoint."""
    rows = []
    cache = {}

    def sample(key):
        if key not in cache:
            cache[key] = scores(resampled(results[key]['per_animal'], boots[key[3]][1]))
        return cache[key]

    pairs = [(a, 'default') for a in ARMS[1:]] + [('C_offsets', 'C_only')]
    for (arm, epoch, source, target, kind) in sorted(results):
        for a, b in pairs:
            if arm != a:
                continue
            ka, kb = (a, epoch, source, target, kind), (b, epoch, source, target, kind)
            pa, pb = scores(results[ka]['matrix']), scores(results[kb]['matrix'])
            sa, sb = sample(ka), sample(kb)
            metrics = [('balanced_accuracy', None), ('macro_f1', None)]
            metrics += [(m, i) for m in ('recall', 'f1') for i in range(len(REGIONS))]
            for metric, i in metrics:
                point = (pa[metric] - pb[metric]) if i is None else (pa[metric][i] - pb[metric][i])
                values = (sa[metric] - sb[metric]) if i is None else (sa[metric][:, i] - sb[metric][:, i])
                lo, hi, n = interval(values)
                finite = values[np.isfinite(values)]
                rows.append(dict(comparison=f'{a}_minus_{b}', epoch=epoch, condition=name(source, target, kind),
                                 source=source, target=target, kind=kind,
                                 metric=metric if i is None else f'{metric}_{REGIONS[i]}',
                                 difference=float(point), ci_low=lo, ci_high=hi, effective_draws=n,
                                 share_draws_above_zero=float((finite > 0).mean()) if n else np.nan))
    return rows


# ---------------------------------------------------------------- main

def main():
    from src.artifacts.store import ArtifactStore, digest, file_digest, implementation_stamp, write_json
    from threadpoolctl import threadpool_limits
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('store', 'tree', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--draws', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=20261221)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    root = args.store.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    import unittest
    suite = unittest.defaultTestLoader.loadTestsFromNames(
        ['tests.test_tune_transfer_inductive_vis_regions', 'tests.test_transfer_inductive_vis_regions',
         'tests.test_cosmos_logreg'])
    with (args.output / 'tests.log').open('w') as log:
        outcome = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    if not outcome.wasSuccessful():
        raise SystemExit('Unit tests failed; see tests.log')

    store = ArtifactStore(root)
    prior = store.read('analyses', DEFAULT_ANALYSIS, verify=True)
    prior_dir = store.path('analyses', DEFAULT_ANALYSIS)
    with np.load(prior_dir / 'predictions.npz') as p:
        prior_preds = {k: p[k] for k in p.files}
    with np.load(prior_dir / 'bootstrap.npz') as b:
        prior_boot = {k: b[k] for k in b.files}
    with args.tree.open() as stream:
        mapping = vis_mapping(list(csv.DictReader(stream)))
    if file_digest(args.tree) != prior['recipe']['atlas_sha256']:
        raise ValueError('Atlas differs from the default analysis')
    selected = entries(root)
    if [e['collection_id'] for e in selected] != [e['collection_id'] for e in prior['recipe']['entries']]:
        raise ValueError('Checkpoint collections differ from the default analysis')

    cohorts, cov, identities = {}, [], {}
    for d in DATASET:
        refs = []
        for entry in selected:
            rows, _, pooling, _ = load(root, entry, d, False)
            c = cohort(rows, d, mapping)
            refs.append((digest(identity(rows, c)), digest(pooling)))
            cohorts[d] = c
        if refs[0] != refs[1]:
            raise ValueError(f'{d}: E14 and E41 cohorts or windows differ')
        identities[d] = dict(cohort=refs[0][0], windows=refs[0][1])
        if identities[d] != prior['recipe']['cohort_identity'][d]:
            raise ValueError(f'{d}: cohort differs from the default analysis')
        cov.extend(coverage(d, c))
    check_expected(cov)

    boots = {}
    for i, target in enumerate(TARGETS):
        t = cohorts[target]
        order = np.asarray(sorted(set(t['animals'][t['test']])))
        boots[target] = (order, multiplicities(len(order), args.draws, args.seed + i))
        if (not np.array_equal(order.astype(str), prior_boot[f'{target}_animals'])
                or not np.array_equal(boots[target][1], prior_boot[f'{target}_multiplicities'])):
            raise ValueError(f'{target}: bootstrap draws differ from the default analysis')
        for key in ('units', 'animals', 'labels'):
            if not np.array_equal(t[key][t['test']].astype(str), prior_preds[f'{target}_{key}']):
                raise ValueError(f'{target}: held-out {key} differ from the default analysis')

    index = {r: i for i, r in enumerate(REGIONS)}
    folds, fold_rows = {}, []
    for d in DATASET:
        c = cohorts[d]
        train = ~c['test']
        y, groups = np.array([index[v] for v in c['labels'][train]]), c['animals'][train]
        f, seed, rule = animal_folds(y, groups)
        folds[d] = f
        for k in range(NFOLDS):
            v = f == k
            for r, label in enumerate(REGIONS):
                fold_rows.append(dict(dataset=d, fold=k, fold_seed=seed, rule=rule, region=label,
                                      train_neurons=int(((~v) & (y == r)).sum()),
                                      train_animals=len(set(groups[(~v) & (y == r)])),
                                      validation_neurons=int((v & (y == r)).sum()),
                                      validation_animals=len(set(groups[v & (y == r)]))))
        print(d, 'folds: seed', seed, '|', rule, flush=True)

    recipe = dict(operation='joint_inductive_vis_region_transfer_tuned_v1', default_analysis=DEFAULT_ANALYSIS,
                  entries=selected, regions=REGIONS, conditions=CONDITIONS, arms=ARMS, grid=GRID,
                  classifier=dict(OPTIONS, penalty='l2', scaler='StandardScaler (training rows only)'),
                  tuning=dict(protocol='matched Dec 16-17 readout tuning (commit 6c7ed98, Job 87a660a5)',
                              data='source pretraining animals only; target data never used',
                              folds=f'{NFOLDS} StratifiedGroupKFold animal folds, first seed in 42..1041 meeting '
                                    'the class-coverage rule; scaler and head refit inside each fold',
                              objective='pooled out-of-fold six-class macro F1; smaller C wins ties',
                              offsets='one additive offset per class logit, single argmax; up to three '
                                      'coordinate sweeps, strict improvements only'),
                  transfer='source scaler, weights, bias and offsets frozen and applied to held-out target animals',
                  cohort_identity=identities,
                  bootstrap=dict(draws=args.draws, seeds={t: args.seed + i for i, t in enumerate(TARGETS)},
                                 shared_with=DEFAULT_ANALYSIS),
                  script_sha256=file_digest(Path(__file__)), implementation=implementation_stamp())
    write_json(args.output / 'resolved.json', recipe)
    parents = [dict(kind='analyses', id=DEFAULT_ANALYSIS)] + [dict(kind='collections', id=e['collection_id'])
                                                              for e in selected]
    with store.build('analyses', recipe, 'Tuned six-area region transfer in joint NuCLR E14/E41',
                     parents=parents) as (stage, aid):
        if stage is not None:
            from scripts.transfer_inductive_vis_regions import fit
            results, heads_out, preds, selection_rows, oof_out = {}, {}, {}, [], {}
            for entry in selected:
                epoch = entry['epoch']
                features = {}
                for d in DATASET:
                    rows, x, _, _ = load(root, entry, d, True)
                    c = cohorts[d]
                    if digest(identity(rows, c)) != identities[d]['cohort'] or x.shape[1] != 256:
                        raise ValueError(f'{d} E{epoch}: rows and features are not paired with the cohort')
                    features[d] = np.asarray(x[c['indices']], dtype=np.float64)
                heads = {}
                for d in DATASET:
                    c = cohorts[d]
                    train = ~c['test']
                    x, y = features[d][train], np.array([index[v] for v in c['labels'][train]])
                    with threadpool_limits(limits=args.threads):
                        oof, iterations = oof_logits(x, y, folds[d])
                        plan, shifts, raw, adjusted = select(oof, y)
                        heads[d] = final_heads(x, y, plan, shifts, fit(x, c['labels'][train]))
                    oof_out[f'E{epoch}_{d}_oof'] = oof.astype(np.float32)
                    oof_out[f'E{epoch}_{d}_iterations'] = iterations
                    for j, cval in enumerate(GRID):
                        selection_rows.append(dict(epoch=epoch, source=d, C=cval, oof_macro_f1=raw[j],
                                                   oof_macro_f1_with_offsets=adjusted[j],
                                                   offsets=json.dumps([round(float(v), 6) for v in shifts[j]]),
                                                   max_fold_iterations=int(iterations[:, j].max()),
                                                   selected_by=';'.join(a for a, (k, _) in plan.items() if k == j)))
                    for arm, h in heads[d].items():
                        heads_out.update({f'E{epoch}_{d}_{arm}_{k}': np.asarray(v) for k, v in h.items()})
                        print(f'E{epoch} {d} {arm}: C={h["C"]:g} offsets={np.round(h["offsets"], 3).tolist()}',
                              flush=True)
                for source, target, kind in CONDITIONS:
                    s, t = cohorts[source], cohorts[target]
                    true, animals = t['labels'][t['test']], t['animals'][t['test']]
                    for arm in ARMS:
                        pred = np.asarray(REGIONS)[predict(heads[source][arm], features[target][t['test']])]
                        if arm == 'default' and not np.array_equal(
                                pred, prior_preds[f'E{epoch}_{source}_to_{target}']):
                            raise ValueError(f'E{epoch} {source}->{target}: default predictions changed')
                        matrix = confusion(true, pred)
                        verify_point(true, pred, matrix)
                        per_animal = animal_confusions(true, pred, animals, boots[target][0])
                        train = ~s['test']
                        results[arm, epoch, source, target, kind] = dict(
                            matrix=matrix, per_animal=per_animal, iterations=heads[source][arm]['iterations'],
                            C=heads[source][arm]['C'],
                            train_neurons=int(train.sum()), train_animals=len(set(s['animals'][train])),
                            test_neurons=int(len(true)), test_animals=len(set(animals)),
                            train_support={r: (int((train & (s['labels'] == r)).sum()),
                                               len(set(s['animals'][train & (s['labels'] == r)]))) for r in REGIONS},
                            test_support={r: len(set(animals[true == r])) for r in REGIONS})
                        preds[f'{arm}_E{epoch}_{source}_to_{target}'] = pred.astype(str)
                        print(f'E{epoch} {name(source, target, kind)} {arm}: '
                              f'BA {scores(matrix)["balanced_accuracy"]:.4f} F1 {scores(matrix)["macro_f1"]:.4f}',
                              flush=True)
            cond_rows, region_rows, diff_rows, matrix_rows = [], [], [], []
            for arm in ARMS:
                subset = {k[1:]: v for k, v in results.items() if k[0] == arm}
                parts = summarize(subset, boots, args.draws, args.seed)
                for rows_, part in zip((cond_rows, region_rows, diff_rows, matrix_rows), parts):
                    for row in part:
                        row = dict(arm=arm, **row)
                        if 'condition' in row and 'source' in row and rows_ is cond_rows:
                            row['C'] = subset[(row['epoch'], row['source'], row['target'], row['kind'])]['C']
                        rows_.append(row)
            write_rows(stage / 'conditions.csv', cond_rows)
            write_rows(stage / 'per_region.csv', region_rows)
            write_rows(stage / 'differences.csv', diff_rows)
            write_rows(stage / 'arm_differences.csv', arm_differences(results, boots))
            write_rows(stage / 'confusion.csv', matrix_rows)
            write_rows(stage / 'selection.csv', selection_rows)
            write_rows(stage / 'folds.csv', fold_rows)
            write_rows(stage / 'coverage.csv', cov)
            np.savez_compressed(stage / 'heads.npz', **heads_out)
            np.savez_compressed(stage / 'predictions.npz', **preds)
            np.savez_compressed(stage / 'oof.npz', **oof_out,
                                **{f'{d}_folds': f for d, f in folds.items()})
            write_json(stage / 'index.json', dict(
                conditions='conditions.csv', per_region='per_region.csv', differences='differences.csv',
                arm_differences='arm_differences.csv', confusion='confusion.csv', selection='selection.csv',
                folds='folds.csv', coverage='coverage.csv', heads='heads.npz', predictions='predictions.npz',
                oof='oof.npz', default_predictions_matched=len(CONDITIONS) * len(EPOCHS),
                bootstrap=f'shared with {DEFAULT_ANALYSIS}/bootstrap.npz'))
    store.read('analyses', aid, verify=True)
    folder = store.path('analyses', aid)
    for item in sorted(folder.iterdir()):
        if item.is_file() and item.suffix in ('.csv', '.json', '.npz') and item.name != 'oof.npz':
            (args.output / item.name).write_bytes(item.read_bytes())
    write_json(args.output / 'eden-result.json', dict(artifactId=aid, resolvedConfig='output/resolved.json'))
    print('Published', aid, flush=True)


if __name__ == '__main__':
    main()
