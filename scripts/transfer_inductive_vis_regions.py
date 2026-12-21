"""Frozen six-area visual-region probes transferred across datasets in joint NuCLR.

Run as a module on the workstation. Reads the joint inductive package
(gy8rikh7, 10M, seed 42) in place at E14 and E41. For each checkpoint it fits
the repository's default Allen probe (``fit_logreg``: StandardScaler and
balanced L2 logistic regression, C = 1) on the pretraining animals of one
dataset, then freezes scaler and head and scores held-out animals of another:

    IBL -> VB, IBL -> VC, VB -> VC, VC -> VB        (transfer)
    VB -> VB, VC -> VC                              (target refit controls)

Labels are the fixed areas VISp, VISal, VISam, VISl, VISpm and VISrl. Each
original Allen acronym, including IBL layer labels, is mapped to the one of
these areas that is its ancestor in the Allen structure tree. No minimum
support filter is applied and no area is dropped. Uncertainty comes from a
percentile bootstrap over held-out target animals with all their neurons,
using the same animal multiplicities for every condition and checkpoint
scored on that target. The intervals are conditional on the fitted probes.
"""
import argparse
import csv
import json
import os
from pathlib import Path

for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_var, '4')

import numpy as np

REGIONS = ('VISal', 'VISam', 'VISl', 'VISp', 'VISpm', 'VISrl')
DATASET = {'VB': 'allen_visual_behavior', 'VC': 'allen_visual_coding', 'IBL': 'ibl_brain_wide_bench_2026'}
SESSIONS = {'VB': (88, 15), 'VC': (42, 16), 'IBL': (391, 29)}
RUN, STEPS_PER_EPOCH = 'gy8rikh7', 3658
PACKAGE = '.working/packages/inductive-ibl-joint/joint-150k-a79a1fbabc82'
# Epoch: (collection prefix, checkpoint prefix) from the vault's joint embedding note.
EPOCHS = {14: ('2e58127fe592', '03694cc6e9c4'), 41: ('2a32c6ece948', '88e7a9c82a48')}
E41_CHECKPOINT = '88e7a9c82a48fdb929016689fae233722e454a43c964e7d0ae683b017ee73625'
# Held-out-animal six-area support from the earlier joint analysis (artifact a621fdf7).
EXPECTED = {
    ('VB', 'pretrain'): {'VISal': (3798, 45), 'VISam': (4032, 45), 'VISl': (4194, 45),
                         'VISp': (4299, 46), 'VISpm': (4729, 46), 'VISrl': (3210, 46)},
    ('VB', 'eval'): {'VISal': (738, 8), 'VISam': (780, 8), 'VISl': (806, 8),
                     'VISp': (762, 8), 'VISpm': (911, 8), 'VISrl': (528, 8)},
    ('VC', 'pretrain'): {'VISal': (2190, 31), 'VISam': (2038, 34), 'VISl': (1473, 29),
                         'VISp': (2616, 39), 'VISpm': (1160, 24), 'VISrl': (1951, 37)},
    ('VC', 'eval'): {'VISal': (846, 13), 'VISam': (870, 15), 'VISl': (537, 12),
                     'VISp': (1017, 16), 'VISpm': (562, 11), 'VISrl': (616, 13)},
}
CONDITIONS = (  # source, target, kind
    ('VB', 'VB', 'refit'), ('IBL', 'VB', 'transfer'), ('VC', 'VB', 'transfer'),
    ('VC', 'VC', 'refit'), ('IBL', 'VC', 'transfer'), ('VB', 'VC', 'transfer'),
)
TARGETS = ('VB', 'VC')
PROBE = dict(scaler='StandardScaler', C=1.0, penalty='l2 (l1_ratio=0 in sklearn 1.8)', class_weight='balanced', solver='newton-cg',
             tol=1e-4, max_iter=1000, fit_intercept=True, decision='predict (argmax), no tuning or offsets')


# ---------------------------------------------------------------- labels

def vis_mapping(tree_rows, regions=REGIONS):
    """Map each Allen acronym to the single requested area among its ancestors (or itself)."""
    ids = {int(r['id']): r['acronym'] for r in tree_rows if r['acronym'] in regions}
    if set(ids.values()) != set(regions):
        raise ValueError('Atlas is missing a requested area')
    mapping = {}
    for row in tree_rows:
        path = [int(v) for v in row['structure_id_path'].strip('/').split('/') if v]
        matches = [ids[v] for v in path if v in ids]
        if len(matches) > 1:
            raise ValueError(f'Nested requested areas for {row["acronym"]}')
        mapping[row['acronym']] = matches[0] if matches else None
    return mapping


def map_label(acronym, mapping):
    if acronym in mapping:
        return mapping[acronym]
    if str(acronym).startswith('VIS'):
        raise ValueError(f'Unknown visual acronym {acronym!r}')
    return None


# ---------------------------------------------------------------- metrics

def confusion(true, pred, labels=REGIONS):
    index = {label: i for i, label in enumerate(labels)}
    if set(true) - set(labels) or set(pred) - set(labels):
        raise ValueError('Label outside the fixed set')
    matrix = np.zeros((len(labels), len(labels)), dtype=np.int64)
    np.add.at(matrix, ([index[v] for v in true], [index[v] for v in pred]), 1)
    return matrix


def animal_confusions(true, pred, animals, order, labels=REGIONS):
    """Per-animal confusion counts, shape (animals, classes, classes)."""
    return np.stack([confusion(true[animals == a], pred[animals == a], labels) for a in order])


def scores(matrices):
    """Metrics for confusion counts of shape (..., k, k); rows are true classes.

    Recall is undefined (NaN) when a class has no test neurons. Precision is NaN
    when a class is never predicted; F1 is then 0 if the class has support
    (sklearn zero_division=0). Balanced accuracy and macro F1 average all six
    classes and are NaN when any class lacks test support.
    """
    m = np.asarray(matrices, dtype=np.float64)
    tp = np.diagonal(m, axis1=-2, axis2=-1)
    support, predicted = m.sum(-1), m.sum(-2)
    with np.errstate(divide='ignore', invalid='ignore'):
        recall = np.where(support > 0, tp / support, np.nan)
        precision = np.where(predicted > 0, tp / predicted, np.nan)
        f1 = np.where(support + predicted > 0, 2 * tp / (support + predicted), np.nan)
    complete = (support > 0).all(-1)
    ba = np.where(complete, np.where(support > 0, recall, 0.0).mean(-1), np.nan)
    macro = np.where(complete, np.where(support + predicted > 0, f1, 0.0).mean(-1), np.nan)
    return dict(balanced_accuracy=ba, macro_f1=macro, recall=recall, precision=precision, f1=f1,
                support=support, predicted=predicted, tp=tp)


def multiplicities(n_animals, draws, seed):
    """Resample animals with replacement: counts per animal for each draw."""
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, n_animals, size=(draws, n_animals))
    return np.stack([np.bincount(row, minlength=n_animals) for row in picks]).astype(np.int64)


def resampled(per_animal, weights):
    """Confusion counts for each draw: weights (draws, animals) @ (animals, k, k)."""
    n, k, _ = per_animal.shape
    return (weights @ per_animal.reshape(n, k * k)).reshape(-1, k, k)


def interval(values):
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if not len(v):
        return np.nan, np.nan, 0
    low, high = np.percentile(v, [2.5, 97.5])
    return float(low), float(high), int(len(v))


# ---------------------------------------------------------------- inputs

def read_tsv(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream, delimiter='\t'))


def entries(root):
    """Resolve E14 and E41 collections and checkpoint parents from the package inventory."""
    from src.artifacts.store import ArtifactStore
    base = root / PACKAGE
    store = ArtifactStore(base / 'artifacts')
    ids = {}
    for row in read_tsv(base / 'inventory.tsv'):
        if row['run_id'] != RUN:
            raise ValueError('Package contains another run')
        key = (int(row['epoch']), row['kind'])
        if key in ids:
            raise ValueError('Duplicate inventory record')
        ids[key] = Path(row['path']).name
    selected = []
    for epoch, (cprefix, pprefix) in EPOCHS.items():
        cid, pid = ids[epoch, 'collections'], ids[epoch, 'checkpoints']
        if not (cid.startswith(cprefix) and pid.startswith(pprefix)):
            raise ValueError(f'E{epoch} IDs differ from the vault record')
        recipe = store.read('collections', cid, verify=False)['recipe']
        ck = store.read('checkpoints', pid, verify=False)['recipe']
        if (recipe['checkpoint_id'] != pid or ck['training']['completed_epochs'] != epoch
                or recipe['representation'] != 'encoder' or recipe['output'] != 'unit_mean'
                or recipe['normalization'] != 'none'):
            raise ValueError(f'E{epoch}: wrong checkpoint parent or representation')
        if epoch == 41 and pid != E41_CHECKPOINT:
            raise ValueError('E41 checkpoint differs from the register')
        selected.append(dict(epoch=epoch, steps=epoch * STEPS_PER_EPOCH, run_id=RUN, collection_id=cid,
                             checkpoint_id=pid, checkpoint_sha256=ck['checkpoint_sha256'],
                             source=str((base / 'artifacts').relative_to(root))))
    return selected


def load(root, entry, d, features):
    from scripts.compare_e10_visual_regions import read_dataset
    from src.artifacts.store import ArtifactStore
    store = ArtifactStore(root / entry['source'])
    recipe = store.read('collections', entry['collection_id'], verify=False)['recipe']
    rows, x, pooling, payloads = read_dataset(store, dict(collection_id=entry['collection_id'], recipe=recipe),
                                              DATASET[d], with_embeddings=features)
    return rows, x, pooling, payloads


def cohort(rows, d, mapping):
    """Positive-rate neurons whose acronym maps to one of the six areas."""
    sessions, animals = {'pretrain': set(), 'eval': set()}, {'pretrain': set(), 'eval': set()}
    idx, labels, raw = [], [], []
    for i, row in enumerate(rows):
        rate = row['firing_rate_hz']
        if row['dataset_id'] != DATASET[d] or not row['subject_uid'] or not np.isfinite(rate) or rate < 0:
            raise ValueError('Invalid dataset, animal or firing rate')
        if row['split'] not in sessions:
            raise ValueError(f'Unknown split {row["split"]!r}')
        sessions[row['split']].add(row['session_id'])
        animals[row['split']].add(row['subject_uid'])
        label = map_label(row['brain_region'], mapping)
        if rate > 0 and label is not None:
            if d != 'IBL' and row['brain_region'] != label:
                raise ValueError(f'{d}: Allen label {row["brain_region"]} is not an area-level acronym')
            idx.append(i)
            labels.append(label)
            raw.append(row['brain_region'])
    if sessions['pretrain'] & sessions['eval'] or animals['pretrain'] & animals['eval']:
        raise ValueError(f'{d}: session or animal leakage between splits')
    if (len(sessions['pretrain']), len(sessions['eval'])) != SESSIONS[d]:
        raise ValueError(f'{d}: unexpected session counts')
    idx = np.asarray(idx, dtype=int)
    return dict(indices=idx, labels=np.asarray(labels), raw=np.asarray(raw),
                animals=np.asarray([rows[i]['subject_uid'] for i in idx]),
                units=np.asarray([rows[i]['unit_uid'] for i in idx]),
                test=np.asarray([rows[i]['split'] == 'eval' for i in idx]))


def identity(rows, c):
    fields = ('unit_uid', 'subject_uid', 'session_id', 'split', 'brain_region', 'firing_rate_hz')
    return [[rows[i][k] for k in fields] for i in c['indices']]


def coverage(d, c):
    out = []
    for split, mask in (('pretrain', ~c['test']), ('eval', c['test'])):
        for label in REGIONS:
            take = mask & (c['labels'] == label)
            out.append(dict(dataset=d, split=split, region=label, neurons=int(take.sum()),
                            animals=len(set(c['animals'][take]))))
    return out


def check_expected(cov):
    for row in cov:
        key = (row['dataset'], row['split'])
        if key in EXPECTED and EXPECTED[key][row['region']] != (row['neurons'], row['animals']):
            raise ValueError(f'Cohort differs from earlier analysis: {row}')


# ---------------------------------------------------------------- fitting

def fit(x, y):
    from scripts.decode_pretrain_eval_cosmos import fit_logreg
    model = fit_logreg(x, y, np.asarray(REGIONS))
    scaler, head = model.named_steps['scaler'], model.named_steps['classifier']
    # sklearn 1.8 deprecates `penalty`; pure L2 is penalty='deprecated' with l1_ratio=0.
    l2 = head.penalty == 'l2' or (head.penalty == 'deprecated' and getattr(head, 'l1_ratio', None) == 0)
    if (scaler.with_mean is not True or scaler.with_std is not True or head.C != 1.0 or not l2
            or head.class_weight != 'balanced' or head.solver != 'newton-cg'
            or head.max_iter != 1000 or head.tol != 1e-4 or head.fit_intercept is not True):
        raise ValueError('Probe settings differ from the default Allen classifier')
    return model


def verify_point(true, pred, matrix):
    """Check confusion counts and, when all six classes are present, sklearn's metrics."""
    from sklearn.metrics import balanced_accuracy_score, f1_score
    if matrix.sum() != len(true) or not np.array_equal(matrix, confusion(true, pred)):
        raise ValueError('Confusion counts do not match saved predictions')
    stats = scores(matrix)
    if not np.isfinite(stats['balanced_accuracy']):
        return
    ba = balanced_accuracy_score(true, pred)
    mf1 = f1_score(true, pred, labels=list(REGIONS), average='macro', zero_division=0)
    if not np.isclose(ba, stats['balanced_accuracy']) or not np.isclose(mf1, stats['macro_f1']):
        raise ValueError('Balanced accuracy or macro F1 mismatch with sklearn')


# ---------------------------------------------------------------- tables

def write_rows(path, rows):
    if not rows:
        raise ValueError(f'No rows for {path}')
    with Path(path).open('w', newline='') as stream:
        # Some tables combine different evidence sources or evaluation cohorts.
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def name(source, target, kind):
    return f'{source}->{target}' + ('' if kind == 'transfer' else f' ({kind})')


def summarize(results, boots, draws, seed):
    """Point estimates, bootstrap intervals and paired differences.

    results[(epoch, source, target)] = dict(matrix, per_animal, train/test counts...)
    boots[target] = (animal order, multiplicities)
    """
    cond_rows, region_rows, diff_rows, matrix_rows = [], [], [], []
    draws_cache = {}
    for (epoch, source, target, kind), r in sorted(results.items()):
        point = scores(r['matrix'])
        sample = scores(resampled(r['per_animal'], boots[target][1]))
        draws_cache[epoch, source, target] = sample
        lo, hi, n = interval(sample['balanced_accuracy'])
        flo, fhi, fn = interval(sample['macro_f1'])
        cond_rows.append(dict(epoch=epoch, steps=epoch * STEPS_PER_EPOCH, condition=name(source, target, kind),
                              source=source, target=target, kind=kind,
                              train_neurons=r['train_neurons'], train_animals=r['train_animals'],
                              test_neurons=r['test_neurons'], test_animals=r['test_animals'],
                              balanced_accuracy=float(point['balanced_accuracy']), ba_ci_low=lo, ba_ci_high=hi,
                              macro_f1=float(point['macro_f1']), f1_ci_low=flo, f1_ci_high=fhi,
                              effective_draws_ba=n, effective_draws_f1=fn, draws=draws, seed=seed,
                              iterations=r['iterations'], chance=1 / len(REGIONS)))
        for i, region in enumerate(REGIONS):
            row = dict(epoch=epoch, condition=name(source, target, kind), source=source, target=target, kind=kind,
                       region=region, train_neurons=r['train_support'][region][0],
                       train_animals=r['train_support'][region][1], test_neurons=int(point['support'][i]),
                       test_animals=r['test_support'][region], predicted=int(point['predicted'][i]),
                       correct=int(point['tp'][i]))
            for metric in ('recall', 'precision', 'f1'):
                lo, hi, n = interval(sample[metric][:, i])
                row.update({metric: float(point[metric][i]), f'{metric}_ci_low': lo, f'{metric}_ci_high': hi,
                            f'{metric}_effective_draws': n})
            region_rows.append(row)
            for j, predicted in enumerate(REGIONS):
                matrix_rows.append(dict(epoch=epoch, condition=name(source, target, kind), source=source,
                                        target=target, true=region, predicted=predicted,
                                        count=int(r['matrix'][i, j])))

    def diff(kind, target, a, b, label_a, label_b, extra):
        pa, pb = scores(results[a]['matrix']), scores(results[b]['matrix'])
        sa, sb = draws_cache[a[:3]], draws_cache[b[:3]]
        metrics = [('balanced_accuracy', None), ('macro_f1', None)] + [(f'recall', i) for i in range(len(REGIONS))]
        for metric, i in metrics:
            point = (pa[metric] - pb[metric]) if i is None else (pa[metric][i] - pb[metric][i])
            values = (sa[metric] - sb[metric]) if i is None else (sa[metric][:, i] - sb[metric][:, i])
            lo, hi, n = interval(values)
            finite = values[np.isfinite(values)]
            diff_rows.append(dict(comparison=kind, target=target, a=label_a, b=label_b, **extra,
                                  metric=metric if i is None else f'recall_{REGIONS[i]}',
                                  difference=float(point), ci_low=lo, ci_high=hi, effective_draws=n,
                                  share_draws_above_zero=float((finite > 0).mean()) if n else np.nan))

    keys = {k[:3]: k for k in results}
    for epoch in EPOCHS:
        for target in ('VB', 'VC'):
            refit = keys[epoch, target, target]
            for source in ('IBL', 'VC' if target == 'VB' else 'VB'):
                diff('transfer_minus_refit', target, keys[epoch, source, target], refit,
                     name(source, target, 'transfer'), name(target, target, 'refit'), dict(epoch=str(epoch)))
            other = 'VC' if target == 'VB' else 'VB'
            diff('ibl_minus_allen_source', target, keys[epoch, 'IBL', target], keys[epoch, other, target],
                 name('IBL', target, 'transfer'), name(other, target, 'transfer'), dict(epoch=str(epoch)))
    for (_, source, target), key in sorted((k, v) for k, v in keys.items() if k[0] == 41):
        early = keys[14, source, target]
        diff('e41_minus_e14', target, key, early, f'{name(source, target, key[3])} E41',
             f'{name(source, target, key[3])} E14', dict(epoch='41-14'))
    # Change in the transfer gap between checkpoints (difference in differences).
    for target in ('VB', 'VC'):
        for source in ('IBL', 'VC' if target == 'VB' else 'VB'):
            pts, smp = [], []
            for epoch in (41, 14):
                t, f = keys[epoch, source, target], keys[epoch, target, target]
                pts.append(scores(results[t]['matrix'])['balanced_accuracy'] - scores(results[f]['matrix'])['balanced_accuracy'])
                smp.append(draws_cache[t[:3]]['balanced_accuracy'] - draws_cache[f[:3]]['balanced_accuracy'])
            values = smp[0] - smp[1]
            lo, hi, n = interval(values)
            finite = values[np.isfinite(values)]
            diff_rows.append(dict(comparison='gap_change_e41_minus_e14', target=target,
                                  a=f'{name(source, target, "transfer")} minus refit, E41',
                                  b=f'{name(source, target, "transfer")} minus refit, E14', epoch='41-14',
                                  metric='balanced_accuracy', difference=float(pts[0] - pts[1]),
                                  ci_low=lo, ci_high=hi, effective_draws=n,
                                  share_draws_above_zero=float((finite > 0).mean()) if n else np.nan))
    return cond_rows, region_rows, diff_rows, matrix_rows


# ---------------------------------------------------------------- main

def main():
    from src.artifacts.store import ArtifactStore, digest, file_digest, implementation_stamp, write_json
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('store', 'tree', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--draws', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=20261221)
    args = parser.parse_args()
    root = args.store.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    import unittest
    suite = unittest.defaultTestLoader.loadTestsFromNames(
        ['tests.test_transfer_inductive_vis_regions', 'tests.test_cosmos_logreg'])
    with (args.output / 'tests.log').open('w') as log:
        outcome = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    if not outcome.wasSuccessful():
        raise SystemExit('Unit tests failed; see tests.log')
    with args.tree.open() as stream:
        mapping = vis_mapping(list(csv.DictReader(stream)))
    selected = entries(root)
    print('ENTRIES', json.dumps(selected), flush=True)

    # Cohorts must be identical at both checkpoints (units, splits, labels, rates).
    cohorts, cov, label_rows, identities = {}, [], [], {}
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
        c = cohorts[d]
        missing = [(s, r) for s, m in (('pretrain', ~c['test']), ('eval', c['test']))
                   for r in REGIONS if not (m & (c['labels'] == r)).any()]
        if any(s == 'pretrain' for s, _ in missing):
            raise ValueError(f'{d}: a training split lacks an area {missing}')
        if missing and d in TARGETS:
            raise ValueError(f'{d}: held-out target lacks an area {missing}')
        cov.extend(coverage(d, c))
        for raw in sorted(set(c['raw'])):
            take = c['raw'] == raw
            for split, m in (('pretrain', ~c['test']), ('eval', c['test'])):
                if (take & m).any():
                    label_rows.append(dict(dataset=d, split=split, original_label=raw,
                                           area=c['labels'][take][0], neurons=int((take & m).sum()),
                                           animals=len(set(c['animals'][take & m]))))
        print(d, len(c['indices']), 'neurons;', int((~c['test']).sum()), 'pretrain', int(c['test'].sum()), 'eval',
              flush=True)
    check_expected(cov)
    for a in DATASET:
        for b in DATASET:
            if a != b and set(cohorts[a]['animals']) & set(cohorts[b]['animals']):
                raise ValueError(f'Animal IDs shared between {a} and {b}')

    # One bootstrap plan per target, shared by every condition and checkpoint scored on it.
    boots = {}
    for i, target in enumerate(TARGETS):
        order = np.asarray(sorted(set(cohorts[target]['animals'][cohorts[target]['test']])))
        boots[target] = (order, multiplicities(len(order), args.draws, args.seed + i))

    recipe = dict(operation='joint_inductive_vis_region_transfer_v1', entries=selected, regions=REGIONS,
                  conditions=CONDITIONS, probe=PROBE, atlas_sha256=file_digest(args.tree), cohort_identity=identities,
                  cohort='Positive-rate neurons; original Allen acronym mapped to one of six areas by structure-tree '
                         'ancestry; no minimum-support filter; source fit on pretraining animals only; '
                         'scored on held-out target animals.',
                  bootstrap=dict(unit='held-out target animal with all its neurons', draws=args.draws,
                                 seed=args.seed, seeds={t: args.seed + i for i, t in enumerate(TARGETS)},
                                 interval='percentile 2.5-97.5 over draws where the statistic is defined',
                                 conditional_on='fitted source probes; source-animal and encoder-seed variability '
                                                'not estimated'),
                  script_sha256=file_digest(Path(__file__)), implementation=implementation_stamp())
    write_json(args.output / 'resolved.json', recipe)
    store = ArtifactStore(root)
    parents = [dict(kind='collections', id=e['collection_id']) for e in selected]
    with store.build('analyses', recipe, 'Six-area region transfer in joint NuCLR E14/E41',
                     parents=parents) as (stage, aid):
        if stage is not None:
            results, heads, preds = {}, {}, {}
            for entry in selected:
                epoch = entry['epoch']
                features = {}
                for d in DATASET:
                    rows, x, _, _ = load(root, entry, d, True)
                    c = cohorts[d]
                    if digest(identity(rows, c)) != identities[d]['cohort'] or x.shape[1] != 256:
                        raise ValueError(f'{d} E{epoch}: rows and features are not paired with the cohort')
                    features[d] = np.asarray(x[c['indices']], dtype=np.float64)
                models = {}
                for d in DATASET:
                    c = cohorts[d]
                    models[d] = fit(features[d][~c['test']], c['labels'][~c['test']])
                    sc, hd = models[d].named_steps['scaler'], models[d].named_steps['classifier']
                    heads.update({f'E{epoch}_{d}_{k}': v for k, v in dict(
                        scaler_mean=sc.mean_, scaler_scale=sc.scale_, coef=hd.coef_, intercept=hd.intercept_,
                        classes=hd.classes_.astype(str)).items()})
                    print(f'E{epoch} fit {d}: {int((~c["test"]).sum())} neurons, {int(hd.n_iter_.max())} iterations',
                          flush=True)
                for source, target, kind in CONDITIONS:
                    s, t = cohorts[source], cohorts[target]
                    pred = models[source].predict(features[target][t['test']])
                    true, animals = t['labels'][t['test']], t['animals'][t['test']]
                    matrix = confusion(true, pred)
                    verify_point(true, pred, matrix)
                    per_animal = animal_confusions(true, pred, animals, boots[target][0])
                    if not np.array_equal(per_animal.sum(0), matrix):
                        raise ValueError('Per-animal counts do not sum to the confusion matrix')
                    train = ~s['test']
                    results[epoch, source, target, kind] = dict(
                        matrix=matrix, per_animal=per_animal, iterations=int(
                            models[source].named_steps['classifier'].n_iter_.max()),
                        train_neurons=int(train.sum()), train_animals=len(set(s['animals'][train])),
                        test_neurons=int(len(true)), test_animals=len(set(animals)),
                        train_support={r: (int((train & (s['labels'] == r)).sum()),
                                           len(set(s['animals'][train & (s['labels'] == r)]))) for r in REGIONS},
                        test_support={r: len(set(animals[true == r])) for r in REGIONS})
                    preds[f'E{epoch}_{source}_to_{target}'] = pred.astype(str)
                    print(f'E{epoch} {name(source, target, kind)}: BA {scores(matrix)["balanced_accuracy"]:.4f}',
                          flush=True)
            for d in DATASET:
                c = cohorts[d]
                preds[f'{d}_units'] = c['units'][c['test']].astype(str)
                preds[f'{d}_animals'] = c['animals'][c['test']].astype(str)
                preds[f'{d}_labels'] = c['labels'][c['test']].astype(str)
            cond_rows, region_rows, diff_rows, matrix_rows = summarize(results, boots, args.draws, args.seed)
            write_rows(stage / 'conditions.csv', cond_rows)
            write_rows(stage / 'per_region.csv', region_rows)
            write_rows(stage / 'differences.csv', diff_rows)
            write_rows(stage / 'confusion.csv', matrix_rows)
            write_rows(stage / 'coverage.csv', cov)
            write_rows(stage / 'label_mapping.csv', label_rows)
            np.savez_compressed(stage / 'heads.npz', **heads)
            np.savez_compressed(stage / 'predictions.npz', **preds)
            np.savez_compressed(stage / 'bootstrap.npz', **{f'{t}_animals': o.astype(str) for t, (o, _) in boots.items()},
                                **{f'{t}_multiplicities': w for t, (_, w) in boots.items()})
            write_json(stage / 'index.json', dict(conditions='conditions.csv', per_region='per_region.csv',
                                                  differences='differences.csv', confusion='confusion.csv',
                                                  coverage='coverage.csv', label_mapping='label_mapping.csv',
                                                  heads='heads.npz', predictions='predictions.npz',
                                                  bootstrap='bootstrap.npz'))
    store.read('analyses', aid, verify=True)
    folder = store.path('analyses', aid)
    for item in sorted(folder.iterdir()):
        if item.is_file() and item.suffix in ('.csv', '.json', '.npz'):
            (args.output / item.name).write_bytes(item.read_bytes())
    write_json(args.output / 'eden-result.json', dict(artifactId=aid, resolvedConfig='output/resolved.json'))
    print('Published', aid, flush=True)


if __name__ == '__main__':
    main()
