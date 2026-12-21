"""Fresh replication of the joint VB -> VC SST/VIP transfer (slide 36) at E41 and E14.

Re-derives everything from the raw joint gy8rikh7 unit-mean embeddings and the saved
cohort labels, using the matched December 16-17 protocol (commit 6c7ed98, Job 87a660a5;
transfer at commit 95b2b565, Job 91d882a6):

* VB: binary SST vs VIP on all VB training cells (592 SST, 24 VIP), the saved three
  animal folds. VC control: binary SST vs VIP on the 71 VC training labels (64 SST,
  7 VIP), the saved two animal folds and the archived full-label subset order.
* Probe: training-only StandardScaler, class-balanced L2 logistic regression (newton-cg,
  tol 1e-4, iteration limit 1000). Arms: original (C = 1, cutoff 0), C only, threshold
  only, tuned (C and cutoff), selected by pooled out-of-fold macro F1 with smaller C on
  ties. A cell is VIP when its raw margin exceeds the negative of the VIP offset.
* Evaluation: the 27 held-out VC SST/VIP cells (PV excluded). The VB probe is frozen with
  its own scaler. Also scored on the held-out VB cells.

Every fresh fit is compared with the saved heads, predictions, margins and metrics where
they exist (E41 transfer table, E14/E41 VB heads). Differences are reported, not hidden.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import warnings

for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_var] = '1'

import numpy as np

BASE = 'a621fdf7914c9b0073cc7c5f7a83a09410f5d2e394532c83d9f381d939d4664f'
ALLEN = '14a6a53eb5156d34f4388663a1745a67b20f22aca3fe6bc3244816655a8b9309'
MACRO = 'e3848603d315ca05e49069cad2a8a89c6b86b5dd802ad50b36d4187c598491fc'
SUBSETS = '27809ef61e0b8ddd68d2e34ca3e0c4ee8fb5b067240f42020aa65b257bf8f47c'
GEOMETRY = 'e54c3f52e8024a4a9d9476a3873d2ca974f356823225920e99784b583d7f51ff'
RUN, EPOCHS = 'gy8rikh7', (41, 14)
GRID = [10. ** i for i in range(-6, 4)]
OPTIONS = dict(class_weight='balanced', fit_intercept=True, solver='newton-cg', max_iter=1000, tol=1e-4)
METHODS = ('original', 'C_only', 'threshold_only', 'tuned')
DATASET = {'VB': 'allen_visual_behavior', 'VC': 'allen_visual_coding'}
SEED = 20261225


# ---------------------------------------------------------------- features and cohorts

def read_means(store, entry, dataset):
    """Check ordered session metadata alongside the original unit-mean features."""
    import h5py
    from src.artifacts.store import file_digest
    cid = entry['collection_id']
    info = store.read('collections', cid, verify=False)
    if info['recipe']['checkpoint_id'] != entry['checkpoint_id']:
        raise ValueError('Unexpected checkpoint')
    folder = store.path('collections', cid)
    if file_digest(folder / 'index.json') != info['files']['index.json']:
        raise ValueError('Collection index changed')
    arrays, identity = [], []
    for row in json.loads((folder / 'index.json').read_text())['sessions']:
        if row['dataset_id'] != DATASET[dataset]:
            continue
        shard = row['shard']
        for name in ('embeddings.h5', 'units.json', 'windows.json'):
            if file_digest(folder / shard / name) != info['files'][f'{shard}/{name}']:
                raise ValueError('Collection payload changed')
        with h5py.File(folder / shard / 'embeddings.h5', 'r') as handle:
            x, n = handle['unit_mean'][:], handle['observation_count'][:]
        if x.shape != (row['units'], 256) or not np.isfinite(x).all() or not (n == row['windows']).all():
            raise ValueError('Incomplete embeddings')
        arrays.append(x)
        identity.append((row['session_id'], row['split'], row['units'], row['windows'],
                         info['files'][f'{shard}/units.json'], info['files'][f'{shard}/windows.json']))
    return np.concatenate(arrays), identity


def check_folds(y, groups, folds, held_out):
    if len(y) != len(folds) or set(folds) not in ({0, 1}, {0, 1, 2}):
        raise ValueError('Invalid CV assignments')
    if set(groups) & set(held_out):
        raise ValueError('Evaluation animal in training')
    for f in np.unique(folds):
        v = folds == f
        if set(groups[v]) & set(groups[~v]) or set(y[v]) != set(y):
            raise ValueError('Animal leakage or missing class in a fold')


# ---------------------------------------------------------------- Dec 16 probe (6c7ed98)

def fit(z, y, c):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        model = LogisticRegression(C=c, **OPTIONS).fit(z, y)
    if model.n_iter_.max() >= OPTIONS['max_iter']:
        raise ValueError('Iteration limit')
    return model


def logits(z, coef, intercept):
    values = z @ coef.T + intercept
    return np.column_stack((np.zeros(len(z)), values.ravel())) if values.shape[1] == 1 else values


def train(x, y, folds):
    """Select C and the binary cutoff on pooled out-of-fold macro F1; refit on all rows."""
    from sklearn.preprocessing import StandardScaler
    from scripts.tune_transfer_inductive_vis_regions import choice, tune
    k = int(y.max()) + 1
    oof = np.full((len(GRID), len(y), k), np.nan)
    for f in np.unique(folds):
        v = folds == f
        scaler = StandardScaler().fit(x[~v])
        zt, zv = scaler.transform(x[~v]), scaler.transform(x[v])
        for j, c in enumerate(GRID):
            h = fit(zt, y[~v], c)
            oof[j, v] = logits(zv, h.coef_, h.intercept_)
    if not np.isfinite(oof).all():
        raise ValueError('Missing validation scores')
    shifts, raw, adjusted = map(np.array, zip(*(tune(a, y) for a in oof)))
    d = GRID.index(1.)
    plan = {'original': (d, False), 'C_only': (choice(raw), False),
            'threshold_only': (d, True), 'tuned': (choice(adjusted), True)}
    scaler = StandardScaler().fit(x)
    z = scaler.transform(x)
    fits = {j: fit(z, y, GRID[j]) for j in sorted({p[0] for p in plan.values()})}
    heads = {}
    for method, (j, adjust) in plan.items():
        h = fits[j]
        heads[method] = dict(mean=scaler.mean_, scale=scaler.scale_, coef=h.coef_, intercept=h.intercept_,
                             C=GRID[j], offsets=shifts[j] if adjust else np.zeros(k),
                             validation_f1=(adjusted if adjust else raw)[j], iterations=int(h.n_iter_.max()))
    grid = dict(C=np.array(GRID), raw=raw, adjusted=adjusted, offsets=shifts, oof=oof)
    return heads, grid


def margin(h, x):
    z = (x - h['mean']) / h['scale']
    s = logits(z, np.atleast_2d(h['coef']), np.atleast_1d(h['intercept'])) + h['offsets']
    return s[:, 1] - s[:, 0]


# ---------------------------------------------------------------- metrics

def binary_counts(truth, pred):
    m = np.zeros((2, 2), dtype=np.int64)
    np.add.at(m, (truth, pred), 1)
    return m


def weighted_auc(truth, score, weights):
    """AUROC with per-cell weights (draws, cells); ties count one half."""
    pos, neg = truth == 1, truth == 0
    cmp = (score[pos][:, None] > score[neg][None, :]) + .5 * (score[pos][:, None] == score[neg][None, :])
    wp, wn = weights[:, pos], weights[:, neg]
    num = np.einsum('dp,pn,dn->d', wp, cmp, wn)
    den = wp.sum(1) * wn.sum(1)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, num / den, np.nan)


def main():
    from scripts.transfer_inductive_vis_regions import REGIONS, interval, multiplicities, scores, write_rows
    from sklearn.metrics import f1_score, roc_auc_score, balanced_accuracy_score
    from src.artifacts.store import ArtifactStore, digest, file_digest, implementation_stamp, write_json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--draws', type=int, default=10000)
    args = parser.parse_args()
    root = args.store.resolve()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    import unittest
    suite = unittest.defaultTestLoader.loadTestsFromNames(['tests.test_replicate_sst_vip_transfer',
                                                           'tests.test_tune_transfer_inductive_vis_regions'])
    with (out / 'tests.log').open('w') as log:
        if not unittest.TextTestRunner(stream=log, verbosity=2).run(suite).wasSuccessful():
            raise SystemExit('Unit tests failed; see tests.log')

    store = ArtifactStore(root)
    base = store.read('analyses', BASE, verify=True)
    macro_rec = store.read('analyses', MACRO, verify=True)
    subsets = store.read('analyses', SUBSETS, verify=True)
    allen = store.read('analyses', ALLEN, verify=False)
    store.read('analyses', GEOMETRY, verify=True)
    pre = macro_rec['recipe']
    if (pre['grid'] != GRID or pre['classifier'] != OPTIONS or pre['parent'] != BASE
            or pre['folds_source'] != ALLEN or 'StandardScaler' not in pre['scaler']
            or pre['entries'] != base['recipe']['entries'] or set(base['recipe']['allen_areas']) != set(REGIONS)):
        raise ValueError('Saved macro analysis used a different grid, classifier or parent')
    bpath, mpath = store.path('analyses', BASE), store.path('analyses', MACRO)
    gpath, spath = store.path('analyses', GEOMETRY), store.path('analyses', SUBSETS)
    entries = {e['epoch']: e for e in base['recipe']['entries'] if e['model'] == 'joint10' and e['epoch'] in EPOCHS}
    if entries[41] != subsets['recipe']['entry'] or any(entries[e]['run_id'] != RUN for e in EPOCHS):
        raise ValueError('Unexpected joint checkpoints')
    cohorts = {d: dict(np.load(bpath / f'{d}_cell_type.npz')) for d in DATASET}
    vb, vc = cohorts['VB'], cohorts['VC']

    def allen_rows(name):
        path = store.path('analyses', ALLEN) / 'cohorts' / name
        if file_digest(path) != allen['files']['cohorts/' + name]:
            raise ValueError('Original cohort file changed')
        with path.open(newline='') as fh:
            return list(csv.DictReader(fh))

    neurons = allen_rows('neurons.csv')
    for d, data in cohorts.items():
        key = digest([data[k].tolist() for k in ('units', 'labels', 'animals', 'test')])
        if key != pre['folds'][d + '_cell_type']['cohort']:
            raise ValueError('Changed cohort or unit order')
        records = [r for r in neurons if r['dataset'] == d and r['task'] == 'cell_type']
        reference = [(r['unit_uid'], r['label'], r['animal'], r['split']) for r in records]
        actual = list(zip(data['units'], data['labels'], data['animals'], np.where(data['test'], 'eval', 'pretrain')))
        if sorted(reference) != sorted(actual) or not {r['region'] for r in records} <= set(REGIONS):
            raise ValueError('Unexpected label, area, animal or split')

    # VB: binary SST/VIP, all training cells, saved three folds (cross-checked with the six-area study).
    vb_train = ~vb['test']
    vb_y = (vb['labels'][vb_train] == 'Vip').astype(int)
    vb_folds = np.load(mpath / 'VB_cell_type_folds.npy')
    saved = {(r['unit_uid'], r['label'], r['animal']): int(r['fold']) for r in allen_rows('VB_tuning_folds.csv')}
    keys = list(zip(vb['units'][vb_train], vb['labels'][vb_train], vb['animals'][vb_train]))
    if set(keys) != set(saved) or [saved[k] for k in keys] != vb_folds.tolist():
        raise ValueError('VB folds differ from the six-area study')
    np.testing.assert_array_equal(np.bincount(vb_y), [592, 24])
    check_folds(vb_y, vb['animals'][vb_train], vb_folds, vb['animals'][vb['test']])
    if len(set(vb_folds)) != 3:
        raise ValueError('VB should have three folds')

    # VC: binary control on the 71 SST/VIP training labels, two folds, archived full-label order.
    keep = np.isin(vc['labels'], ('Sst', 'Vip'))
    itrain, query = ~vc['test'] & keep, vc['test'] & keep
    vc_y_all = (vc['labels'][itrain] == 'Vip').astype(int)
    truth = (vc['labels'][query] == 'Vip').astype(int)
    np.testing.assert_array_equal(np.bincount(vc_y_all), [64, 7])
    np.testing.assert_array_equal(np.bincount(truth), [18, 9])
    vc_folds_all = np.load(mpath / 'VC_cell_type_folds.npy')[keep[~vc['test']]]
    archive = dict(np.load(spath / 'fits.npz'))
    for field, value in [('training_folds', vc_folds_all), ('training_labels', vc_y_all),
                         ('training_units', vc['units'][itrain]), ('evaluation_units', vc['units'][query]),
                         ('truth', truth), ('training_animals', vc['animals'][itrain])]:
        np.testing.assert_array_equal(value, archive[field])
    full, = [r for r in json.loads((spath / 'draws.json').read_text()) if r['n'] == 71]
    idx = np.array(full['indices'])
    if sorted(idx.tolist()) != list(range(71)) or digest(vc['units'][itrain][idx].tolist()) != full['units_hash']:
        raise ValueError('Full-label VC subset changed')
    vc_y, vc_folds = vc_y_all[idx], vc_folds_all[idx]
    check_folds(vc_y, vc['animals'][itrain][idx], vc_folds, vc['animals'][vc['test']])
    if len(set(vc_folds)) != 2:
        raise ValueError('VC should have two folds')
    if set(vb['animals'][vb_train]) & set(vc['animals'][query]) or set(vb['animals']) & set(vc['animals']):
        raise ValueError('Animals shared between VB and VC')
    eval_animals = vc['animals'][query]
    order = np.asarray(sorted(set(eval_animals)))
    weights_animal = multiplicities(len(order), args.draws, SEED)
    cell_weights = weights_animal[:, np.searchsorted(order, eval_animals)]
    print('Cohort verified: VB train 592/24 in 3 folds; VC train 64/7 in 2 folds; VC eval 18/9 from',
          len(order), 'animals', flush=True)

    with (gpath / 'binary.csv').open(newline='') as fh:
        saved_binary = list(csv.DictReader(fh))
    with np.load(gpath / 'binary_scores.npz') as z:
        saved_margins, saved_truth = z['margins'], z['truth']
    np.testing.assert_array_equal(saved_truth, truth)
    if not (saved_binary[0]['source'] == 'VB' and saved_binary[1]['source'] == 'VB'
            and saved_binary[-1]['vc_labels'] == '71' and saved_binary[-2]['vc_labels'] == '71'):
        raise ValueError('Unexpected saved binary record order')
    with np.load(gpath / 'binary_heads.npz') as z:
        saved_rows = {(saved_binary[i]['source'], 41, saved_binary[i]['method']):
                      (saved_binary[i], saved_margins[i], {k: z[k][i] for k in z.files}) for i in (0, 1, -2, -1)}
    with np.load(gpath / 'projections.npz') as z:
        np.testing.assert_array_equal(z['VC_truth'], truth)
        projection = {e: z[f'VC_{RUN}_{e}_transfer'] for e in EPOCHS}

    recipe = dict(operation='fresh_sst_vip_vb_to_vc_replication_v1', parents=[BASE, ALLEN, MACRO, SUBSETS, GEOMETRY],
                  entries=[entries[e] for e in EPOCHS], grid=GRID, classifier=OPTIONS, methods=METHODS,
                  selection='pooled out-of-fold macro F1; smaller C on ties; one binary cutoff sweep',
                  features='raw unit_mean from each collection embeddings.h5 (read_means logic of 14fa7dc)',
                  evaluation='27 held-out VC SST/VIP cells; VB frozen with its own scaler; VC 71-label control',
                  bootstrap=dict(unit='held-out VC animal with its SST/VIP cells', draws=args.draws, seed=SEED),
                  script_sha256=file_digest(Path(__file__)), implementation=implementation_stamp())
    write_json(out / 'resolved.json', recipe)
    parents = [dict(kind='analyses', id=i) for i in (BASE, ALLEN, MACRO, SUBSETS, GEOMETRY)]
    parents += [dict(kind='collections', id=entries[e]['collection_id']) for e in EPOCHS]
    from threadpoolctl import threadpool_limits
    with store.build('analyses', recipe, 'Fresh SST/VIP VB-to-VC transfer replication, E41/E14',
                     parents=parents) as (stage, aid):
        if stage is not None:
            metrics, compare, heads_out, margins_out, samples = [], [], {}, {}, {}
            training = []
            for source, mask, order_idx, folds in [('VB', vb_train, np.arange(len(vb_y)), vb_folds),
                                                    ('VC', itrain, idx, vc_folds)]:
                data = cohorts[source]
                for i, fold in zip(np.flatnonzero(mask)[order_idx], folds):
                    training.append(dict(source=source, unit=data['units'][i], animal=data['animals'][i],
                                         label=data['labels'][i], fold=fold))
            write_rows(stage / 'training.csv', training)
            identities = {}
            for epoch in EPOCHS:
                e = entries[epoch]
                src = ArtifactStore(root / e['source'])
                x = {}
                for d in DATASET:
                    features, identity = read_means(src, e, d)
                    if identities.setdefault(d, identity) != identity:
                        raise ValueError('Unit order or windows changed across checkpoints')
                    x[d] = features[cohorts[d]['indices']].astype(float)
                with threadpool_limits(limits=1):
                    fitted = {'VB': train(x['VB'][vb_train], vb_y, vb_folds),
                              'VC': train(x['VC'][itrain][idx], vc_y, vc_folds)}
                for source, (heads, grid) in fitted.items():
                    for k, v in grid.items():
                        heads_out[f'E{epoch}_{source}_grid_{k}'] = v
                    for method, h in heads.items():
                        for k, v in h.items():
                            heads_out[f'E{epoch}_{source}_{method}_{k}'] = np.asarray(v)
                        mg = margin(h, x['VC'][query])
                        pred = (mg > 0).astype(int)
                        m = binary_counts(truth, pred)
                        s = scores(m)
                        if not np.isclose(s['macro_f1'], f1_score(truth, pred, average='macro')):
                            raise ValueError('Macro F1 mismatch')
                        if not np.isclose(s['balanced_accuracy'], balanced_accuracy_score(truth, pred)):
                            raise ValueError('Balanced accuracy mismatch')
                        auc = roc_auc_score(truth, mg)
                        margins_out[f'E{epoch}_{source}_{method}'] = mg
                        row = dict(epoch=epoch, steps=e['steps'], source=source, method=method,
                                   fit_labels=f'{592 + 24} VB' if source == 'VB' else '71 VC',
                                   C=h['C'], vip_offset=float(h['offsets'][1]), raw_cutoff=-float(h['offsets'][1]),
                                   validation_macro_f1=float(h['validation_f1']),
                                   sst_correct=int(m[0, 0]), sst_total=18, vip_correct=int(m[1, 1]), vip_total=9,
                                   predicted_vip=int(m[:, 1].sum()), macro_f1=float(s['macro_f1']),
                                   balanced_accuracy=float(s['balanced_accuracy']), auroc=float(auc))
                        per_animal = np.stack([binary_counts(truth[eval_animals == a], pred[eval_animals == a])
                                               for a in order])
                        draws = scores((weights_animal @ per_animal.reshape(len(order), 4)).reshape(-1, 2, 2))
                        dauc = weighted_auc(truth, mg, cell_weights)
                        samples[epoch, source, method] = dict(macro_f1=draws['macro_f1'],
                                                              balanced_accuracy=draws['balanced_accuracy'], auroc=dauc)
                        for name, v in samples[epoch, source, method].items():
                            lo, hi, n = interval(v)
                            row.update({f'{name}_ci_low': lo, f'{name}_ci_high': hi, f'{name}_effective_draws': n})
                        if source == 'VB':
                            vpred = (margin(h, x['VB'][vb['test']]) > 0).astype(int)
                            vtruth = (vb['labels'][vb['test']] == 'Vip').astype(int)
                            row.update(vb_heldout_macro_f1=float(f1_score(vtruth, vpred, average='macro')),
                                       vb_heldout_vip_correct=f'{int(((vtruth == 1) & (vpred == 1)).sum())}/{int(vtruth.sum())}')
                            saved_head = mpath / f'VB_cell_type_{RUN}_E{epoch}' / f'{method}.npz'
                            with np.load(saved_head) as sh:
                                ref = {k: sh[k] for k in sh.files}
                            saved_pred = np.load(mpath / f'VB_cell_type_{RUN}_E{epoch}' / f'{method}_pred.npy')
                            projected = margin(ref, x['VC'][query])
                            if method == 'tuned':
                                np.testing.assert_allclose(projected, projection[epoch], atol=1e-10, rtol=1e-10)
                            compare.append(dict(
                                epoch=epoch, source='VB', method=method, evidence=f'{MACRO[:8]} saved head',
                                C_saved=float(ref['C']), C_fresh=h['C'],
                                offset_saved=float(ref['offsets'][1]), offset_fresh=float(h['offsets'][1]),
                                scaler_max_abs_diff=float(max(np.abs(ref['mean'] - h['mean']).max(),
                                                              np.abs(ref['scale'] - h['scale']).max())),
                                coef_max_abs_diff=float(np.abs(ref['coef'] - h['coef']).max()),
                                intercept_abs_diff=float(np.abs(ref['intercept'] - h['intercept']).max()),
                                validation_f1_saved=float(ref['validation_f1']), validation_f1_fresh=float(h['validation_f1']),
                                margin_max_abs_diff=float(np.abs(projected - mg).max()),
                                vc_calls_identical=bool(np.array_equal(projected > 0, mg > 0)),
                                vb_heldout_calls_identical=bool(np.array_equal(saved_pred, vpred)),
                                vb_heldout_calls_differing=int((saved_pred != vpred).sum())))
                        key = (source, epoch, method)
                        if key in saved_rows:
                            ref_row, ref_margin, saved_fit = saved_rows[key]
                            np.testing.assert_allclose(margin(saved_fit, x['VC'][query]), ref_margin, atol=1e-10, rtol=1e-10)
                            compare.append(dict(
                                epoch=epoch, source=source, method=method, evidence=f'{GEOMETRY[:8]} binary.csv/scores',
                                C_saved=float(ref_row['C']), C_fresh=h['C'],
                                offset_saved=float(saved_fit['offsets'][1]), offset_fresh=float(h['offsets'][1]),
                                scaler_max_abs_diff=float(max(np.abs(saved_fit[k] - h[k]).max() for k in ('mean', 'scale'))),
                                coef_max_abs_diff=float(np.abs(saved_fit['coef'] - h['coef']).max()),
                                intercept_abs_diff=float(np.abs(saved_fit['intercept'] - h['intercept']).max()),
                                validation_f1_saved=float(ref_row['cv']), validation_f1_fresh=float(h['validation_f1']),
                                sst_correct_saved=int(ref_row['sst_correct']), sst_correct_fresh=int(m[0, 0]),
                                vip_correct_saved=int(ref_row['vip_correct']), vip_correct_fresh=int(m[1, 1]),
                                macro_f1_saved=float(ref_row['macro_f1']), macro_f1_fresh=float(s['macro_f1']),
                                auroc_saved=float(ref_row['auc']), auroc_fresh=float(auc),
                                margin_max_abs_diff=float(np.abs(ref_margin - mg).max()),
                                vc_calls_identical=bool(np.array_equal(ref_margin > 0, mg > 0))))
                        metrics.append(row)
                        print(f"E{epoch} {source} {method}: C={h['C']:g} SST {m[0, 0]}/18 VIP {m[1, 1]}/9 "
                              f"F1 {s['macro_f1']:.4f} AUROC {auc:.3f}", flush=True)
            diffs = []

            def add(name, a, b):
                pa = next(r for r in metrics if (r['epoch'], r['source'], r['method']) == a)
                pb = next(r for r in metrics if (r['epoch'], r['source'], r['method']) == b)
                for m_ in ('macro_f1', 'balanced_accuracy', 'auroc'):
                    v = samples[a][m_] - samples[b][m_]
                    lo, hi, n = interval(v)
                    diffs.append(dict(comparison=name, a='E{} {} {}'.format(*a), b='E{} {} {}'.format(*b), metric=m_,
                                      difference=pa[m_] - pb[m_], ci_low=lo, ci_high=hi, effective_draws=n))
            for epoch in EPOCHS:
                for source in ('VB', 'VC'):
                    for method in METHODS[1:]:
                        add(f'{method}_minus_original', (epoch, source, method), (epoch, source, 'original'))
                for method in METHODS:
                    add('vb_minus_vc', (epoch, 'VB', method), (epoch, 'VC', method))
            for source in ('VB', 'VC'):
                for method in METHODS:
                    add('e41_minus_e14', (41, source, method), (14, source, method))
            write_rows(stage / 'metrics.csv', metrics)
            write_rows(stage / 'replication.csv', compare)
            write_rows(stage / 'differences.csv', diffs)
            np.savez_compressed(stage / 'heads.npz', **heads_out)
            np.savez_compressed(stage / 'margins.npz', truth=truth, units=vc['units'][query].astype(str),
                                animals=eval_animals.astype(str), **margins_out)
            np.savez_compressed(stage / 'bootstrap.npz', animals=order.astype(str), multiplicities=weights_animal)
            write_json(stage / 'index.json', dict(metrics='metrics.csv', replication='replication.csv',
                                                  differences='differences.csv', eval_animals=len(order)))
    store.read('analyses', aid, verify=True)
    folder = store.path('analyses', aid)
    for item in sorted(folder.iterdir()):
        if item.is_file() and item.suffix in ('.csv', '.json', '.npz'):
            (out / item.name).write_bytes(item.read_bytes())
    write_json(out / 'eden-result.json', dict(artifactId=aid, resolvedConfig='output/resolved.json'))
    print('Published', aid, flush=True)


if __name__ == '__main__':
    main()
