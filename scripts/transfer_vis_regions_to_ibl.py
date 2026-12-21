"""Frozen VB and VC six-area region probes applied to IBL neurons (joint NuCLR E14, E41).

No probe is fitted here. The frozen heads (scaler, weights, bias, offsets) of all four
arms come from the tuned transfer analysis (Job bd8f2e60, artifact 1e44e0f3), whose
default arm reproduces the published default heads (Job b4bdf5a2). Every head is first
checked against that analysis's saved predictions.

Primary (inductive): held-out IBL animals. Sources VB, VC and the matched IBL probe (fitted
on IBL pretraining animals only). Only four areas have held-out neurons (VISl and VISpm
none), so six-area balanced accuracy and macro F1 are undefined. All six predictions are
kept; observed-area recall and F1 are averaged over the four observed areas and labeled
as such. Four animals carry the test set, so per-animal scores are reported and the
animal bootstrap is descriptive, with effective draws.

Secondary (descriptive): IBL pretraining animals, which the encoder saw without labels.
Only the frozen VB and VC probes are scored. The IBL probe was fitted on these neurons,
so no IBL score is reported there. Never pooled with the held-out set.
"""
import argparse
import csv
import os
from pathlib import Path

for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_var, '4')

import numpy as np

from scripts.transfer_inductive_vis_regions import (
    CONDITIONS, DATASET, REGIONS, STEPS_PER_EPOCH, animal_confusions, cohort, confusion, entries,
    identity, interval, load, multiplicities, resampled, scores, vis_mapping, write_rows,
)
from scripts.tune_transfer_inductive_vis_regions import ARMS, predict

TUNED = '1e44e0f310c034e5030c6d1404db680f7adc95608cd8d8c61fa1261ce40e4bb4'
SEEDS = {'heldout': 20261223, 'pretrain': 20261224}
SOURCES = {'heldout': ('VB', 'VC', 'IBL'), 'pretrain': ('VB', 'VC')}
HEAD_FIELDS = ('mean', 'scale', 'coef', 'intercept', 'offsets', 'C')


def observed_scores(matrices, observed):
    """Recall and F1 averaged over a fixed set of observed areas; all six predictions count.

    NaN when any observed area has no neurons (e.g. in a bootstrap draw).
    """
    s = scores(matrices)
    idx = np.asarray(observed)
    present = (s['support'][..., idx] > 0).all(-1)
    rec = np.where(present, s['recall'][..., idx].mean(-1), np.nan)
    f1 = np.where(present, s['f1'][..., idx].mean(-1), np.nan)
    acc = s['tp'].sum(-1) / s['support'].sum(-1)
    return dict(observed_recall=rec, observed_f1=f1, accuracy=acc, **s)


def head(heads, epoch, d, arm):
    return {k: heads[f'E{epoch}_{d}_{arm}_{k}'] for k in HEAD_FIELDS}


def main():
    from src.artifacts.store import ArtifactStore, digest, file_digest, implementation_stamp, write_json
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('store', 'tree', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--draws', type=int, default=10000)
    args = parser.parse_args()
    root = args.store.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    import unittest
    suite = unittest.defaultTestLoader.loadTestsFromNames(
        ['tests.test_transfer_vis_regions_to_ibl', 'tests.test_tune_transfer_inductive_vis_regions',
         'tests.test_transfer_inductive_vis_regions'])
    with (args.output / 'tests.log').open('w') as log:
        if not unittest.TextTestRunner(stream=log, verbosity=2).run(suite).wasSuccessful():
            raise SystemExit('Unit tests failed; see tests.log')

    store = ArtifactStore(root)
    tuned = store.read('analyses', TUNED, verify=True)
    previous = tuned['recipe']
    if (list(REGIONS) != previous['regions'] or list(ARMS) != previous['arms']
            or previous['classifier']['class_weight'] != 'balanced'
            or previous['classifier']['scaler'] != 'StandardScaler (training rows only)'):
        raise ValueError('Unexpected source classifier or label order')
    folder = store.path('analyses', TUNED)
    with np.load(folder / 'heads.npz') as h:
        heads = {k: h[k] for k in h.files}
    with np.load(folder / 'predictions.npz') as p:
        saved = {k: p[k] for k in p.files}
    with args.tree.open() as stream:
        mapping = vis_mapping(list(csv.DictReader(stream)))
    selected = entries(root)
    if [e['collection_id'] for e in selected] != [e['collection_id'] for e in tuned['recipe']['entries']]:
        raise ValueError('Checkpoint collections differ from the tuned analysis')
    cohorts, identities = {}, {}
    for d in DATASET:
        refs = []
        for entry in selected:
            rows, _, pooling, _ = load(root, entry, d, False)
            cohorts[d] = cohort(rows, d, mapping)
            refs.append((digest(identity(rows, cohorts[d])), digest(pooling)))
        if refs[0] != refs[1] or dict(cohort=refs[0][0], windows=refs[0][1]) != tuned['recipe']['cohort_identity'][d]:
            raise ValueError(f'{d}: cohort differs from the tuned analysis')
        identities[d] = dict(cohort=refs[0][0], windows=refs[0][1])

    ibl = cohorts['IBL']
    masks = {'heldout': ibl['test'], 'pretrain': ~ibl['test']}
    plans, coverage_rows = {}, []
    for scope, mask in masks.items():
        order = np.asarray(sorted(set(ibl['animals'][mask])))
        plans[scope] = (order, multiplicities(len(order), args.draws, SEEDS[scope]))
        for r in REGIONS:
            take = mask & (ibl['labels'] == r)
            coverage_rows.append(dict(scope=scope, region=r, neurons=int(take.sum()),
                                      animals=len(set(ibl['animals'][take]))))
    observed = [i for i, r in enumerate(REGIONS) if (masks['heldout'] & (ibl['labels'] == r)).any()]
    if (observed != [0, 1, 3, 5] or [(int(mask.sum()), len(plans[k][0])) for k, mask in masks.items()]
            != [(78, 4), (1303, 56)] or set(ibl['labels'][masks['pretrain']]) != set(REGIONS)):
        raise ValueError('Unexpected IBL support')
    print('Held-out IBL:', int(masks['heldout'].sum()), 'neurons,', len(plans['heldout'][0]), 'animals; observed',
          [REGIONS[i] for i in observed], '| pretraining:', int(masks['pretrain'].sum()), 'neurons,',
          len(plans['pretrain'][0]), 'animals', flush=True)

    recipe = dict(operation='joint_inductive_vis_region_transfer_to_ibl_v1', tuned_analysis=TUNED,
                  entries=selected, regions=REGIONS, arms=ARMS, cohort_identity=identities,
                  primary='held-out IBL animals; sources VB, VC (frozen transfer) and IBL (matched probe fitted on '
                          'IBL pretraining animals); six predictions kept; observed-area recall and F1 over '
                          + ', '.join(REGIONS[i] for i in observed),
                  secondary='IBL pretraining animals (seen unsupervised by the encoder); frozen VB and VC probes '
                            'only; six-area metrics; descriptive, not held-out; never pooled with primary',
                  fitting='none; heads reused from the tuned analysis and checked against its saved predictions',
                  bootstrap=dict(unit='IBL animal with all its neurons', draws=args.draws, seeds=SEEDS),
                  script_sha256=file_digest(Path(__file__)), implementation=implementation_stamp())
    write_json(args.output / 'resolved.json', recipe)
    parents = [dict(kind='analyses', id=TUNED)] + [dict(kind='collections', id=e['collection_id']) for e in selected]
    with store.build('analyses', recipe, 'Frozen VB/VC six-area probes on IBL neurons, E14/E41',
                     parents=parents) as (stage, aid):
        if stage is not None:
            results, preds, checked = {}, {}, 0
            for entry in selected:
                epoch = entry['epoch']
                feats = {}
                for d in DATASET:
                    rows, x, _, _ = load(root, entry, d, True)
                    if digest(identity(rows, cohorts[d])) != identities[d]['cohort'] or x.shape[1] != 256:
                        raise ValueError(f'{d} E{epoch}: rows and features are not paired')
                    feats[d] = np.asarray(x[cohorts[d]['indices']], dtype=np.float64)
                for source, target, _ in CONDITIONS:
                    t = cohorts[target]
                    for arm in ARMS:
                        pred = np.asarray(REGIONS)[predict(head(heads, epoch, source, arm), feats[target][t['test']])]
                        if not np.array_equal(pred, saved[f'{arm}_E{epoch}_{source}_to_{target}']):
                            raise ValueError(f'E{epoch} {arm} {source}->{target}: frozen head does not reproduce')
                        checked += 1
                for scope, mask in masks.items():
                    true, animals = ibl['labels'][mask], ibl['animals'][mask]
                    for source in SOURCES[scope]:
                        for arm in ARMS:
                            pred = np.asarray(REGIONS)[predict(head(heads, epoch, source, arm), feats['IBL'][mask])]
                            matrix = confusion(true, pred)
                            per_animal = animal_confusions(true, pred, animals, plans[scope][0])
                            if not np.array_equal(per_animal.sum(0), matrix):
                                raise ValueError('Per-animal counts do not sum')
                            results[scope, arm, epoch, source] = dict(matrix=matrix, per_animal=per_animal)
                            preds[f'{scope}_{arm}_E{epoch}_{source}_to_IBL'] = pred.astype(str)
                            s = observed_scores(matrix, observed) if scope == 'heldout' else scores(matrix)
                            main_metric = s['observed_recall'] if scope == 'heldout' else s['balanced_accuracy']
                            print(f'{scope} E{epoch} {source}->IBL {arm}: {float(main_metric):.4f}', flush=True)
            if checked != len(CONDITIONS) * len(ARMS) * 2:
                raise ValueError('Not every frozen head was checked')
            for scope, mask in masks.items():
                preds[f'{scope}_units'] = ibl['units'][mask].astype(str)
                preds[f'{scope}_animals'] = ibl['animals'][mask].astype(str)
                preds[f'{scope}_labels'] = ibl['labels'][mask].astype(str)
            tables = summarize(results, plans, observed)
            for name, rows in tables.items():
                write_rows(stage / f'{name}.csv', rows)
            write_rows(stage / 'coverage.csv', coverage_rows)
            np.savez_compressed(stage / 'predictions.npz', **preds)
            np.savez_compressed(stage / 'bootstrap.npz', **{f'{s}_animals': o.astype(str) for s, (o, _) in plans.items()},
                                **{f'{s}_multiplicities': w for s, (_, w) in plans.items()})
            write_json(stage / 'index.json', dict(frozen_heads_checked=checked, observed=[REGIONS[i] for i in observed],
                                                  **{k: f'{k}.csv' for k in tables}))
    store.read('analyses', aid, verify=True)
    folder = store.path('analyses', aid)
    for item in sorted(folder.iterdir()):
        if item.is_file() and item.suffix in ('.csv', '.json', '.npz'):
            (args.output / item.name).write_bytes(item.read_bytes())
    write_json(args.output / 'eden-result.json', dict(artifactId=aid, resolvedConfig='output/resolved.json'))
    print('Published', aid, flush=True)


def summarize(results, plans, observed):
    cond, region, animal, diff, conf = [], [], [], [], []
    cache = {}

    def metrics(scope, m):
        return observed_scores(m, observed) if scope == 'heldout' else scores(m)

    def sample(key):
        if key not in cache:
            cache[key] = metrics(key[0], resampled(results[key]['per_animal'], plans[key[0]][1]))
        return cache[key]

    headline = {'heldout': ('observed_recall', 'observed_f1', 'accuracy'),
                'pretrain': ('balanced_accuracy', 'macro_f1')}
    for key in sorted(results):
        scope, arm, epoch, source = key
        r = results[key]
        point, draws = metrics(scope, r['matrix']), sample(key)
        row = dict(scope=scope, arm=arm, epoch=epoch, steps=epoch * STEPS_PER_EPOCH, source=source,
                   kind='matched IBL probe' if source == 'IBL' else 'frozen transfer',
                   neurons=int(r['matrix'].sum()), animals=len(plans[scope][0]))
        for m in headline[scope]:
            lo, hi, n = interval(draws[m])
            row.update({m: float(point[m]), f'{m}_ci_low': lo, f'{m}_ci_high': hi, f'{m}_effective_draws': n})
        cond.append(row)
        for i, reg in enumerate(REGIONS):
            rr = dict(scope=scope, arm=arm, epoch=epoch, source=source, region=reg,
                      neurons=int(point['support'][i]), animals=int((r['per_animal'][:, i].sum(-1) > 0).sum()),
                      predicted=int(point['predicted'][i]),
                      correct=int(point['tp'][i]))
            for m in ('recall', 'precision', 'f1'):
                lo, hi, n = interval(draws[m][:, i])
                rr.update({m: float(point[m][i]), f'{m}_ci_low': lo, f'{m}_ci_high': hi,
                           f'{m}_effective_draws': n})
            region.append(rr)
            for j, p in enumerate(REGIONS):
                conf.append(dict(scope=scope, arm=arm, epoch=epoch, source=source, true=reg, predicted=p,
                                 count=int(r['matrix'][i, j])))
        if scope == 'heldout':
            for a, m in zip(plans[scope][0], r['per_animal']):
                s = scores(m)
                have = s['support'] > 0
                ar = dict(scope=scope, arm=arm, epoch=epoch, source=source, animal=a, neurons=int(m.sum()),
                          correct=int(s['tp'].sum()), accuracy=float(s['tp'].sum() / m.sum()),
                          areas=';'.join(np.asarray(REGIONS)[have]),
                          mean_recall_over_own_areas=float(s['recall'][have].mean()))
                ar.update({f'recall_{reg}': float(s['recall'][i]) for i, reg in enumerate(REGIONS)})
                ar.update({f'predicted_{reg}': int(s['predicted'][i]) for i, reg in enumerate(REGIONS)})
                animal.append(ar)

    def add(comparison, a, b):
        scope = a[0]
        pa, pb = metrics(scope, results[a]['matrix']), metrics(scope, results[b]['matrix'])
        sa, sb = sample(a), sample(b)
        names = list(headline[scope]) + [f'recall_{r}' for r in REGIONS]
        for name in names:
            if name.startswith('recall_'):
                i = REGIONS.index(name[7:])
                pv, dv = pa['recall'][i] - pb['recall'][i], sa['recall'][:, i] - sb['recall'][:, i]
            else:
                pv, dv = pa[name] - pb[name], sa[name] - sb[name]
            if not np.isfinite(pv):
                continue
            lo, hi, n = interval(dv)
            fin = dv[np.isfinite(dv)]
            diff.append(dict(scope=scope, comparison=comparison, a=f'{a[3]}->IBL {a[1]} E{a[2]}',
                             b=f'{b[3]}->IBL {b[1]} E{b[2]}', metric=name, difference=float(pv), ci_low=lo,
                             ci_high=hi, effective_draws=n,
                             share_draws_above_zero=float((fin > 0).mean()) if n else np.nan))

    for (scope, arm, epoch, source) in sorted(results):
        key = (scope, arm, epoch, source)
        if arm != 'default':
            add(f'{arm}_minus_default', key, (scope, 'default', epoch, source))
        if epoch == 41:
            add('e41_minus_e14', key, (scope, arm, 14, source))
        if scope == 'heldout' and source != 'IBL':
            add('transfer_minus_ibl_probe', key, (scope, arm, epoch, 'IBL'))
        if source == 'VB':
            add('vb_minus_vc_source', key, (scope, arm, epoch, 'VC'))
    return dict(conditions=cond, per_region=region, animals=animal, differences=diff, confusion=conf)


if __name__ == '__main__':
    main()
