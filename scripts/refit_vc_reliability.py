"""Refit C=1 VC probes after filtering both sides of each original mouse fold.

The eligibility input is one byte per released neuron in sorted unit-ID order.
Each byte is the largest passing integer reliability threshold from 0 to 30.
"""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from scripts import evaluate_vc_lolcat as lolcat
from scripts.refit_allen_cell_probes import JOINT_STORE, VC, VC_LABELS, checked, fit_logreg
from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json


ELIGIBILITY_SHA = '9e535223e4216894a27e6440f70d8d6cbd07b30135aaff8125a3e0c07ed7a5a2'
EPOCHS = {'VC-only': 214, 'Joint': 14, 'VC-only (VIS)': 163}
TYPES = ('PV', 'SST', 'VIP')
THRESHOLDS = list(range(31))
EXCLUDED = 255


def inputs(store):
    tagged = lolcat.read_labels(store, VC_LABELS)  # Verifies the released session/unit/class hash.
    units = sorted(tagged)
    sessions = sorted({row['session_id'] for row in tagged.values()})
    groups = np.array([sessions.index(tagged[u]['session_id']) for u in units])
    animals = np.array([tagged[u]['subject_id'] for u in units])
    if len(set(zip(groups, animals))) != len(set(animals)) or len(set(animals)) != 16:
        raise ValueError('Expected one distinct VC mouse per session')
    labels = np.array([lolcat.CLASSES.index(tagged[u]['old_lolcat_celltype']) for u in units])
    cohort = dict(units=units, sessions=sessions, groups=groups, classes=lolcat.CLASSES, labels=labels)
    points, baseline = [], []
    for name, aid in VC.items():
        parent = store.read('analyses', aid, verify=False)
        recipe = parent['recipe']
        vis = name == 'VC-only (VIS)'
        text = ''.join(str(v) for row in recipe['folds'] for v in row)
        if (recipe['labels'] != VC_LABELS or lolcat.checksum(text) != lolcat.PLAN_SHA
                or (vis and recipe['cohort'] != 'released')):
            raise ValueError('Unexpected VC labels or mouse folds')
        cohort['plan'] = lolcat.parse_plan(text)
        entries = recipe['entries']
        i = min(range(len(entries)), key=lambda j: abs(entries[j]['steps'] - 50_000))
        entry = entries[i]
        if entry['epoch'] != EPOCHS[name]:
            raise ValueError(f'Unexpected nearest checkpoint for {name}')
        with np.load(checked(store, parent, 'predictions.npz')) as saved:
            for key, value in cohort.items():
                np.testing.assert_array_equal(saved[key], value)
            baseline.append(saved['predictions'][i])
        points.append(dict(pretraining=name, run='9203680a702b' if vis else recipe['run'],
                           source=JOINT_STORE if name == 'Joint' else '.', eval_only=vis, **entry))
    return tagged, dict(**cohort, animals=animals, baseline=np.stack(baseline)), points


def fit_fold(x, y, train, test):
    features = x[train]
    model = fit_logreg(features, y[train], np.arange(3), C=1.0)
    scaler, head = model.named_steps['scaler'], model.named_steps['classifier']
    if (head.C, head.class_weight, head.solver, head.tol, head.max_iter) != (
            1., 'balanced', 'newton-cg', 1e-4, 1000) or scaler.n_samples_seen_ != len(train):
        raise ValueError('Unexpected probe settings or scaler fit size')
    mean, var = features.mean(axis=0), features.var(axis=0)
    np.testing.assert_allclose(scaler.mean_, mean, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(scaler.var_, var, rtol=1e-10, atol=1e-12)
    checks = dict(solver=head.solver, iterations=int(head.n_iter_.max()),
                  scaler_n=int(scaler.n_samples_seen_),
                  max_mean_error=float(np.max(np.abs(scaler.mean_ - mean))),
                  max_variance_error=float(np.max(np.abs(scaler.var_ - var))))
    return model.predict(x[test]), checks


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(store, stage, tagged, cohort, points, cutoff):
    y, groups = cohort['labels'], cohort['groups']
    # Make the original folds first. A stricter cutoff can remove an entire test mouse.
    folds = [(i, tr, te) for i, k, tr, te in lolcat.splits(groups, cohort['plan']) if k == 0]
    eligible = cutoff[None, :] >= np.asarray(THRESHOLDS)[:, None]
    predictions = np.full((len(points), *eligible.shape), EXCLUDED, dtype=np.uint8)
    scores, fits = [], []
    for j, point in enumerate(points):
        source = ArtifactStore(store.root / point['source'])
        x, _ = lolcat.read_features(source, point['collection_id'], tagged, eval_only=point['eval_only'])
        for t, keep in enumerate(eligible):
            key = dict(dataset='VC', pretraining=point['pretraining'], run=point['run'], epoch=point['epoch'],
                       optimizer_steps=point['steps'], C=1, min_trial_reliability_pct=t)
            calls = predictions[j, t]
            for i, tr, te in folds:
                train, test = tr[keep[tr]], te[keep[te]]
                if not len(test):
                    continue
                counts = np.bincount(y[train], minlength=3)
                if (not counts.all() or i in groups[train] or not (groups[test] == i).all()
                        or len(train) + len(test) != keep.sum() or (calls[test] != EXCLUDED).any()):
                    raise ValueError(f'Invalid split for {key}, mouse fold {i}')
                pred, checks = fit_fold(x, y, train, test)
                calls[test] = pred
                fits.append(dict(**key, fold=i, test_session=cohort['sessions'][i],
                                 n_train=len(train), n_test=len(test),
                                 train_PV=counts[0], train_SST=counts[1], train_VIP=counts[2], **checks))
            np.testing.assert_array_equal(calls != EXCLUDED, keep)
            if t == 0:
                np.testing.assert_array_equal(calls, cohort['baseline'][j])
            macro = lolcat.macro(y[keep], calls[keep])
            per_class = f1_score(y[keep], calls[keep], labels=np.arange(3), average=None)
            np.testing.assert_allclose(per_class.mean(), macro, rtol=0, atol=1e-12)
            row = dict(**key, macro_f1_pct=100 * macro, n_cells=int(keep.sum()),
                       n_mice=len(set(groups[keep])))
            for k, label in enumerate(TYPES):
                mask = keep & (y == k)
                row[f'n_{label}'] = int(mask.sum())
                row[f'mice_{label}'] = len(set(groups[mask]))
            row.update({f'f1_{label}_pct': 100 * value for label, value in zip(TYPES, per_class)})
            scores.append(dict(**row, collection_id=point['collection_id'], checkpoint_id=point['checkpoint_id']))
        print('Verified baseline and refit 31 thresholds for', point['pretraining'], flush=True)
    if len(scores) != 93 or len(fits) != 1431:
        raise ValueError('Incomplete VC reliability sweep')
    write_csv(stage / 'metrics.csv', scores)
    write_csv(stage / 'folds.csv', fits)
    np.savez_compressed(stage / 'predictions.npz', **cohort, thresholds=THRESHOLDS,
                        eligibility_pct=cutoff, eligible=eligible, predictions=predictions,
                        pretraining=[p['pretraining'] for p in points],
                        collections=[p['collection_id'] for p in points],
                        checkpoints=[p['checkpoint_id'] for p in points])
    write_json(stage / 'summary.json', dict(C=1., fits=len(fits), scores=len(scores), exact_C1_replays=3,
               max_iterations=max(r['iterations'] for r in fits), excluded_prediction=EXCLUDED))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--eligibility-hex', required=True)
    args = parser.parse_args()
    raw = bytes.fromhex(args.eligibility_hex)
    if len(raw) != 655 or hashlib.sha256(raw).hexdigest() != ELIGIBILITY_SHA:
        parser.error('Expected the verified 655 released VC reliability cutoffs')
    store = ArtifactStore(args.store)
    tagged, cohort, points = inputs(store)
    recipe = dict(
        operation='refit_vc_reliability', VC=VC, VC_labels=VC_LABELS, points=points,
        cohort_sha256=lolcat.COHORT_SHA, plan_sha256=lolcat.PLAN_SHA, thresholds_pct=THRESHOLDS,
        eligibility_hex=raw.hex(), eligibility_sha256=ELIGIBILITY_SHA,
        source='artifacts/.working/vc-trial-reliability-01a29afb/measure.py, evaluation rows',
        audit_run_info_sha256='9f3b7c465f00821120dc9a23afc6e815ec42d02b46553a7a2c635ceb702731d0',
        measure_sha256='8be66c2c1c80e3e33447b8371857b3c02b607bd77f43718e9418baa1970302af',
        criterion='All 10 ms pulses with at least one spike in [1,9) ms. Sorted unit IDs, '
                  'min(30, 100 * responsive_pulses // pulses) >= threshold on both train and test.',
        C=1., probe='Fresh training-only StandardScaler and balanced L2 logistic, newton-cg, tol=1e-4, max_iter=1000',
        evaluation='Pooled macro F1 from the original 16 outer mouse folds. Skip empty test folds.',
        implementation=implementation_stamp(),
        scripts={s: file_digest(Path(__file__).with_name(s)) for s in
                 ('refit_vc_reliability.py', 'refit_allen_cell_probes.py',
                  'evaluate_vc_lolcat.py', 'decode_pretrain_eval_cosmos.py')})
    parents = [dict(kind='analyses', id=aid) for aid in (VC_LABELS, *VC.values())]
    args.output.mkdir(exist_ok=True, parents=True)
    write_json(args.output / 'resolved.json', recipe)
    with store.build('analyses', recipe, 'VC reliability sweep with fresh C=1 probes', parents) as (stage, aid):
        if stage is not None:
            with threadpool_limits(limits=1):
                run(store, stage, tagged, cohort, points, np.frombuffer(raw, dtype=np.uint8))
    manifest = store.read('analyses', aid, verify=True)
    for name in manifest['files']:
        (args.output / name).write_bytes((store.path('analyses', aid) / name).read_bytes())
    write_json(args.output / 'eden-result.json', dict(artifactId=aid, resolvedConfig='output/resolved.json',
                                                      hashes=manifest['files']))
    print('Verified', aid, flush=True)


if __name__ == '__main__':
    main()
