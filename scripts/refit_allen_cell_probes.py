"""Refit held-out VB and published VC cell-type curves at one fixed C.

Replay every archived C=1 prediction before accepting its refit. No encoder
training, inner-fold selection or regularization search is performed here.
"""
import argparse
import csv
import json
from pathlib import Path

import h5py
import numpy as np
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from scripts import evaluate_vc_lolcat as lolcat
from scripts.decode_pretrain_eval_cosmos import fit_logreg
from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json


VB = '6d93ac46553ce0d199e1446239e91142d668d59c6786a3ab02055835f64b26e8'
VB_SPLIT = 'a621fdf7914c9b0073cc7c5f7a83a09410f5d2e394532c83d9f381d939d4664f'
VC_LABELS = 'c25c4dbc11cf795aa5632ee7579aac31926c22655ab4abcc61617011b901468c'
VC = {
    'VC-only': '119d6094efd0a93886d2a8960ffd2cbf33512cf8235965117ba647c99030f644',
    'Joint': '0da598f1e137dc29d880fd94fe1a2a92535e90f8baf6bcd53b65f5d1b3d76036',
    'VC-only (VIS)': 'd02b1c9e8e89b752d76acfd77636e1975e483c82e76cc81ba4023c2362ebde36',
}
JOINT_STORE = '.working/packages/inductive-ibl-joint/joint-150k-a79a1fbabc82/artifacts'


def checked(store, manifest, name):
    path = store.path(manifest['kind'], manifest['id']) / name
    if file_digest(path) != manifest['files'][name]:
        raise ValueError(f'Incorrect checksum for {path}')
    return path


def refit(x, y, folds, expected, C, entry):
    """Return predictions in the same held-out row order as the archived calls."""
    classes = np.unique(y)

    def predict(strength):
        calls = np.empty_like(y)
        for train, test in folds:
            model = fit_logreg(x[train], y[train], classes, C=strength)
            calls[test] = model.predict(x[test])
        return calls[np.sort(np.concatenate([test for _, test in folds]))]

    replay = predict(1.0)
    np.testing.assert_array_equal(replay, expected, err_msg=f"C=1 mismatch at {entry['collection_id']}")
    return predict(C)


def metric(dataset, pretraining, run, entry, score):
    return dict(dataset=dataset, pretraining=pretraining, run=run, epoch=entry['epoch'],
                optimizer_steps=entry['steps'], macro_f1_pct=100 * score,
                collection_id=entry['collection_id'], checkpoint_id=entry['checkpoint_id'])


def vb_features(source, entry, cohort, reference):
    """Apply the archived indices to VB rows concatenated in collection index order."""
    m = source.read('collections', entry['collection_id'], verify=False)
    index = json.loads(checked(source, m, 'index.json').read_text())
    if index['dimension'] != 256 or m['recipe']['checkpoint_id'] != entry['checkpoint_id']:
        raise ValueError('Unexpected VB collection')
    means, meta, ids = [], [], []
    for session in index['sessions']:
        if session['dataset_id'] != 'allen_visual_behavior':
            continue
        shard = session['shard'] + '/'
        units = checked(source, m, shard + 'units.json')
        checked(source, m, shard + 'windows.json')
        if reference is None:
            ids.extend(row['unit_uid'] for row in json.loads(units.read_text()))
        meta.append((session['session_id'], session['split'], session['units'], session['windows'],
                     m['files'][shard + 'units.json'], m['files'][shard + 'windows.json']))
        with h5py.File(checked(source, m, shard + 'embeddings.h5'), 'r') as f:
            x, n = f['unit_mean'][:], f['observation_count'][:]
        if (x.shape != (session['units'], 256) or not np.isfinite(x).all()
                or n.shape != (len(x),) or not (n == session['windows']).all()):
            raise ValueError('Incomplete VB unit means')
        means.append(x)
    if reference is None:
        np.testing.assert_array_equal(np.asarray(ids)[cohort['indices']], cohort['units'])
    elif meta != reference:
        raise ValueError('VB units, splits or windows changed')
    return np.concatenate(means)[cohort['indices']].astype(np.float64), meta


def refit_vb(store, C):
    parent = store.read('analyses', VB, verify=False)
    if parent['recipe']['parent'] != VB_SPLIT:
        raise ValueError('Unexpected VB split parent')
    split = store.read('analyses', VB_SPLIT, verify=False)
    with np.load(checked(store, split, 'VB_cell_type.npz')) as f:
        cohort = dict(f)
    y, animals, test = (cohort[key] for key in ('labels', 'animals', 'test'))
    if (set(animals[test]) & set(animals[~test]) or set(y[test]) != {'Sst', 'Vip'}
            or set(y[~test]) != set(y[test])):
        raise ValueError('Invalid VB training and evaluation animals or labels')
    folds = [(np.flatnonzero(~test), np.flatnonzero(test))]
    rows, calls, baseline = [], [], []
    reference = None
    for model, name in [('joint10', 'Joint'), ('VB', 'VB-only')]:
        for entry in parent['recipe']['entries']:
            if entry['model'] != model:
                continue
            source = ArtifactStore(store.root / entry['source'])
            x, reference = vb_features(source, entry, cohort, reference)
            with np.load(checked(store, parent, f"VB_{entry['collection_id']}.npz")) as saved:
                np.testing.assert_array_equal(saved['truth'], y[test])
                baseline.append(saved['predictions'])
            pred = refit(x, y, folds, baseline[-1], C, entry)
            calls.append(pred)
            rows.append(metric('VB', name, entry['run_id'], entry, f1_score(y[test], pred, average='macro')))
        print('Verified and refit VB', name, len(rows), 'checkpoints so far', flush=True)
    return rows, dict(units=cohort['units'][test], animals=animals[test], truth=y[test],
                      predictions=calls, baseline=baseline)


def refit_vc(store, C):
    tagged = lolcat.read_labels(store, VC_LABELS)
    units = sorted(tagged)
    sessions = sorted({r['session_id'] for r in tagged.values()})
    groups = np.array([sessions.index(tagged[u]['session_id']) for u in units])
    y = np.array([lolcat.CLASSES.index(tagged[u]['old_lolcat_celltype']) for u in units])
    classes = np.asarray(lolcat.CLASSES)
    rows, calls, baseline = [], [], []
    for name, aid in VC.items():
        parent = store.read('analyses', aid, verify=False)
        recipe = parent['recipe']
        vis = name == 'VC-only (VIS)'
        run = '9203680a702b' if vis else recipe['run']
        source = ArtifactStore(store.root / JOINT_STORE) if name == 'Joint' else store
        text = ''.join(str(v) for row in recipe['folds'] for v in row)
        if (recipe['labels'] != VC_LABELS or lolcat.checksum(text) != lolcat.PLAN_SHA
                or (vis and recipe['cohort'] != 'released')):
            raise ValueError('Unexpected VC labels or folds')
        plan = lolcat.parse_plan(text)
        folds = [(train, test) for _, k, train, test in lolcat.splits(groups, plan) if k == 0]
        with np.load(checked(store, parent, 'predictions.npz')) as saved:
            for key, value in dict(units=units, labels=y, sessions=sessions, groups=groups,
                                   classes=classes, plan=plan).items():
                np.testing.assert_array_equal(saved[key], value)
            expected = saved['predictions']
        reference = None
        for entry, archived in zip(recipe['entries'], expected, strict=True):
            x, meta = lolcat.read_features(source, entry['collection_id'], tagged, eval_only=vis)
            if reference is not None and reference != meta:
                raise ValueError('VC units or windows changed')
            reference = meta
            pred = refit(x, y, folds, archived, C, entry)
            rows.append(metric('VC', name, run, entry, lolcat.macro(y, pred)))
            calls.append(classes[pred])
            baseline.append(classes[archived])
        print('Verified and refit VC', name, len(rows), 'checkpoints so far', flush=True)
    return rows, dict(units=units, animals=[tagged[u]['subject_id'] for u in units],
                      sessions=np.asarray(sessions)[groups], truth=classes[y],
                      predictions=calls, baseline=baseline)


def run(store, stage, C):
    rows, arrays = [], {}
    for dataset, fit, n in [('VB', refit_vb, 64), ('VC', refit_vc, 117)]:
        scores, data = fit(store, C)
        cids = [r['collection_id'] for r in scores]
        if len(scores) != n or len(set(cids)) != n:
            raise ValueError(f'Incomplete {dataset} trajectory')
        rows.extend(scores)
        arrays.update({f'{dataset}_{k}': v for k, v in data.items()})
        arrays[f'{dataset}_collections'] = cids
    with (stage / 'metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(stage / 'predictions.npz', **arrays)
    write_json(stage / 'summary.json', dict(C=C, exact_C1_replays=len(rows),
               VB_test_cells=len(arrays['VB_truth']), VC_test_cells=len(arrays['VC_truth'])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--C', type=float, required=True)
    args = parser.parse_args()
    if not np.isfinite(args.C) or args.C <= 0:
        parser.error('C must be finite and positive')
    store = ArtifactStore(args.store)
    args.output.mkdir(exist_ok=True, parents=True)
    recipe = dict(operation='refit_allen_cell_probes', VB=VB, VB_split=VB_SPLIT, VC=VC,
                  VC_labels=VC_LABELS, joint_store=JOINT_STORE, baseline_C=1., C=args.C,
                  probe='Training-only StandardScaler, balanced L2 logistic, newton-cg, tol=1e-4, max_iter=1000',
                  evaluation='Pooled held-out macro F1. Fixed VB animal split and 16 outer VC mouse folds.',
                  implementation=implementation_stamp(),
                  scripts={s: file_digest(Path(__file__).with_name(s)) for s in
                           ('refit_allen_cell_probes.py', 'decode_pretrain_eval_cosmos.py', 'evaluate_vc_lolcat.py')})
    parents = [dict(kind='analyses', id=aid) for aid in (VB, VB_SPLIT, VC_LABELS, *VC.values())]
    write_json(args.output / 'resolved.json', recipe)
    with store.build('analyses', recipe, f'Allen cell-type probes C={args.C}', parents) as (stage, aid):
        if stage is not None:
            with threadpool_limits(limits=1):
                run(store, stage, args.C)
    manifest = store.read('analyses', aid, verify=True)
    for name in manifest['files']:
        (args.output / name).write_bytes((store.path('analyses', aid) / name).read_bytes())
    write_json(args.output / 'eden-result.json', dict(artifactId=aid, resolvedConfig='output/resolved.json',
                                                      hashes=manifest['files']))
    print('Verified', aid, flush=True)


if __name__ == '__main__':
    main()
