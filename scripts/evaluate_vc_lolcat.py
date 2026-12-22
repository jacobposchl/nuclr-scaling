"""Evaluate VC-only or joint encoder means with the original NuCLR Allen LOLCAT splits.

Pass the official 16 by 16 inner-fold plan as row-major digits in ascending
session order. Zero denotes the held-out mouse, 1-4 the validation folds.
This avoids loading an external pickle on the compute host. The two checksums
below bind the plan and unit membership to the v0.1.0 release.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


SPLIT_SHA = 'ab71e3441b475daadfe2594c2d851ab8e80cc2327269f5041491925e29cdfaf6'
PLAN_SHA = 'ba25a661ac3acba5db1fbed91706581cbe25066059494974f0c3fd37ba4d397d'
COHORT_SHA = 'a8d080e0c118618e6685fc11c7b5ecb0385bb734fe3e0eae0a18ddfc310b74e8'
CLASSES = ('Pvalb', 'Sst', 'Vip')
SCHEDULES = {
    'vc': ((*range(5, 211, 5), 214), 234),
    'joint': (tuple(range(1, 42)), 3658),
}


def checksum(text):
    return hashlib.sha256(text.encode()).hexdigest()


def parse_plan(text, n=16):
    if len(text) != n*n or set(text) != set('01234'):
        raise ValueError('Invalid fold plan')
    z = np.array(list(text), dtype=np.uint8).reshape(n, n)
    if not np.array_equal(z == 0, np.eye(n, dtype=bool)):
        raise ValueError('Each row must exclude just the outer test animal')
    if any(set(row) != set(range(5)) for row in z):
        raise ValueError('Missing validation fold')
    return z


def splits(groups, plan):
    if set(groups) != set(range(len(plan))):
        raise ValueError('Missing mouse')
    for outer, row in enumerate(plan):
        fold = row[groups]
        yield outer, 0, np.flatnonzero(fold != 0), np.flatnonzero(fold == 0)
        for k in range(1, 5):
            yield outer, k, np.flatnonzero((fold != 0) & (fold != k)), np.flatnonzero(fold == k)


def macro(y, pred):
    if y.shape != pred.shape or np.any(pred >= 3) or np.any(pred < 0):
        raise ValueError('Incomplete predictions')
    cm = np.bincount(y.astype(int)*3 + pred, minlength=9).reshape(3, 3)
    if not cm.sum(1).all():
        raise ValueError('Missing class in pooled labels')
    return float((2*cm.diagonal()/(cm.sum(0)+cm.sum(1))).mean())


def nested(y, groups, predictions, validation):
    # Each column selects independently using only that outer fold's training mice.
    best = np.argmax(validation, axis=0)
    selected = predictions[best[groups], np.arange(len(y))]
    return best, selected, macro(y, selected)


def read_labels(store, version):
    from src.artifacts.store import file_digest
    manifest = store.read('analyses', version, verify=False)
    path = store.path('analyses', version) / 'labels.csv'
    if file_digest(path) != manifest['files']['labels.csv']:
        raise ValueError('VC annotation checksum mismatch')
    tagged = {}
    with path.open(newline='') as f:
        for r in csv.DictReader(f):
            label, uid = r['old_lolcat_celltype'], r['unit_id']
            if label == 'wt':
                continue
            if (label not in CLASSES or uid in tagged or r['old_optotagging_cre_positive'] != 'True'
                    or r['optotagging_genotype'] != label or not r['ecephys_structure_acronym'].startswith('VIS')):
                raise ValueError('Invalid original label')
            tagged[uid] = r
    signature = ''.join(f"{r['session_id']} {u} {r['old_lolcat_celltype']}\n"
                        for u, r in sorted(tagged.items()))
    if checksum(signature) != COHORT_SHA:
        raise ValueError('Unit labels differ from the published split')
    return tagged


def inventory(store, path, run_id, expected, encoder):
    epochs, steps_per_epoch = SCHEDULES[encoder]
    keys = {}
    with path.open(newline='') as f:
        for r in csv.DictReader(f, delimiter='\t'):
            key = int(r['epoch']), r['kind']
            if r['run_id'] != run_id or key in keys:
                raise ValueError('Unexpected run or duplicate inventory entry')
            keys[key] = Path(r['path']).name
    if set(keys) != {(e, k) for e in epochs for k in ('collections', 'checkpoints')}:
        raise ValueError('Expected complete checkpoint and collection inventory')
    entries = []
    for epoch in epochs:
        cid, pid = keys[epoch, 'collections'], keys[epoch, 'checkpoints']
        ck = store.read('checkpoints', pid, verify=False)['recipe']
        c = store.read('collections', cid, verify=False)['recipe']
        if (c['checkpoint_id'] != pid or ck['training']['completed_epochs'] != epoch
                or (c['representation'], c['output'], c['normalization']) != ('encoder', 'unit_mean', 'none')):
            raise ValueError('Unexpected checkpoint or representation')
        entries.append(dict(epoch=epoch, steps=epoch*steps_per_epoch, collection_id=cid, checkpoint_id=pid))
    if checksum(''.join(e['collection_id'] for e in entries)) != expected:
        raise ValueError('Unexpected collection IDs')
    return entries


def vc_evaluation_sessions(records, sessions, *, eval_only=False):
    vc = [s for s in records if s['dataset_id'] == 'allen_visual_coding']
    selected = [s for s in vc if s['split'] == 'eval']
    expected = 16 if eval_only else 58
    if (len(vc) != expected or len({s['session_id'] for s in vc}) != expected
            or sum(s['split'] == 'pretrain' for s in vc) != expected - 16 or len(sessions) != 16
            or (eval_only and len(records) != expected)
            or sorted(s['session_id'] for s in selected) != sessions):
        raise ValueError('Unexpected VC evaluation cohort')
    return sorted(selected, key=lambda s: s['session_id'])


def read_features(store, cid, tagged, *, eval_only=False):
    import h5py
    from src.artifacts.store import file_digest
    root = store.path('collections', cid)
    files = store.read('collections', cid, verify=False)['files']

    def checked(name):
        path = root / name
        if file_digest(path) != files[name]:
            raise ValueError('Corrupt collection payload')
        return path

    index = json.loads(checked('index.json').read_text())
    if index['dimension'] != 256:
        raise ValueError('Unexpected encoder width')
    sessions = sorted({r['session_id'] for r in tagged.values()})
    vectors, animals, meta = {}, {}, []
    for s in vc_evaluation_sessions(index['sessions'], sessions, eval_only=eval_only):
        sid, shard = s['session_id'], s['shard']
        units = json.loads(checked(shard+'/units.json').read_text())
        windows = json.loads(checked(shard+'/windows.json').read_text())
        if len(units) != s['units'] or len(windows) != s['windows'] or not windows:
            raise ValueError('Incorrect unit or window count')
        meta.append([sid, files[shard+'/units.json'], files[shard+'/windows.json']])
        with h5py.File(checked(shard+'/embeddings.h5'), 'r') as fp:
            means, counts = fp['unit_mean'][:], fp['observation_count'][:]
        if means.shape != (len(units), 256) or not (counts == len(windows)).all():
            raise ValueError('Incomplete window pooling')
        for i, u in enumerate(units):
            uid = str(u['unit_id']).split('/')[-1]
            if (u['dataset_id'] != 'allen_visual_coding' or u['session_id'] != sid
                    or u['split'] != 'eval' or not u['subject_uid']
                    or animals.setdefault(sid, u['subject_uid']) != u['subject_uid']):
                raise ValueError('Inconsistent unit identity')
            if uid not in tagged:
                continue
            r = tagged[uid]
            if (uid in vectors or r['session_id'] != sid or r['probe_id'] != str(u['probe_id'])
                    or r['ecephys_structure_acronym'] != u['brain_region']):
                raise ValueError('Incorrect label join')
            vectors[uid] = means[i]
    if set(vectors) != set(tagged) or len(set(animals.values())) != len(sessions):
        raise ValueError('Missing labeled neurons or repeated mice')
    x = np.stack([vectors[u] for u in sorted(tagged)]).astype(float)
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite input')
    return x, meta


def evaluate(x, y, groups, folds, pool, fit):
    def predict(task):
        outer, k, train, test = task
        model = fit(x[train], y[train], np.arange(3))
        return outer, k, test, model.predict(x[test])

    calls = np.full(len(y), 255, dtype=np.uint8)
    inner = np.full((16, len(y)), 255, dtype=np.uint8)
    for outer, k, test, pred in pool.map(predict, folds):
        dst = inner[outer] if k else calls
        if np.any(dst[test] != 255):
            raise ValueError('Duplicate test predictions')
        dst[test] = pred
    scores = []
    for outer, calls_cv in enumerate(inner):
        take = groups != outer
        if np.any(calls_cv[~take] != 255):
            raise ValueError('Outer mouse in validation')
        scores.append(macro(y[take], calls_cv[take]))
    return calls, macro(y, calls), inner, scores


def run(store, stage, entries, tagged, plan, workers, *, eval_only=False):
    from scripts.decode_pretrain_eval_cosmos import fit_logreg
    from src.artifacts.store import write_json
    from sklearn.linear_model import LogisticRegression  # Load numerical libraries before setting limits.
    from threadpoolctl import threadpool_limits

    sessions = sorted({r['session_id'] for r in tagged.values()})
    uids = sorted(tagged)
    y = np.array([CLASSES.index(tagged[u]['old_lolcat_celltype']) for u in uids])
    groups = np.array([sessions.index(tagged[u]['session_id']) for u in uids])
    folds = list(splits(groups, plan))
    if len(folds) != 80 or any(len(np.unique(y[t])) != 3 for _, _, t, _ in folds):
        raise ValueError('Missing training class or invalid folds')
    rows, calls, inner, scores = [], [], [], []
    ref = None
    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=workers) as pool:
        for e in entries:
            x, meta = read_features(store, e['collection_id'], tagged, eval_only=eval_only)
            if ref is not None and ref != meta:
                raise ValueError('Units or windows changed between checkpoints')
            ref = meta
            pred, f1, cv_calls, cv = evaluate(x, y, groups, folds, pool, fit_logreg)
            rows.append(dict(**e, macro_f1=f1))
            calls.append(pred)
            inner.append(cv_calls)
            scores.append(cv)
            print('epoch', e['epoch'], 'pooled macro F1', f1, flush=True)
    best, chosen, f1 = nested(y, groups, np.array(calls), np.array(scores))
    with (stage/'curve.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(stage/'predictions.npz', units=np.array(uids), sessions=np.array(sessions),
                        groups=groups, labels=y, classes=np.array(CLASSES), plan=plan,
                        predictions=calls, validation_calls=inner, validation_f1=scores,
                        selected=chosen, selected_indices=best)
    write_json(stage/'summary.json', dict(nested_macro_f1=f1, checkpoints=len(rows),
               selected_epochs=[entries[i]['epoch'] for i in best], fits=len(rows)*len(folds),
               outer_folds=len(sessions), test_cells=len(y), label_counts=np.bincount(y).tolist(),
               validation_mask='255 denotes excluded outer subject'))


def main():
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('store', 'output', 'inventory', 'run', 'collections-sha', 'labels', 'plan'):
        parser.add_argument('--'+key, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--encoder', choices=tuple(SCHEDULES), default='vc')
    args = parser.parse_args()
    store, out = ArtifactStore(Path(args.store)), Path(args.output)
    out.mkdir(exist_ok=True, parents=True)
    if checksum(args.plan) != PLAN_SHA:
        raise ValueError('Different fold plan')
    plan = parse_plan(args.plan)
    tagged = read_labels(store, args.labels)
    path = store.root / args.inventory
    # The joint transfer package retains its own collections and checkpoint manifests.
    source = ArtifactStore(path.parent / 'artifacts') if args.encoder == 'joint' else store
    entries = inventory(source, path, args.run, args.collections_sha, args.encoder)
    recipe = dict(operation='vc_lolcat_loso_v2', encoder=args.encoder, run=args.run,
                  entries=entries, labels=args.labels,
                  published_split_sha256=SPLIT_SHA, folds=plan.tolist(), classes=CLASSES,
                  evaluation='Pooled macro F1 per checkpoint and nested four-fold macro F1 '
                             'selection per outer mouse, first checkpoint wins ties',
                  probe='Training-only StandardScaler, balanced L2 logistic, C=1, newton-cg',
                  implementation=implementation_stamp(), script=file_digest(Path(__file__)),
                  classifier=file_digest(Path(__file__).with_name('decode_pretrain_eval_cosmos.py')))
    parents = [dict(kind='analyses', id=args.labels)]
    parents.extend(dict(kind='collections', id=e['collection_id']) for e in entries)
    write_json(out/'resolved.json', recipe)
    with store.build('analyses', recipe, 'VC LOLCAT leave-one-mouse-out curve', parents) as (stage, aid):
        if stage is not None:
            run(source, stage, entries, tagged, plan, args.workers)
    manifest = store.read('analyses', aid, verify=True)
    for name in manifest['files']:
        (out/name).write_bytes((store.path('analyses', aid)/name).read_bytes())
    write_json(out/'eden-result.json', dict(artifactId=aid, resolvedConfig='output/resolved.json',
                                           hashes=manifest['files']))
    print('Verified', aid, flush=True)


if __name__ == '__main__':
    main()
