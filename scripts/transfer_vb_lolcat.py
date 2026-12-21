"""Fit one VB-only logistic probe per joint checkpoint and score published VC test folds."""
import argparse
import csv
from pathlib import Path

import numpy as np

from scripts.evaluate_vc_lolcat import (
    PLAN_SHA, SPLIT_SHA, checksum, inventory, parse_plan, read_features, read_labels,
)

PAIR = ('Sst', 'Vip')


def test_cohort(tagged, plan):
    """Retain original outer group indices, even when a test mouse has no eligible cells."""
    sessions = sorted({r['session_id'] for r in tagged.values()})
    units = np.array(sorted(tagged))
    groups = np.array([sessions.index(tagged[u]['session_id']) for u in units])
    labels = np.array([tagged[u]['old_lolcat_celltype'] for u in units])
    take = np.isin(labels, PAIR)
    groups = groups[take]
    if len(sessions) != len(plan) or not np.array_equal(
            plan[:, groups] == 0, np.arange(len(plan))[:, None] == groups):
        raise ValueError('Invalid outer test membership')
    return take, dict(units=units[take], sessions=np.array(sessions), groups=groups,
                      labels=(labels[take] == PAIR[1]).astype(int), classes=np.array(PAIR), plan=plan)


def checked(store, aid, manifest, name):
    from src.artifacts.store import file_digest
    path = store.path('analyses', aid) / name
    if file_digest(path) != manifest['files'][name]:
        raise ValueError('Analysis checksum mismatch')
    return path


def check_source(rows, cohort, regions):
    test = cohort['test']
    if (test.dtype != bool or len(set(cohort['units'])) != len(test)
            or set(cohort['animals'][test]) & set(cohort['animals'][~test])):
        raise ValueError('Duplicate source unit or animal overlap')
    for i, j in enumerate(cohort['indices']):
        r, label = rows[j], cohort['labels'][i]
        if (j < 0 or r['unit_uid'] != cohort['units'][i] or r['subject_uid'] != cohort['animals'][i]
                or r['split'] != ('eval' if test[i] else 'pretrain') or r['brain_region'] not in regions
                or not r['firing_rate_hz'] > 0 or r['optotagging_cre_positive'] != 'True'
                or label not in PAIR or r['cell_type'] != label or r['optotagged_cell_type'] != label):
            raise ValueError('VB cohort mismatch')


def vb_features(source, cid, cohort):
    from scripts.compare_e10_visual_regions import REGIONS, read_dataset
    from src.artifacts.store import file_digest
    info = source.read('collections', cid, verify=False)
    rows, x, _, payloads = read_dataset(source, dict(collection_id=cid, recipe=info['recipe']),
                                       'allen_visual_behavior')
    root = source.path('collections', cid)
    for payload in payloads:
        if file_digest(root/payload['shard']/'embeddings.h5') != payload['published_hdf5_sha256']:
            raise ValueError('VB payload mismatch')
    check_source(rows, cohort, REGIONS)
    return x[cohort['indices']].astype(float), [p['metadata_sha256'] for p in payloads]


def transfer(x, labels, test, target, fit):
    """No target labels, fold statistics or threshold adjustment enter this function."""
    head = fit(x[~test], labels[~test], np.arange(2))
    margin = head.decision_function(target)
    calls = head.predict(target)
    if not np.isfinite(margin).all() or not np.array_equal(calls, margin > 0):
        raise ValueError('Unexpected binary cutoff')
    return calls, margin, head.predict(x[test])


def run(store, source, stage, args, entries, tagged, plan):
    from scripts.decode_pretrain_eval_cosmos import fit_logreg
    from sklearn.metrics import f1_score, roc_auc_score
    from src.artifacts.store import digest, write_json
    from threadpoolctl import threadpool_limits

    base, macro = [store.read('analyses', aid, verify=False) for aid in (args.base, args.macro)]
    with np.load(checked(store, args.base, base, 'VB_cell_type.npz'), allow_pickle=False) as f:
        cohort = dict(f)
    key = digest([cohort[k].tolist() for k in ('units', 'labels', 'animals', 'test')])
    if (macro['recipe']['parent'] != args.base or key != macro['recipe']['folds']['VB_cell_type']['cohort']
            or macro['recipe']['default_C'] != 1.):
        raise ValueError('Unmatched VB reference')
    test = cohort['test']
    labels = (cohort['labels'] == PAIR[1]).astype(int)
    vb_mice = set(cohort['animals'][~test])
    if {str(a).split('/')[-1] for a in vb_mice} & {r['subject_id'] for r in tagged.values()}:
        raise ValueError('Source animal appears in VC')
    take, target = test_cohort(tagged, plan)
    y, groups = target['labels'], target['groups']
    hist = [np.bincount(a).tolist() for a in (labels[~test], labels[test], y)]
    mice = [len(vb_mice), len(set(groups))]
    if hist != [[592, 24], [108, 11], [293, 195]] or mice != [26, 11]:
        raise ValueError(f'Unexpected population: {hist}, {mice}')
    reference = None
    rows, calls, margins, vb_calls = [], [], [], []
    with threadpool_limits(limits=1):
        for e in entries:
            cid = e['collection_id']
            x, vb_meta = vb_features(source, cid, cohort)
            vc, vc_meta = read_features(source, cid, tagged)
            if reference is not None and reference != (vb_meta, vc_meta):
                raise ValueError('Neuron or window drift')
            reference = vb_meta, vc_meta
            pred, margin, vb = transfer(x, labels, test, vc[take], fit_logreg)
            path = f"VB_cell_type_{args.run}_E{e['epoch']}/original_pred.npy"
            np.testing.assert_array_equal(vb, np.load(checked(store, args.macro, macro, path),
                                                       allow_pickle=False))
            rows.append(dict(**e, macro_f1=f1_score(y, pred, average='macro'),
                             auroc=roc_auc_score(y, margin),
                             vb_macro_f1=f1_score(labels[test], vb, average='macro')))
            calls.append(pred)
            margins.append(margin)
            vb_calls.append(vb)
            print('epoch', e['epoch'], 'VC macro F1', rows[-1]['macro_f1'], flush=True)
    with (stage/'curve.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(stage/'predictions.npz', **target, predictions=calls, margins=margins,
                        vb_predictions=vb_calls, vb_truth=labels[test])
    write_json(stage/'summary.json', dict(fits=len(rows), checkpoints=len(rows), classes=PAIR,
               vb_train=hist[0], vb_validation_check=hist[1], vc_test=hist[2],
               vb_train_mice=mice[0], vc_test_mice=mice[1], verified_vb_predictions=int(test.sum())*len(rows)))


def main():
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('store', 'output', 'inventory', 'run', 'collections-sha', 'labels', 'plan', 'base', 'macro'):
        parser.add_argument('--'+key, required=True)
    args = parser.parse_args()
    store, out = ArtifactStore(Path(args.store)), Path(args.output)
    out.mkdir(exist_ok=True, parents=True)
    if checksum(args.plan) != PLAN_SHA:
        raise ValueError('Different fold plan')
    plan = parse_plan(args.plan)
    tagged = read_labels(store, args.labels)
    path = store.root / args.inventory
    source = ArtifactStore(path.parent / 'artifacts')
    entries = inventory(source, path, args.run, args.collections_sha, 'joint')
    parents = [dict(kind='analyses', id=k) for k in (args.base, args.macro, args.labels)]
    parents.extend(dict(kind='collections', id=e['collection_id']) for e in entries)
    recipe = dict(operation='joint_vb_to_vc_lolcat_v1', run=args.run, entries=entries,
                  source=args.base, vb_reference=args.macro, target=args.labels, classes=PAIR,
                  published_split_sha256=SPLIT_SHA, folds=plan.tolist(),
                  probe='VB pretrain only. StandardScaler, balanced L2 logistic C=1, newton-cg.',
                  evaluation='Frozen zero cutoff. Pool published SST and VIP test folds. No VC selection.',
                  implementation=implementation_stamp(),
                  scripts={p: file_digest(Path(__file__).with_name(p)) for p in (
                      Path(__file__).name, 'evaluate_vc_lolcat.py', 'compare_e10_visual_regions.py',
                      'decode_pretrain_eval_cosmos.py')})
    write_json(out/'resolved.json', recipe)
    with store.build('analyses', recipe, 'Joint VB transfer to VC LOLCAT', parents) as (stage, aid):
        if stage is not None:
            run(store, source, stage, args, entries, tagged, plan)
    manifest = store.read('analyses', aid, verify=True)
    for name in manifest['files']:
        (out/name).write_bytes((store.path('analyses', aid)/name).read_bytes())
    write_json(out/'eden-result.json', dict(artifactId=aid, resolvedConfig='output/resolved.json',
                                           hashes=manifest['files']))
    print('Verified', aid, flush=True)


if __name__ == '__main__':
    main()
