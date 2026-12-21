"""Score the original joint VB and VC SST/VIP directions on two VC label sets.

The released labels are test-only. Use the archived fitted probes on raw encoder
means, with no target fitting, checkpoint selection or recalibration.
"""
import argparse
import csv
from pathlib import Path
from urllib.parse import unquote

import numpy as np

from scripts.evaluate_vc_lolcat import SPLIT_SHA, inventory, read_features, read_labels
from scripts.transfer_vb_lolcat import PAIR, checked, vb_features


SOURCES = ('VB', 'VC')


def probe(head):
    """Recover class parameters and the normalized VIP minus SST contrast."""
    w, b = head['coef'], head['intercept']
    labels = list(head['classes'])
    if len(w) == 1:
        w = np.vstack((np.zeros_like(w), w))
        b = np.r_[0., b]
    b = b + head['offsets']
    if w.shape[0] != len(labels) or b.shape != (len(labels),):
        raise ValueError('Wrong class count')
    i, j = [labels.index(k) for k in PAIR]
    delta = w[j] - w[i]
    scale = np.linalg.norm(delta)
    if not np.isfinite(scale) or scale < 1e-14:
        raise ValueError('Degenerate contrast')
    return w, b, delta/scale, (b[j]-b[i])/scale


def project(head, x, native=False):
    w, b, axis, shift = probe(head)
    if native:
        calls = head['classes'][(x @ w.T + b).argmax(1)]
        np.testing.assert_array_equal(calls, head['predictions'])
    return x @ axis + shift


def rank(y, scores):
    if not np.isfinite(scores).all() or set(y) != {0, 1} or y.shape != scores.shape:
        raise ValueError('Invalid binary ranking input')
    left, right = np.sort(scores[y == 0]), scores[y == 1]
    lo = np.searchsorted(left, right, 'left')
    hi = np.searchsorted(left, right, 'right')
    return float((lo + .5*(hi-lo)).mean()/len(left))


def read_cohort(store, args, base, tuned, dataset):
    from src.artifacts.store import digest
    tag = dataset+'_cell_type'
    with np.load(checked(store, args.base, base, tag+'.npz'), allow_pickle=False) as f:
        data = dict(f)
    key = digest([data[k].tolist() for k in ('units', 'labels', 'animals', 'test')])
    if key != tuned['recipe']['folds'][tag]['cohort']:
        raise ValueError('Archived training population changed')
    test, animals = data['test'], data['animals']
    if test.dtype != bool or set(animals[test]) & set(animals[~test]):
        raise ValueError('Training and test animal overlap')
    return data


def vc_union(store, version, archived):
    """Join the archived optotag test rows and all published held-out labels once."""
    from scripts.compare_e10_visual_regions import REGIONS
    tagged = read_labels(store, version)
    info = store.read('analyses', version, verify=False)
    with checked(store, version, info, 'labels.csv').open(newline='') as f:
        records = {r['unit_id']: r for r in csv.DictReader(f)}
    old = []
    test = archived['test']
    union = tagged.copy()
    for unit, label in zip(archived['units'][test], archived['labels'][test]):
        fields = unquote(unit).split('/')
        uid = fields[-1]
        row = records[uid]
        if (fields[1] != row['session_id'] or row['optotagged_cell_type'] != label
                or row['ecephys_structure_acronym'] not in REGIONS or uid in old):
            raise ValueError('Archived test label join failed')
        union[uid] = row
        old.append(uid)
    published = [u for u in sorted(tagged) if tagged[u]['old_lolcat_celltype'] in PAIR]
    sessions = sorted({r['session_id'] for r in tagged.values()})
    y = np.array([PAIR.index(tagged[u]['old_lolcat_celltype']) for u in published])
    groups = np.array([sessions.index(tagged[u]['session_id']) for u in published])
    six = np.array([tagged[u]['ecephys_structure_acronym'] in REGIONS for u in published])
    for u in set(published) & set(old):
        if tagged[u]['old_lolcat_celltype'] != tagged[u]['optotagged_cell_type']:
            raise ValueError('Label disagreement on shared unit')
    indices = {u: i for i, u in enumerate(sorted(union))}
    return (union, [indices[u] for u in old], [indices[u] for u in published],
            dict(units=np.array(published), labels=y, groups=groups, six=six,
                 overlap=np.isin(published, old), archived_units=np.array(old)))


def run(store, source, stage, args, entries, base, tuned):
    from src.artifacts.store import write_json
    from threadpoolctl import threadpool_limits
    data = {d: read_cohort(store, args, base, tuned, d) for d in SOURCES}
    union, original, release, target = vc_union(store, args.labels, data['VC'])
    y, six = target['labels'], target['six']
    labels = {d: a['labels'][a['test']] for d, a in data.items()}
    masks = {d: np.isin(labels[d], PAIR) for d in SOURCES}
    truth = {d: (labels[d][masks[d]] == PAIR[1]).astype(int) for d in SOURCES}
    groups = {d: np.unique(a['animals'][a['test']][masks[d]], return_inverse=True)[1]
              for d, a in data.items()}
    sets = dict(VB=truth['VB'], VC_original=truth['VC'], VC_six=y[six], VC_all=y)
    reference, rows = None, []
    margins = {k: [] for k in sets}
    with threadpool_limits(limits=1):
        for e in entries:
            cid = e['collection_id']
            vb, a = vb_features(source, cid, data['VB'])
            vc, b = read_features(source, cid, union)
            if reference is not None and reference != (a, b):
                raise ValueError('Unit or window drift')
            reference = a, b
            x = dict(VB=vb[data['VB']['test']], VC=vc[original])
            for d in SOURCES:
                name = f"{d}_cell_type_E{e['epoch']:02d}/tuned.npz"
                with np.load(checked(store, args.tuned, tuned, name), allow_pickle=False) as f:
                    head = dict(f)
                np.testing.assert_array_equal(head['classes'], np.unique(data[d]['labels']))
                archived = {k: project(head, x[k], native=k == d)[masks[k]] for k in SOURCES}
                scores = project(head, vc[release])
                np.testing.assert_allclose(scores[six], project(head, vc[release][six]), atol=1e-10)
                values = dict(VB=archived['VB'], VC_original=archived['VC'],
                              VC_six=scores[six], VC_all=scores)
                for k, margin in values.items():
                    margins[k].append(margin)
                    rows.append(dict(**e, source=d, target=k, C=float(head['C']),
                                     auroc=rank(sets[k], margin)))
            print('verified epoch', e['epoch'], flush=True)
    with (stage/'curve.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    arrays = {k: np.array(v).reshape(len(entries), len(SOURCES), -1) for k, v in margins.items()}
    np.savez_compressed(stage/'predictions.npz', **target, **arrays, sources=SOURCES,
                        vb_labels=truth['VB'], vb_groups=groups['VB'],
                        original_labels=truth['VC'], original_groups=groups['VC'],
                        original_units=target['archived_units'][masks['VC']])
    write_json(stage/'summary.json', dict(checkpoints=len(entries), sources=SOURCES,
               class_counts={k: np.bincount(v).tolist() for k, v in sets.items()},
               order=PAIR, comparisons=len(rows), fits=0,
               verified_native_predictions=sum(map(len, labels.values()))*len(entries)))


def main():
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('store', 'output', 'inventory', 'run', 'collections-sha', 'labels', 'base', 'tuned'):
        parser.add_argument('--'+key, required=True)
    args = parser.parse_args()
    store, out = ArtifactStore(Path(args.store)), Path(args.output)
    out.mkdir(exist_ok=True, parents=True)
    path = store.root / args.inventory
    source = ArtifactStore(path.parent / 'artifacts')
    entries = inventory(source, path, args.run, args.collections_sha, 'joint')
    base, tuned = [store.read('analyses', k, verify=False) for k in (args.base, args.tuned)]
    r = tuned['recipe']
    if (r['parent'] != args.base or r['run_id'] != args.run or r['cell_logistic']['class_weight'] is not None
            or r['operation'] != 'inductive_joint_probe_tuning_v1' or len(r['entries']) != len(entries)):
        raise ValueError('Unexpected source probe protocol')
    for e, ref in zip(entries, r['entries']):
        if any(v != ref[k] for k, v in e.items()) or (store.root/ref['source']).resolve() != source.root.resolve():
            raise ValueError('Different checkpoint or embedding store')
    recipe = dict(operation='joint_lolcat_archived_ranking_v1', entries=entries, run=args.run,
                  base=args.base, heads=args.tuned, labels=args.labels, published_split_sha256=SPLIT_SHA,
                  ranking='Raw means and unit VIP minus SST directions from archived tuned VB and VC heads. '
                          'Pool test neurons, half credit for ties. No refitting or threshold selection.',
                  implementation=implementation_stamp(), scripts={p: file_digest(Path(__file__).with_name(p))
                      for p in (Path(__file__).name, 'transfer_vb_lolcat.py',
                                'evaluate_vc_lolcat.py', 'compare_e10_visual_regions.py')})
    parents = [dict(kind='analyses', id=k) for k in (args.base, args.tuned, args.labels)]
    parents.extend(dict(kind='collections', id=e['collection_id']) for e in entries)
    write_json(out/'resolved.json', recipe)
    with store.build('analyses', recipe, 'Original joint probe directions on VC LOLCAT', parents) as (stage, aid):
        if stage is not None:
            run(store, source, stage, args, entries, base, tuned)
    manifest = store.read('analyses', aid, verify=True)
    for name in manifest['files']:
        (out/name).write_bytes((store.path('analyses', aid)/name).read_bytes())
    write_json(out/'eden-result.json', dict(artifactId=aid, resolvedConfig='output/resolved.json',
                                           hashes=manifest['files']))
    print('Verified', aid, flush=True)


if __name__ == '__main__':
    main()
