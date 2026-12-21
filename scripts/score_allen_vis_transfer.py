"""Score archived six-area probes on held-out VB and VC, without fitting."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from scripts.compare_joint_cell_geometry import REGIONS, arrays, read_verified
from scripts.macro_geometry import MACRO, scores

OTHER = {'VB': 'VC', 'VC': 'VB'}
METHODS = ('original', 'C_only', 'threshold_only', 'tuned')


def pair_metrics(truth, values, classes):
    """Rank only the two true areas using their logit contrast and the source cutoff."""
    for i, j in combinations(range(len(classes)), 2):
        margin = values[:, j] - values[:, i]
        a, b = np.sort(margin[truth == i]), margin[truth == j]
        if not len(a) or not len(b):
            raise ValueError('Missing area')
        # Half credit for ties in ranking. Argmax chooses i on a decision tie.
        wins = np.searchsorted(a, b, side='left')
        wins_or_ties = np.searchsorted(a, b, side='right')
        yield dict(area_a=classes[i], area_b=classes[j],
                   auc=float((wins + wins_or_ties).mean() / (2*len(a))),
                   recall_a=float((a <= 0).mean()), recall_b=float((b > 0).mean()))


def evaluate(truth, pred):
    """Mean recall and macro F1, pooling held-out cells before averaging areas."""
    k = len(REGIONS)
    if pred.shape != truth.shape or pred.ndim != 1 or np.any((pred < 0) | (pred >= k)):
        raise ValueError('Invalid prediction vector')
    support = np.bincount(truth, minlength=k)
    if len(support) != k or not support.all():
        raise ValueError('Expected all six areas')
    hits = np.bincount(truth[pred == truth], minlength=k)
    calls = np.bincount(pred, minlength=k)
    return float(np.mean(hits / support)), float(np.mean(2 * hits / (support + calls)))


def cohort(store, base, recipe, d):
    from scripts.tune_inductive_joint import BASE
    from src.artifacts.store import digest

    name = d + '_region'
    data = arrays(read_verified(store, BASE, base, name + '.npz'))
    key = digest([data[k].tolist() for k in ('units', 'labels', 'animals', 'test')])
    if key != recipe['folds'][name]['cohort']:
        raise ValueError('Wrong region cohort')
    test, animals = data['test'], data['animals']
    if set(animals[test]) & set(animals[~test]):
        raise ValueError('Animal overlap')
    classes, y = np.unique(data['labels'], return_inverse=True)
    if set(classes) != REGIONS or set(data['labels'][~test]) != REGIONS:
        raise ValueError('Wrong class vocabulary')
    return data['indices'][test], y[test], np.unique(animals[test], return_inverse=True)[1]


def score_curves(store, base, macro, entries, out, tuning):
    from scripts.decode_scaling_logistic import table
    from scripts.tune_inductive_joint import matched_index, read_means
    from src.artifacts.store import ArtifactStore, write_json

    def archived(d, entry, method, suffix):
        sub = f"{d}_region_{entry['run_id']}_E{entry['epoch']}"
        return read_verified(store, MACRO, macro, f'{sub}/{method}{suffix}')

    methods = METHODS if tuning else ('original',)
    predictions, rows, pairs = {}, [], []
    checked = 0
    for target, other in OTHER.items():
        indices, truth, groups = cohort(store, base, macro['recipe'], target)
        animals = len(np.unique(groups))
        predictions[target + '_truth'] = truth
        if tuning:
            predictions[target + '_groups'] = groups
        reference = None
        for e in entries:
            if e['model'] not in (target, 'joint10'):
                continue
            joint = e['model'] == 'joint10'
            if joint:
                source_store = ArtifactStore(store.root / e['source'])
                index = matched_index(source_store, e['collection_id'], target)
                if not index or (reference is not None and reference != index):
                    raise ValueError('Joint evaluation units, splits or windows changed')
                reference = index
                query = read_means(source_store, e, target)[indices].astype(float)
            for source in ((target, other) if joint else (target,)):
                series = 'transferred' if source != target else ('joint' if joint else 'single')
                for method in methods:
                    head = arrays(archived(source, e, method, '.npz'))
                    if method in ('original', 'threshold_only') and float(head['C']) != 1:
                        raise ValueError('Unexpected regularization')
                    if method in ('original', 'C_only') and np.any(head['offsets']):
                        raise ValueError('Unexpected offsets')
                    key = dict(target=target, series=series, source=source, steps=e['steps'],
                               epoch=e['epoch'])
                    prefix = method + '_' if tuning else ''
                    if tuning:
                        key.update(method=method, C=float(head['C']))
                    if source == target:
                        pred = np.load(archived(target, e, method, '_pred.npy'), allow_pickle=False)
                    if joint:
                        # Both source heads used the same sorted class vocabulary.
                        values = scores(head, query, sorted(REGIONS))
                        if not np.isfinite(values).all() or values.shape != (len(truth), len(REGIONS)):
                            raise ValueError('Invalid scores')
                        calls = values.argmax(axis=1)
                        if source == target:
                            np.testing.assert_array_equal(calls, pred)
                            checked += 1
                        pred = calls
                        if tuning:
                            pairs.extend(dict(**key, **p) for p in pair_metrics(truth, values, sorted(REGIONS)))
                    ba, f1 = evaluate(truth, pred)
                    predictions[f"{prefix}{target}_{series}_E{e['epoch']}"] = pred.astype(np.uint8)
                    rows.append(dict(**key, balanced_accuracy=ba, macro_f1=f1, neurons=len(truth),
                                     animals=animals, run_id=e['run_id'], collection_id=e['collection_id']))
        print('Scored', target, len(truth), 'neurons from', animals, 'animals', flush=True)
    if checked != 82 * len(methods) or len(rows) != 230 * len(methods):
        raise ValueError('Incomplete probe comparison')
    if tuning:
        if len(pairs) != 2 * checked * 15:
            raise ValueError('Incomplete area pairs')
        table(out/'pairs.csv', pairs)
    table(out/'scores.csv', rows)
    np.savez_compressed(out/'predictions.npz', **predictions)
    write_json(out/'index.json', dict(classes=sorted(REGIONS), scores=len(rows),
                                      matched_joint_predictions=checked))


def main():
    from scripts.decode_original_regions import check_inventory
    from scripts.tune_inductive_joint import BASE
    from scripts.tune_original_macro import OPTIONS
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json
    from threadpoolctl import threadpool_limits

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--tuning', action='store_true', help='Compare four archived source-only selections and pairwise ranking')
    args = parser.parse_args()
    store, out = ArtifactStore(args.store), args.output
    out.mkdir(exist_ok=True, parents=True)
    parents = [dict(kind='analyses', id=a) for a in (BASE, MACRO)]
    base, macro = [store.read('analyses', p['id'], verify=False) for p in parents]
    pre = macro['recipe']
    if (pre['parent'] != BASE or pre['classifier'] != OPTIONS or pre['default_C'] != 1
            or 'StandardScaler' not in pre['scaler'] or pre['entries'] != base['recipe']['entries']):
        raise ValueError('Unexpected source probes')
    check_inventory(pre['entries'])
    entries = [e for e in pre['entries'] if e['model'] in (*OTHER, 'joint10')]
    joint = [e for e in entries if e['model'] == 'joint10']
    if sorted(e['epoch'] for e in joint) != list(range(1, 42)):
        raise ValueError('Incomplete joint checkpoints')
    recipe = dict(operation='allen_six_area_default_transfer_v1', parents=parents, entries=entries,
                  probe='original', scaler=pre['scaler'], classifier=OPTIONS, C=1, areas=sorted(REGIONS),
                  transfer='Use the opposite Allen source scaler and head at the same joint checkpoint',
                  script=file_digest(Path(__file__)), implementation=implementation_stamp())
    if args.tuning:
        recipe.update(operation='allen_six_area_source_tuning_transfer_v1', probe=list(METHODS),
                      C='From each archived probe', selection=pre['selection'], grid=pre['grid'],
                      ranking='Each pair of areas, signed logit difference on the two classes, half credit for ties')
    write_json(out/'resolved.json', recipe)
    deps = parents + [dict(kind='collections', id=e['collection_id']) for e in joint]
    with store.build('analyses', recipe, 'Frozen VB and VC visual-area transfer curves', deps) as (stage, aid):
        if stage is not None:
            with threadpool_limits(limits=1):
                score_curves(store, base, macro, entries, stage, args.tuning)
    manifest = store.read('analyses', aid, verify=True)
    for name in manifest['files']:
        (out/name).write_bytes((store.path('analyses', aid)/name).read_bytes())
    write_json(out/'eden-result.json', dict(artifactId=aid, resolvedConfig='output/resolved.json',
                                           hashes=manifest['files']))
    print('Verified', aid, flush=True)


if __name__ == '__main__':
    main()
