"""One-vs-rest area rankings from six fixed multinomial probes at joint E41.

Score each held-out dataset with the same six fits. Pool training rows without
resampling. Use the log odds of each softmax probability to preserve ranking
even if probabilities round to 0 or 1. Missing test classes have no AUROC.
"""
import argparse
from pathlib import Path

import numpy as np

from scripts.macro_geometry import MACRO
from scripts.probe_pooled_allen_ibl import AREAS, IBL_REFERENCE, cohorts, measures

TARGETS = ('VC', 'VB', 'IBL')
SOURCES = ('VB', 'VC', 'IBL', 'VB+VC', 'VB+IBL', 'VC+IBL')


def log_odds(logits):
    if logits.ndim != 2 or logits.shape[1] != len(AREAS) or not np.isfinite(logits).all():
        raise ValueError('Invalid area logits')
    return np.column_stack([logits[:, j] - np.logaddexp.reduce(
        np.delete(logits, j, axis=1), axis=1) for j in range(len(AREAS))])


def auc(y, scores):
    """Probability a random positive outranks a random negative, half credit for ties."""
    if y.dtype != bool or y.ndim != 1 or scores.shape != y.shape or not np.isfinite(scores).all():
        raise ValueError('Expected paired binary outcomes and finite scores')
    pos, neg = scores[y], np.sort(scores[~y])
    if not len(pos) or not len(neg):
        return None
    return float(np.mean(neg.searchsorted(pos, 'left') + neg.searchsorted(pos, 'right'))
                 / (2 * len(neg)))


def summarize(truth, groups, logits):
    if truth.shape != groups.shape or len(logits) != len(truth):
        raise ValueError('Mismatched evaluation rows')
    odds = log_odds(logits)
    calls = logits.argmax(axis=1)
    _, metrics = measures(truth, calls)
    results = []
    for j, area in enumerate(AREAS):
        positive = truth == j
        results.append(dict(area=area, positives=int(positive.sum()), negatives=int((~positive).sum()),
                            positive_mice=len(np.unique(groups[positive])),
                            negative_mice=len(np.unique(groups[~positive])),
                            auc=auc(positive, odds[:, j])))
    observed = [r['auc'] for r in results if r['auc'] is not None]
    metrics.update(observed_areas=len(observed), mean_ovr=np.mean(observed) if observed else None)
    return results, metrics


def train_rows(source, data, features):
    if source not in SOURCES:
        raise ValueError('Unsupported training set')
    datasets = source.split('+')
    def selected(values):
        return np.concatenate([values[d][~data[d]['test']] for d in datasets])
    x = selected(features)
    y = selected({d: data[d]['y'] for d in datasets})
    groups = selected({d: data[d]['animals'] for d in datasets})
    heldout = set().union(*(set(c['animals'][c['test']]) for c in data.values()))
    if set(groups) & heldout or set(y) != set(range(len(AREAS))):
        raise ValueError('Training leakage or missing source area')
    return x, y, groups


def final_entries(entries):
    """Return the last single-dataset checkpoint per dataset, including IBL E50."""
    return {d: max((e for e in entries if e['model'] == d), key=lambda e: e['steps'])
            for d in TARGETS}


def comparisons(single):
    if single:
        return [(d, (d,)) for d in TARGETS]
    return [(s, TARGETS) for s in SOURCES]


def run(data, features, stage, single=False):
    from sklearn.preprocessing import StandardScaler
    from scripts.decode_scaling_logistic import table
    from scripts.tune_original_macro import fit

    rows, totals = [], []
    plan = comparisons(single)
    saved = dict(classes=np.array(AREAS), sources=np.array([s for s, _ in plan]))
    for d, c in data.items():
        saved[d + '_truth'] = c['y'][c['test']]
        saved[d + '_groups'] = np.unique(c['animals'][c['test']], return_inverse=True)[1]
    for source, targets in plan:
        x, y, groups = train_rows(source, data, features)
        scaler = StandardScaler().fit(x)
        head = fit(scaler.transform(x), y, 1.)
        np.testing.assert_array_equal(head.classes_, np.arange(len(AREAS)))
        for d in targets:
            query = features[d][data[d]['test']]
            logits = head.decision_function(scaler.transform(query))
            saved[source + '_to_' + d] = logits
            mice = saved[d + '_groups']
            results, metrics = summarize(saved[d + '_truth'], mice, logits)
            key = dict(source=source, target=d, includes_target=d in source.split('+'),
                       train_cells=len(y), train_mice=len(np.unique(groups)),
                       test_cells=len(query), test_mice=len(np.unique(mice)))
            rows.extend(dict(**key, **r) for r in results)
            totals.append(dict(**key, **metrics))
        print('Scored', source, 'on', targets, flush=True)
    table(stage / 'ovr.csv', rows)
    table(stage / 'summary.csv', totals)
    np.savez_compressed(stage / 'scores.npz', **saved)


def main():
    from threadpoolctl import threadpool_limits
    from scripts.decode_original_regions import check_inventory
    from scripts.tune_inductive_joint import BASE, matched_index, read_means
    from scripts.tune_original_macro import OPTIONS
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--single-final', action='store_true',
                        help='Fit and score within each final single-dataset encoder only')
    args = parser.parse_args()
    store, out = ArtifactStore(args.store), args.output
    out.mkdir(exist_ok=True, parents=True)
    parents = [dict(kind='analyses', id=a) for a in (BASE, MACRO, IBL_REFERENCE)]
    base, macro, prior = [store.read('analyses', p['id'], verify=False) for p in parents]
    pre = macro['recipe']
    if (pre['parent'] != BASE or pre['classifier'] != OPTIONS or pre['default_C'] != 1
            or 'StandardScaler' not in pre['scaler'] or pre['entries'] != base['recipe']['entries']
            or prior['recipe']['regions'] != AREAS):
        raise ValueError('Unexpected classifier, region map or baseline')
    check_inventory(pre['entries'])
    entry, = [e for e in pre['entries'] if e['model'] == 'joint10' and e['epoch'] == 41]
    if entry['collection_id'] not in [e['collection_id'] for e in prior['recipe']['entries']]:
        raise ValueError('IBL reference uses a different collection')
    singles = final_entries(pre['entries']) if args.single_final else {}
    recipe = dict(operation='joint_vis_multiclass_ovr_v1', parents=parents, entry=entry,
                  classes=AREAS, sources=SOURCES, targets=TARGETS, classifier=dict(OPTIONS, C=1.),
                  pooling='All training cells of selected datasets, one training-only StandardScaler',
                  ranking='softmax class log odds vs all other observed labels, half credit for ties',
                  script=file_digest(Path(__file__)), implementation=implementation_stamp())
    deps = parents + [dict(kind='collections', id=entry['collection_id'])]
    title = 'Joint VIS one-vs-rest transfer'
    if singles:
        recipe.update(operation='single_final_vis_multiclass_ovr_v1', entries=singles,
                      cohort_reference=recipe.pop('entry'), sources=TARGETS,
                      comparison='same source and target in each single-dataset encoder')
        deps.extend(dict(kind='collections', id=e['collection_id']) for e in singles.values())
        title = 'Single-dataset VIS one-vs-rest baselines'
    write_json(out / 'resolved.json', recipe)
    with store.build('analyses', recipe, title, deps) as (stage, aid):
        if stage is not None:
            data, _ = cohorts(store, base, macro, prior, entry)
            package = ArtifactStore(store.root / entry['source'])
            features = {}
            for d, c in data.items():
                reference = matched_index(package, entry['collection_id'], d)
                if not reference:
                    raise ValueError('Missing dataset')
                chosen, source = entry, package
                if singles:
                    chosen = singles[d]
                    source = ArtifactStore(store.root / chosen['source'])
                    if matched_index(source, chosen['collection_id'], d) != reference:
                        raise ValueError(f'Unmatched units, splits or windows for {d}')
                features[d] = read_means(source, chosen, d)[c['indices']].astype(float)
            with threadpool_limits(limits=4):
                run(data, features, stage, single=args.single_final)
    manifest = store.read('analyses', aid, verify=True)
    for name in manifest['files']:
        (out / name).write_bytes((store.path('analyses', aid) / name).read_bytes())
    write_json(out / 'eden-result.json', dict(artifactId=aid, resolvedConfig='output/resolved.json',
                                               hashes=manifest['files']))
    print('Verified', aid, flush=True)


if __name__ == '__main__':
    main()
