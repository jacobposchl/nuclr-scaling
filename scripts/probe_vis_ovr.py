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


TUNE_PLAN = {'VC': ('VC', 'VB'), 'VB': ('VC', 'VB'), 'IBL': ('VC', 'VB'),
             'VB+IBL': ('VC',), 'VC+IBL': ('VB',)}


FIXED_CS = (1e-4, 1e-3, 1e-2, 1e-1, 1.)
SCALE_CS = (1., .01)
PERCENT = (10, 25, 50, 75)
SEEDS = tuple(range(20261221, 20261241))


def mouse_draws(labels, groups, seed, percentages=PERCENT):
    """Nested whole-mouse draws, requiring all six areas in the smallest subset."""
    mice = np.unique(groups)
    sizes = [int(np.ceil(len(mice) * p / 100)) for p in percentages]
    if not sizes or sizes != sorted(set(sizes)) or not 0 < sizes[0] <= sizes[-1] < len(mice):
        raise ValueError('Invalid mouse fractions')
    rng = np.random.default_rng(seed)
    for attempt in range(1, 10001):
        order = rng.permutation(mice)
        if len(np.unique(labels[np.isin(groups, order[:sizes[0]])])) == len(AREAS):
            break
    else:
        raise ValueError('Could not cover all areas in the smallest subset')
    for p, n in zip(percentages, sizes):
        yield p, np.flatnonzero(np.isin(groups, order[:n])), attempt


def matched_remainder(labels, ibl_labels, seed):
    """Remove an IBL-sized stratum from each Allen area without replacement."""
    keep = np.ones(len(labels), dtype=bool)
    rng = np.random.default_rng(seed)
    for i in range(len(AREAS)):
        candidates = np.flatnonzero(labels == i)
        n = np.count_nonzero(ibl_labels == i)
        if n >= len(candidates):
            raise ValueError('Too few Allen training cells for a matched swap')
        keep[rng.choice(candidates, n, replace=False)] = False
    idx = np.flatnonzero(keep)
    np.testing.assert_array_equal(np.bincount(labels[idx]) + np.bincount(ibl_labels),
                                  np.bincount(labels))
    return idx


def samples(train, scale, seeds=SEEDS):
    """Indices are relative to their own dataset's training rows."""
    full = {d: np.arange(len(a[1])) for d, a in train.items()}
    for source in TUNE_PLAN:
        yield 'full', source, 100, -1, 0, tuple(full[d] for d in source.split('+'))
    if not scale:
        return
    for seed in seeds:
        for j, d in enumerate(TARGETS):
            _, y, mice = train[d]
            fractions = PERCENT[1:] if d == 'IBL' else PERCENT
            for pct, idx, tries in mouse_draws(y, mice, [seed, j], fractions):
                yield 'mice', d, pct, seed, tries, (idx,)
                if d != 'IBL':
                    yield 'mice', d+'+IBL', pct, seed, tries, (idx, full['IBL'])
            if d != 'IBL':
                keep = matched_remainder(y, train['IBL'][1], [seed, j, 1])
                yield 'remainder', d, 0, seed, 0, (keep,)
                yield 'swap', d+'+IBL', 0, seed, 0, (keep, full['IBL'])


def run_sweep(data, features, stage, scale):
    """Fixed-C fits only. Test labels are used exclusively for evaluation."""
    from concurrent.futures import ThreadPoolExecutor
    from sklearn.preprocessing import StandardScaler
    from scripts.decode_scaling_logistic import table
    from scripts.tune_original_macro import fit

    train = {d: train_rows(d, data, features) for d in TARGETS}
    cs = SCALE_CS if scale else FIXED_CS
    saved = dict(classes=np.array(AREAS), C=np.array(cs))
    query = {}
    for d in ('VC', 'VB'):
        test = data[d]['test']
        query[d] = features[d][test]
        saved[d + '_truth'] = data[d]['y'][test]
        saved[d + '_groups'] = np.unique(data[d]['animals'][test], return_inverse=True)[1]

    def evaluate(task):
        arm, source, pct, seed, tries, subsets = task
        domains = source.split('+')
        def collect(j):
            return np.concatenate([train[d][j][idx] for d, idx in zip(domains, subsets)])
        x, y, groups = [collect(j) for j in range(3)]
        if set(y) != set(range(len(AREAS))):
            raise ValueError('Missing source area')
        scaler = StandardScaler().fit(x)
        design = scaler.transform(x)
        targets = TUNE_PLAN[source]
        tests = {d: scaler.transform(query[d]) for d in targets}
        rows, scores = [], {d: [] for d in targets}
        for c in cs:
            head = fit(design, y, c)
            np.testing.assert_array_equal(head.classes_, np.arange(len(AREAS)))
            for d in targets:
                logits = head.decision_function(tests[d])
                truth, mice = saved[d + '_truth'], saved[d + '_groups']
                detail, summary = summarize(truth, mice, logits)
                if summary['observed_areas'] != len(AREAS):
                    raise ValueError('Missing test area')
                if arm == 'full':
                    scores[d].append(logits)
                matrix, _ = measures(truth, logits.argmax(1))
                row = dict(arm=arm, source=source, target=d, C=c, percent=pct, seed=seed,
                           attempts=tries, train_cells=len(y), train_mice=len(np.unique(groups)),
                           base_cells=len(subsets[0]), base_mice=len(np.unique(train[domains[0]][2][subsets[0]])),
                           test_cells=len(truth), test_mice=len(np.unique(mice)),
                           iterations=int(head.n_iter_.max()), **summary)
                row.update({'auc_'+a['area']: a['auc'] for a in detail})
                row.update({'n_'+area: n for area, n in zip(AREAS, np.bincount(y))})
                row.update({f'cm_{i}_{j}': matrix[i, j] for i, j in np.ndindex(matrix.shape)})
                rows.append(row)
        return rows, {source + '_to_' + d: np.stack(z) for d, z in scores.items() if z}

    rows = []
    with ThreadPoolExecutor(max_workers=4 if scale else 1) as pool:
        for i, (results, predictions) in enumerate(pool.map(evaluate, samples(train, scale))):
            rows.extend(results)
            saved.update(predictions)
            if (i+1) % 5 == 0:
                print('Completed training subsets', i+1, flush=True)
    table(stage / 'scores.csv', rows)
    np.savez_compressed(stage / 'predictions.npz', **saved)


def source_folds(source, plans, y, groups):
    """Join precomputed animal folds in train_rows order, keeping both domains in each fold."""
    parts = []
    for d in source.split('+'):
        labels, animals, fold = plans[d]
        if (fold.shape != labels.shape or animals.shape != labels.shape
                or set(fold) != {0, 1, 2}):
            raise ValueError('Expected three aligned validation folds per domain')
        for j in range(3):
            if set(labels[fold != j]) != set(range(len(AREAS))):
                raise ValueError('Missing area in a training fold')
        parts.append((labels, animals, fold))
    labels, animals, folds = [np.concatenate(v) for v in zip(*parts)]
    np.testing.assert_array_equal(y, labels)
    np.testing.assert_array_equal(groups, animals)
    for j in range(3):
        if set(groups[folds == j]) & set(groups[folds != j]):
            raise ValueError('Animal leakage between training and validation')
    return folds


def tuning_folds(dataset, labels, mice):
    """IBL VISal occurs in two mice. Require all areas in train, pool validation."""
    if dataset != 'IBL':
        from scripts.tune_inductive_joint import region_folds
        return region_folds(labels, mice)
    from sklearn.model_selection import StratifiedGroupKFold
    for seed in range(42, 1042):
        cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
        folds = np.full(len(labels), -1, dtype=int)
        for i, (_, valid) in enumerate(cv.split(np.zeros(len(labels)), labels, mice)):
            folds[valid] = i
        if all(set(labels[folds != j]) == set(range(len(AREAS))) for j in range(3)):
            return folds, seed
    raise ValueError('No three-way animal split with all six training areas')


def run_tuning(data, features, stage):
    from tempfile import TemporaryDirectory
    from scripts.decode_scaling_logistic import table
    from scripts.tune_original_macro import predict, train

    saved = dict(classes=np.array(AREAS))
    plans, grid_rows, rows = {}, [], []
    for d, c in data.items():
        train_mask = ~c['test']
        labels, mice = c['y'][train_mask], c['animals'][train_mask]
        folds, seed = tuning_folds(d, labels, mice)
        plans[d] = labels, mice, folds
        saved[d + '_train_folds'] = folds
        saved[d + '_train_groups'] = np.unique(mice, return_inverse=True)[1]
        saved[d + '_train_labels'] = labels
        saved[d + '_fold_seed'] = seed
        if d in ('VC', 'VB'):
            saved[d + '_truth'] = c['y'][c['test']]
            saved[d + '_groups'] = np.unique(c['animals'][c['test']], return_inverse=True)[1]

    for source, targets in TUNE_PLAN.items():
        x, y, groups = train_rows(source, data, features)
        folds = source_folds(source, plans, y, groups)
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            max_iter = train(x, y, folds, folder)
            with np.load(folder / 'selection.npz') as cv:
                for j, c in enumerate(cv['C']):
                    grid_rows.append(dict(source=source, C=float(c), raw_f1=cv['raw'][j],
                                          tuned_f1=cv['adjusted'][j],
                                          **dict(zip(AREAS, cv['offsets'][j]))))
            for method in ('original', 'C_only', 'threshold_only', 'tuned'):
                head = folder / (method + '.npz')
                with np.load(head) as params:
                    offsets = params['offsets']
                for d in targets:
                    test_x = features[d][data[d]['test']]
                    calls, c, cv_f1 = predict(head, test_x)
                    truth = saved[d + '_truth']
                    _, scores = measures(truth, calls)
                    saved[f'{method}_{source}_to_{d}'] = calls.astype(np.uint8)
                    rows.append(dict(source=source, target=d, method=method, C=c,
                                     train_cells=len(y), train_mice=len(np.unique(groups)),
                                     test_cells=len(truth), cv_f1=cv_f1, max_iter=max_iter,
                                     macro_f1=scores['observed_f1'], **dict(zip(AREAS, offsets))))
        print('Selected and scored', source, flush=True)
    table(stage / 'scores.csv', rows)
    table(stage / 'grid.csv', grid_rows)
    np.savez_compressed(stage / 'predictions.npz', **saved)


def main():
    from threadpoolctl import threadpool_limits
    from scripts.decode_original_regions import check_inventory
    from scripts.tune_inductive_joint import BASE, matched_index, read_means
    from scripts.tune_original_macro import OPTIONS
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--single-final', action='store_true',
                      help='Fit and score within each final single-dataset encoder only')
    mode.add_argument('--tune-allen', action='store_true',
                      help='Select C and score offsets on source mice for held-out VC and VB')
    mode.add_argument('--fixed-sweep', action='store_true', help='Score every fixed C without offsets')
    mode.add_argument('--scale', action='store_true', help='Nested source mouse subsets and IBL swaps')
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
    if args.fixed_sweep or args.scale:
        title = 'Joint VIS source training size' if args.scale else 'Joint VIS fixed C sweep'
        recipe.update(operation='joint_vis_scale_v1' if args.scale else 'joint_vis_fixed_c_v1',
                      sources=list(TUNE_PLAN), targets=['VC', 'VB'], comparisons=TUNE_PLAN,
                      grid=SCALE_CS if args.scale else FIXED_CS, classifier=OPTIONS,
                      selection='None. Class argmax with fitted intercept, no offsets.')
        if args.scale:
            recipe.update(seeds=SEEDS, percentages=PERCENT, ibl_only_percentages=PERCENT[1:],
                          pooling='One training-only StandardScaler per subset, all selected cells',
                          sampling='Nested whole mice rounded up, smallest subset covers all areas. '
                                   'Pooled probes use the same Allen subsets plus all training IBL. '
                                   'Matched arm replaces Allen cells with IBL one for one by area.')
    if args.tune_allen:
        from scripts.tune_inductive_joint import GRID
        title = 'Joint VIS macro F1 with source-only C and offset tuning'
        recipe.pop('ranking')
        recipe.update(operation='joint_vis_source_tuning_v1', sources=list(TUNE_PLAN),
                      targets=['VC', 'VB'], comparisons=TUNE_PLAN, classifier=OPTIONS,
                      default_C=1., grid=GRID,
                      folds='Three stratified animal folds per source dataset, joined by fold index',
                      selection='Pooled source out-of-fold macro F1, three sweeps of class offsets '
                                'per C, smaller C wins ties')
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
            with threadpool_limits(limits=1 if args.scale else 4):
                if args.fixed_sweep or args.scale:
                    run_sweep(data, features, stage, args.scale)
                elif args.tune_allen:
                    run_tuning(data, features, stage)
                else:
                    run(data, features, stage, single=args.single_final)
    manifest = store.read('analyses', aid, verify=True)
    for name in manifest['files']:
        (out / name).write_bytes((store.path('analyses', aid) / name).read_bytes())
    write_json(out / 'eden-result.json', dict(artifactId=aid, resolvedConfig='output/resolved.json',
                                               hashes=manifest['files']))
    print('Verified', aid, flush=True)


if __name__ == '__main__':
    main()
