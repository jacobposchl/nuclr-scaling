"""Six-area Allen probes on held-out IBL animals in the joint 10M space.

Fit on the combined Allen training rows, with one scaler and balanced weights
per training sample. Compare with archived single-source probes and a separate
IBL training-only control. At two epochs, match total labels and area counts
across the three Allen sources using paired, nested samples without replacement.
All six predictions compete. Average recall and F1 over observed areas only.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from scripts.compare_joint_cell_geometry import REGIONS, arrays, read_verified
from scripts.macro_geometry import MACRO

IBL_REFERENCE = '41c5b33baf7df7cc69414b868c9d268eff94731f99065763d7d0b6282a0f36a0'
AREAS = sorted(REGIONS)
ALLEN = ('VB', 'VC')
POOLED = 'VB+VC'
EPOCHS = (14, 41)
QUOTAS = (16, 64, 256, 1024)
SEEDS = tuple(range(20261221, 20261241))


def codes(labels):
    mapping = {name: i for i, name in enumerate(AREAS)}
    return np.array([mapping[name] for name in labels], dtype=int)


def ibl_cohort(rows, archive):
    """Recover layer-to-area mapping from the prior six-area job, indexed by unit ID."""
    lookup = {str(row['unit_uid']): i for i, row in enumerate(rows)}
    if len(lookup) != len(rows):
        raise ValueError('Duplicate IBL units')
    data = {k: np.concatenate([archive[f'{s}_{k}'] for s in ('pretrain', 'heldout')])
            for k in ('units', 'labels', 'animals')}
    data['indices'] = np.array([lookup[u] for u in data['units']])
    data['test'] = np.arange(len(data['units'])) >= len(archive['pretrain_units'])
    if len(set(data['units'])) != len(data['units']):
        raise ValueError('Repeated archived IBL unit')
    for i, index in enumerate(data['indices']):
        row = rows[index]
        if (str(row['subject_uid']) != data['animals'][i] or not row['firing_rate_hz'] > 0
                or row['split'] != ('eval' if data['test'][i] else 'pretrain')):
            raise ValueError('IBL unit, animal or split mismatch')
    return data


def check_cohorts(data):
    seen = set()
    for d, c in data.items():
        train, test, animals = ~c['test'], c['test'], c['animals']
        if (seen.intersection(animals) or set(animals[train]) & set(animals[test])
                or len(np.unique(c['indices'])) != len(test)):
            raise ValueError('Cohorts overlap')
        seen.update(animals)
        if set(c['labels'][train]) != REGIONS:
            raise ValueError('Missing training area')
        c['y'] = codes(c['labels'])
    test = data['IBL']['test']
    if (np.flatnonzero(np.bincount(data['IBL']['y'][test])).tolist() != [0, 1, 3, 5]
            or not all(set(data[d]['labels'][data[d]['test']]) == REGIONS for d in ALLEN)):
        raise ValueError('Unexpected held-out area coverage')


def cohorts(store, base, macro, prior, entry):
    from scripts.decode_scaling_logistic import load
    from scripts.tune_inductive_joint import BASE
    from src.artifacts.store import ArtifactStore, digest

    data = {}
    for d in ALLEN:
        name = f'{d}_region'
        c = data[d] = arrays(read_verified(store, BASE, base, name + '.npz'))
        key = digest([c[k].tolist() for k in ('units', 'labels', 'animals', 'test')])
        if key != macro['recipe']['folds'][name]['cohort']:
            raise ValueError('Wrong Allen cohort')
    saved = arrays(read_verified(store, IBL_REFERENCE, prior, 'predictions.npz'))
    rows, _, windows, _ = load(ArtifactStore(store.root / entry['source']), entry, 'IBL', False)
    c = data['IBL'] = ibl_cohort(rows, saved)
    fields = ('unit_uid', 'subject_uid', 'session_id', 'split', 'brain_region', 'firing_rate_hz')
    identity = [[rows[i][f] for f in fields] for i in sorted(c['indices'])]
    if dict(cohort=digest(identity), windows=digest(windows)) != prior['recipe']['cohort_identity']['IBL']:
        raise ValueError('IBL metadata or windows differ from the mapped archive')
    check_cohorts(data)
    return data, saved


def matched_samples(sources, y, seeds=SEEDS, quotas=QUOTAS):
    """Indices into VB followed by VC. Within each draw use the same shuffled prefixes."""
    if any(q < 2 or q % 2 for q in quotas):
        raise ValueError('Quotas must be positive and even')
    strata = {(d, i): np.flatnonzero((sources == d) & (y == i))
              for d in ALLEN for i in range(len(AREAS))}
    if min(map(len, strata.values())) < max(quotas):
        raise ValueError('Not enough source cells for the largest quota')
    for draw, seed in enumerate(seeds):
        rng = np.random.default_rng(seed)
        order = {k: rng.permutation(v) for k, v in strata.items()}
        for q in quotas:
            for src in (*ALLEN, POOLED):
                datasets = ALLEN if src == POOLED else (src,)
                idx = np.concatenate([order[d, i][:q // len(datasets)]
                                      for d in datasets for i in range(len(AREAS))])
                yield dict(source=src, quota=q, draw=draw, seed=seed), np.sort(idx)


def measures(truth, calls):
    """Count even calls to areas with no test cells. Undefined recall is left blank."""
    k = len(AREAS)
    if truth.shape != calls.shape or truth.ndim != 1 or not len(truth):
        raise ValueError('Expected paired prediction vectors')
    if any(np.any((v < 0) | (v >= k)) for v in (truth, calls)):
        raise ValueError('Unknown area')
    matrix = np.bincount(truth * k + calls, minlength=k*k).reshape(k, k)
    n, p, hits = matrix.sum(1), matrix.sum(0), matrix.diagonal()
    valid = n > 0
    return matrix, dict(observed_recall=float(np.mean(hits[valid] / n[valid])),
                        observed_f1=float(np.mean(2*hits[valid] / (n+p)[valid])),
                        accuracy=float(hits.sum() / len(truth)))


def fit_calls(x, y, query):
    from sklearn.preprocessing import StandardScaler
    from scripts.tune_original_macro import fit
    scale = StandardScaler().fit(x)
    head = fit(scale.transform(x), y, 1.)
    np.testing.assert_array_equal(head.classes_, np.arange(len(AREAS)))
    return head.predict(scale.transform(query))


def archived_calls(store, macro, entry, d, x, test, query):
    from scripts.macro_geometry import scores
    path = f"{d}_region_{entry['run_id']}_E{entry['epoch']}/original"
    h = arrays(read_verified(store, MACRO, macro, path + '.npz'))
    if float(h['C']) != 1 or np.any(h['offsets']):
        raise ValueError('Expected original Allen probe')
    old = np.load(read_verified(store, MACRO, macro, path + '_pred.npy'), allow_pickle=False)
    np.testing.assert_array_equal(scores(h, x[test], AREAS).argmax(1), old)
    return scores(h, query, AREAS).argmax(1)


def run(store, macro, data, saved, entries, stage, workers):
    from scripts.decode_scaling_logistic import table
    from scripts.tune_inductive_joint import matched_index, read_means
    from src.artifacts.store import ArtifactStore, write_json
    from threadpoolctl import threadpool_limits

    def field(c, key, test=False):
        return c[key][c['test'] == test]

    ibl = data['IBL']
    truth, groups = (field(ibl, k, True) for k in ('y', 'animals'))
    train = {k: np.concatenate([field(data[d], k) for d in ALLEN]) for k in ('y', 'animals', 'units')}
    sources = np.concatenate([np.repeat(d, (~data[d]['test']).sum()) for d in ALLEN])
    samples = list(matched_samples(sources, train['y']))
    raw = dict(classes=np.array(AREAS), truth=truth, animals=groups, units=field(ibl, 'units', True),
               allen_sources=sources, **{'allen_' + k: v for k, v in train.items()},
               **{'ibl_' + k: field(ibl, k) for k in train})
    results, by_area, by_mouse, calls = [], [], [], []
    reference = {}
    for e in entries:
        epoch = e['epoch']
        package = ArtifactStore(store.root / e['source'])
        features = {}
        for d, c in data.items():
            index = matched_index(package, e['collection_id'], d)
            if not index or reference.setdefault(d, index) != index:
                raise ValueError('Units, splits or windows changed')
            features[d] = read_means(package, e, d)[c['indices']].astype(float)
        query = features['IBL'][ibl['test']]
        pool = np.concatenate([features[d][~data[d]['test']] for d in ALLEN])

        def record(spec, idx, pred):
            src = spec['source']
            key = f"{src}_q{spec['quota']}_d{spec['draw']}"
            if key in raw:
                np.testing.assert_array_equal(raw[key], idx)
            else:
                raw[key] = idx.astype(np.int32)
            animals = field(ibl, 'animals') if src == 'IBL' else train['animals']
            mat, metrics = measures(truth, pred)
            row = dict(row=len(calls), epoch=epoch, steps=e['steps'], **spec)
            prior_matches = ''
            if not spec['quota'] and src != POOLED and epoch in EPOCHS:
                old = codes(saved[f'heldout_default_E{epoch}_{src}_to_IBL'])
                prior_matches = int((old == pred).sum())
            results.append(dict(**row, train_neurons=len(idx), train_animals=len(np.unique(animals[idx])),
                                indices_key=key, prior_matches=prior_matches, **metrics))
            calls.append(pred)
            for mouse in np.unique(groups):
                m = groups == mouse
                by_mouse.append(dict(**row, animal=mouse, neurons=int(m.sum()),
                                     correct=int((truth[m] == pred[m]).sum())))
            for i, area in enumerate(AREAS):
                by_area.append(dict(**row, area=area, support=int(mat[i].sum()), predicted=int(mat[:, i].sum()),
                                    correct=int(mat[i, i]), **dict(zip(AREAS, mat[i].tolist()))))

        for src in (*ALLEN, POOLED, 'IBL'):
            if src in ALLEN:
                idx = np.flatnonzero(sources == src)
                pred = archived_calls(store, macro, e, src, features[src], data[src]['test'], query)
            elif src == POOLED:
                idx = np.arange(len(pool))
                pred = fit_calls(pool, train['y'], query)
            else:
                idx = np.arange((~ibl['test']).sum())
                pred = fit_calls(features['IBL'][~ibl['test']], field(ibl, 'y'), query)
            record(dict(source=src, quota=0, draw=-1, seed=''), idx, pred)
        if epoch in EPOCHS:
            def sampled(item):
                spec, idx = item
                return spec, idx, fit_calls(pool[idx], train['y'][idx], query)

            with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=workers) as executor:
                for result in executor.map(sampled, samples):
                    record(*result)
        print('E', epoch, 'total evaluations', len(results), flush=True)
    if len(results) != 41 * 4 + len(EPOCHS) * len(samples):
        raise ValueError('Incomplete evaluations')
    for name, rows in [('scores', results), ('areas', by_area), ('animals', by_mouse)]:
        table(stage / (name + '.csv'), rows)
    np.savez_compressed(stage / 'predictions.npz', calls=np.asarray(calls, dtype=np.uint8), **raw)
    write_json(stage / 'index.json', dict(scores=len(results), classes=AREAS,
               heldout_neurons=len(truth), heldout_animals=len(np.unique(groups)),
               observed=[AREAS[i] for i in np.unique(truth)],
               rows='scores.csv row indexes calls. indices_key indexes ibl_* for IBL and allen_* otherwise.'))


def main():
    from scripts.decode_original_regions import check_inventory
    from scripts.tune_inductive_joint import BASE
    from scripts.tune_original_macro import OPTIONS
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json
    from threadpoolctl import threadpool_limits

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('Expected positive worker count')
    store, out = ArtifactStore(args.store), args.output
    out.mkdir(exist_ok=True, parents=True)
    parents = [dict(kind='analyses', id=a) for a in (BASE, MACRO, IBL_REFERENCE)]
    base, macro, prior = [store.read('analyses', p['id'], verify=False) for p in parents]
    pre = macro['recipe']
    if (pre['parent'] != BASE or pre['classifier'] != OPTIONS or pre['default_C'] != 1
            or 'StandardScaler' not in pre['scaler'] or pre['entries'] != base['recipe']['entries']
            or prior['recipe']['regions'] != AREAS):
        raise ValueError('Unexpected classifier, class order or baseline')
    check_inventory(pre['entries'])
    entries = sorted((e for e in pre['entries'] if e['model'] == 'joint10'), key=lambda e: e['epoch'])
    if [e['collection_id'] for e in entries if e['epoch'] in EPOCHS] != [
            e['collection_id'] for e in prior['recipe']['entries']]:
        raise ValueError('IBL reference uses different collections')
    data, saved = cohorts(store, base, macro, prior, entries[13])
    recipe = dict(operation='pooled_allen_heldout_ibl_vis_v1', parents=parents, entries=entries,
                  classes=AREAS, scaler='StandardScaler fitted on selected source training rows only',
                  classifier=dict(OPTIONS, C=1.), sources=(*ALLEN, POOLED, 'IBL'),
                  sampling='quota zero denotes full source. Otherwise per class without replacement, '
                           'equal halves from VB and VC when pooled. Same nested samples across epochs.',
                  seeds=SEEDS, quotas=QUOTAS, sample_epochs=EPOCHS, workers=args.workers,
                  script=file_digest(Path(__file__)), implementation=implementation_stamp())
    write_json(out / 'resolved.json', recipe)
    deps = parents + [dict(kind='collections', id=e['collection_id']) for e in entries]
    with store.build('analyses', recipe, 'Pooled Allen visual-area transfer to held-out IBL', deps) as (stage, aid):
        if stage is not None:
            with threadpool_limits(limits=args.workers):
                run(store, macro, data, saved, entries, stage, args.workers)
    manifest = store.read('analyses', aid, verify=True)
    for name in manifest['files']:
        (out / name).write_bytes((store.path('analyses', aid) / name).read_bytes())
    write_json(out / 'eden-result.json', dict(artifactId=aid, resolvedConfig='output/resolved.json',
                                               hashes=manifest['files']))
    print('Verified', aid, flush=True)


if __name__ == '__main__':
    main()
