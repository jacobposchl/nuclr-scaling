"""Cross-dataset prediction of local interspike interval variability at joint E41."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np


def accumulate(t, raw, inverse, previous, last, sums, pairs, counts):
    """Stream sorted spikes. Preserve two timestamps per unit between chunks."""
    for j in range(len(t)):
        if raw[j] < 0 or raw[j] >= len(inverse):
            raise ValueError('Unknown spike unit')
        i = inverse[raw[j]]
        if i < 0:
            continue
        now = t[j]
        if not np.isfinite(now) or now < last[i]:
            raise ValueError('Invalid time order')
        if np.isfinite(previous[i]) and now > previous[i]:
            a, b = last[i] - previous[i], now - last[i]
            sums[i] += 2 * abs(b - a) / (a + b)
            pairs[i] += 1
        previous[i], last[i] = last[i], now
        counts[i] += 1


def cv2(timestamps, units, inverse, n, intervals, bound, update=accumulate, chunk=1000000):
    sums = np.zeros(n)
    pairs = np.zeros(n, dtype=np.int64)
    counts = np.zeros_like(pairs)
    for start, end in intervals:
        # The local history never crosses a recording gap.
        previous = np.full(n, -np.inf)
        last = previous.copy()
        stop = bound(timestamps, end)
        for i in range(bound(timestamps, start), stop, chunk):
            hi = min(i + chunk, stop)
            t = np.asarray(timestamps[i:hi], dtype=np.float64)
            raw = np.asarray(units[i:hi], dtype=np.int64)
            if len(t) != len(raw) or t.min() < start or t.max() >= end:
                raise ValueError('Mismatched spike boundaries')
            update(t, raw, inverse, previous, last, sums, pairs, counts)
    return np.divide(sums, pairs, out=np.full(n, np.nan), where=pairs > 0), pairs, counts


def initialize():
    from numba import njit
    global kernel
    kernel = njit(accumulate)


def extract(task):
    import h5py
    from src.datasets.allen_sessions import lower_bound, text
    from scripts.extract_joint_coupling import spans
    file, windows, ids, rates = task
    if len(windows) == 0:
        raise ValueError('Empty windows')
    with h5py.File(file, 'r') as f:
        raw_ids = [text(x) for x in f['units/id'][:]]
        where = {uid: i for i, uid in enumerate(raw_ids)}
        if len(where) != len(raw_ids) or len(set(ids)) != len(ids):
            raise ValueError('Duplicate unit')
        inverse = np.full(len(raw_ids), -1, dtype=np.int64)
        inverse[[where[x] for x in ids]] = np.arange(len(ids))
        values, pairs, counts = cv2(f['spikes/timestamps'], f['spikes/unit_index'],
                                    inverse, len(ids), spans(windows), lower_bound, kernel)
    np.testing.assert_allclose(counts / (20 * len(windows)), rates, rtol=1e-10, atol=1e-12)
    return values, pairs


def targets(root, wanted, workers):
    from scripts.extract_joint_coupling import joint_collection, read_rows, REGISTRY
    from src.datasets.allen_sessions import AllenRegistry
    folder, entries = joint_collection(root)
    registry = AllenRegistry(REGISTRY)
    tasks, keys = [], []
    for e in entries:
        rows = [u for u in read_rows(folder, e) if u['unit_uid'] in wanted]
        if not rows:
            continue
        windows = json.loads((folder / e['shard'] / 'windows.json').read_text())
        if len(windows) != e['windows']:
            raise ValueError('Incomplete windows')
        tasks.append((registry.path(e['dataset_id'], e['session_id']), windows,
                      [r['unit_id'] for r in rows], [r['firing_rate_hz'] for r in rows]))
        keys.extend(r['unit_uid'] for r in rows)
    if len(keys) != len(wanted) or set(keys) != wanted:
        raise ValueError('Unmatched units')
    results = []
    print('Sessions', len(tasks), 'units', len(keys), flush=True)
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize) as pool:
        for i, item in enumerate(pool.map(extract, tasks), 1):
            results.append(item)
            if i == 1 or i % 25 == 0 or i == len(tasks):
                print('Processed', i, 'of', len(tasks), flush=True)
    values, pairs = (np.concatenate(arrays) for arrays in zip(*results))
    if np.any((values < 0) | (values > 2)) or not np.array_equal(np.isnan(values), pairs == 0):
        raise ValueError('Invalid CV2 values')
    return dict(zip(keys, zip(values, pairs)))


def filter_units(rows, lookup):
    values, pairs = map(np.asarray, zip(*(lookup[u] for u in rows['unit_uid'])))
    keep = pairs > 0
    if set(rows['subject_uid']) != set(rows['subject_uid'][keep]):
        raise ValueError('A mouse has no eligible units')
    return {k: v[keep] for k, v in dict(rows, cv2=values, pairs=pairs).items()}


def moments(y, pred, groups):
    """Observed Pearson and R2 and exact expectations for within-probe shuffling."""
    a = y - y.mean()
    b = pred - pred.mean(axis=0)
    ss = a @ a
    denom = np.sqrt(ss * (b * b).sum(axis=0))
    if np.any(denom <= 0) or not np.isfinite(denom).all():
        raise ValueError('Missing variation')
    avg = (np.bincount(groups, weights=a) / np.bincount(groups))[groups]
    expected = avg @ b
    return dict(pearson=a @ b / denom, shuffled_pearson=expected / denom,
                r2=1 - ((pred - y[:, None]) ** 2).sum(axis=0) / ss,
                shuffled_r2=(2 * expected - ((pred - y.mean()) ** 2).sum(axis=0)) / ss)


def evaluate(test, pred, output):
    from scripts.transfer_continuous import SOURCES, PLAN, SEED, DRAWS
    from scripts.transfer_joint_coupling import write_csv
    per_mouse, summary = [], []
    rng = np.random.default_rng(SEED)
    for d, plan in PLAN.items():
        mask = test['dataset'] == d
        mice = np.unique(test['subject_uid'][mask])
        cols = [SOURCES.index(s) for s in plan]
        scores = []
        for m in mice:
            sel = mask & (test['subject_uid'] == m)
            labels = np.column_stack([test[k][sel] for k in ('session_uid', 'probe_uid')])
            group = np.unique(labels, axis=0, return_inverse=True)[1].ravel()
            vals = moments(test['cv2'][sel], pred[sel][:, cols], group)
            scores.append(vals)
            for j, src in enumerate(plan):
                per_mouse.append(dict(target=d, source=src, animal=m, n=int(sel.sum()),
                                      **{k: v[j] for k, v in vals.items()}))
        draws = rng.integers(len(mice), size=(DRAWS, len(mice)))
        for metric in ('pearson', 'r2'):
            raw = np.array([v[metric] for v in scores])
            null = np.array([v['shuffled_' + metric] for v in scores])
            lo, hi = np.quantile(raw[draws].mean(axis=1), [.025, .975], axis=0)
            for j, src in enumerate(plan):
                summary.append(dict(target=d, source=src, metric=metric, mice=len(mice),
                                    units=int(mask.sum()), score=raw[:, j].mean(), low=lo[j],
                                    high=hi[j], shuffled=null[:, j].mean()))
            print(d, metric, raw.mean(axis=0), flush=True)
    write_csv(output / 'transfer.csv', summary)
    write_csv(output / 'mice.csv', per_mouse)


def main():
    from scripts.extract_joint_coupling import CID, CKPT, finish
    from scripts.transfer_joint_coupling import load_data
    from scripts.transfer_continuous import cohort, fit, PLAN, SOURCES, DRAWS, SEED
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json
    from threadpoolctl import threadpool_limits

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference', required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    store = ArtifactStore(args.store)
    ref = store.read('analyses', args.reference)['recipe']
    if (ref['analysis'] != 'transfer_joint_population_coupling' or ref['collection'] != CID
            or ref['checkpoint'] != CKPT or ref['epoch'] != 41
            or len(ref['allen_areas']) != 6 or len(ref['ibl_areas']) != 10):
        raise ValueError('Wrong reference cohort')
    recipe = dict(analysis='continuous_cv2_transfer', reference=args.reference, epoch=41,
                  steps=ref['steps'], collection=CID, checkpoint=CKPT, plan=PLAN,
                  definition='Mean 2 abs(a-b)/(a+b) over consecutive ISIs in contiguous spans, '
                             'positive denominator only, omit units with no pairs',
                  probe='Source-only standardized OLS with intercept',
                  metrics='Equal-mouse Pearson and R2, permutation within session and recording probe',
                  draws=DRAWS, seed=SEED, script=file_digest(__file__), implementation=implementation_stamp())
    parents = [dict(kind='collections', id=CID), dict(kind='analyses', id=args.reference),
               dict(kind='analyses', id=ref['targets'])]
    with store.build('analyses', recipe, parents=parents) as (stage, aid):
        if stage:
            folder = store.path('analyses', args.reference)
            with np.load(folder / 'training_units.npz') as train, np.load(folder / 'predictions.npz') as test:
                lookup = targets(args.store, set(train['unit_uid']) | set(test['unit_uid']), args.workers)
                data = load_data(args.store, ref['targets'])
                train_rows = filter_units(cohort(data, train, 'pretrain'), lookup)
                test_rows = filter_units(cohort(data, test, 'eval'), lookup)
                del data
            with threadpool_limits(limits=args.workers):
                pred, heads = fit(train_rows, test_rows, 'cv2')
                evaluate(test_rows, pred, stage)
            np.savez_compressed(stage / 'predictions.npz', predictions=pred, sources=SOURCES,
                                truth=test_rows['cv2'], unit_uid=test_rows['unit_uid'], pairs=test_rows['pairs'])
            np.savez_compressed(stage / 'training.npz', unit_uid=train_rows['unit_uid'],
                                truth=train_rows['cv2'], pairs=train_rows['pairs'])
            np.savez_compressed(stage / 'probes.npz', **heads)
    finish(store, aid, args.output)
    receipt = args.output / 'eden-artifacts.json'
    info = json.loads(receipt.read_text())
    info['inputs'].append(dict(collectionId='nuclr-art-probe-coupling', versionId=ref['targets']))
    write_json(receipt, info)


if __name__ == '__main__':
    main()
