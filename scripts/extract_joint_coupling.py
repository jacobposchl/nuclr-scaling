"""One-second population coupling for the QC units and windows of joint NuCLR E41."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import shutil

for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[var] = '1'

import h5py
import numpy as np

CID = '2a32c6ece94853e16639e97e33bc904ba612135265ccae9436dbf905083eaa8e'
CKPT = '88e7a9c82a48fdb929016689fae233722e454a43c964e7d0ae683b017ee73625'
PACKAGE = '.working/packages/inductive-ibl-joint/joint-150k-a79a1fbabc82/artifacts'
SPLITS = Path('configs/splits/allen_ibl_inductive_pretrain_probe_qc.json')
REGISTRY = Path('configs/registries/allen_full_non_opto_ibl.json')
DATASETS = {'allen_visual_coding': 'VC', 'allen_visual_behavior': 'VB', 'ibl_brain_wide_bench_2026': 'IBL'}


def joint_collection(root):
    from src.artifacts.store import ArtifactStore
    package = ArtifactStore(Path(root) / PACKAGE)
    info = package.read('collections', CID)
    if info['recipe']['checkpoint_id'] != CKPT:
        raise ValueError('Wrong E41 checkpoint')
    folder = package.path('collections', CID)
    entries = json.loads((folder / 'index.json').read_text())['sessions']
    partitions = json.loads(SPLITS.read_text())['partitions']
    expected = [(d['dataset_id'], s, split) for split, group in partitions.items()
                for d in group for s in d['sessions']]
    actual = [(r['dataset_id'], r['session_id'], r['split']) for r in entries]
    if len(actual) != 581 or sorted(actual) != sorted(expected) or len(set(actual)) != len(actual):
        raise ValueError('Collection does not match the published split')
    return folder, entries


def read_rows(folder, entry):
    rows = json.loads((folder / entry['shard'] / 'units.json').read_text())
    if (len(rows) != entry['units'] or len({r['unit_uid'] for r in rows}) != len(rows)
            or len({r['subject_uid'] for r in rows}) != 1
            or any(r[k] != entry[k] for r in rows for k in ('session_id', 'dataset_id', 'split'))
            or any(not r['probe_id'] or r.get('qc_neural') == 'FAIL' for r in rows)):
        raise ValueError(f"Bad session metadata in {entry['shard']}")
    return rows


def spans(windows):
    result = []
    for i, win in enumerate(windows):
        a, b = win['start'], win['end']
        if win['index'] != i or abs(b - a - 20) > 1e-8 or (result and a < result[-1][1] - 1e-8):
            raise ValueError('Expected non-overlapping 20 s windows')
        if result and abs(a - result[-1][1]) < 1e-8:
            result[-1][1] = b
        else:
            result.append([a, b])
    return result


def bin_counts(timestamps, indices, inverse, n, windows, lower_bound, chunk=2_000_000):
    """Count only matched units in [start, end), keeping gaps out of the time axis."""
    counts = np.zeros((n, 20 * len(windows)), dtype=np.int32)
    offset = 0
    for a, b in spans(windows):
        width = round(b - a)
        start, stop = lower_bound(timestamps, a), lower_bound(timestamps, b)
        for lo in range(start, stop, chunk):
            hi = min(stop, lo + chunk)
            t = timestamps[lo:hi].astype(np.float64, copy=False) - a
            raw = indices[lo:hi].astype(np.int64, copy=False)
            if t.min() < 0 or t.max() >= b - a or raw.min() < 0 or raw.max() >= len(inverse):
                raise ValueError('Invalid spike indices or timestamps')
            idx = inverse[raw]
            keep = idx >= 0
            flat = idx[keep] * width + np.minimum(t[keep].astype(np.int64), width - 1)
            counts[:, offset:offset + width] += np.bincount(flat, minlength=n * width).reshape(n, width)
        offset += width
    if offset != counts.shape[1]:
        raise ValueError('Window length mismatch')
    return counts


def coupling(counts, probes):
    """Pearson correlation with the other retained units on the same probe."""
    r = np.full(len(counts), np.nan)
    peers = np.empty(len(counts), dtype=int)
    for probe in np.unique(probes):
        mask = probes == probe
        peers[mask] = int(mask.sum()) - 1
        x = counts[mask].astype(float)
        y = x.sum(axis=0) - x
        x -= x.mean(axis=1, keepdims=True)
        y -= y.mean(axis=1, keepdims=True)
        denom = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
        r[mask] = np.divide(np.einsum('ij,ij->i', x, y), denom,
                            out=np.full(len(x), np.nan), where=denom > 0)
    return r, peers


def session(task):
    from src.datasets.allen_sessions import lower_bound, text
    folder, entry, source, dest = task
    rows = read_rows(folder, entry)
    windows = json.loads((folder / entry['shard'] / 'windows.json').read_text())
    if len(windows) != entry['windows']:
        raise ValueError('Missing extraction window')
    with h5py.File(source, 'r') as f:
        ids = [text(v) for v in f['units/id'][:]]
        where = {v: i for i, v in enumerate(ids)}
        if len(ids) != len(where):
            raise ValueError('Duplicate unit ID')
        selected = np.array([where[r['unit_id']] for r in rows])
        probes = ([v.split('/')[0] for v in ids] if DATASETS[entry['dataset_id']] == 'VC'
                  else [text(v) for v in f['units/probe_id'][:]])
        probes = np.asarray(probes)[selected]
        np.testing.assert_array_equal(probes, [r['probe_id'] for r in rows])
        inverse = np.full(len(ids), -1, dtype=int)
        inverse[selected] = np.arange(len(rows))
        counts = bin_counts(f['spikes/timestamps'], f['spikes/unit_index'], inverse, len(rows),
                            windows, lower_bound)
    np.testing.assert_allclose(counts.sum(axis=1) / counts.shape[1],
                               [r['firing_rate_hz'] for r in rows], rtol=1e-10, atol=1e-12,
                               err_msg=str(source))
    target, peers = coupling(counts, probes)
    np.savez_compressed(dest / (entry['shard'] + '.npz'), target=target, peers=peers,
                        units=[r['unit_uid'] for r in rows])
    return dict(**entry, animal=rows[0]['subject_uid'], probes=len(set(probes)),
                valid=int(np.isfinite(target).sum()), seconds=counts.shape[1])


def finish(store, aid, output):
    from src.artifacts.store import write_json
    store.read('analyses', aid)
    shutil.copytree(store.path('analyses', aid), output / 'analysis')
    write_json(output / 'eden-result.json', dict(artifactId=aid, resolvedConfig='output/analysis/manifest.json'))
    receipt = dict(inputs=[dict(collectionId='nuclr-art-betty-extract', versionId=CID)],
                   outputs=[dict(versionId=aid, path='analysis', kind='analysis', epoch=41, step=149978, seed=42)])
    write_json(output / 'eden-artifacts.json', receipt)
    print('Verified', aid, flush=True)


def main():
    from src.artifacts.store import ArtifactStore, digest, file_digest, implementation_stamp, write_json
    from src.datasets.allen_sessions import AllenRegistry
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--store', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--workers', type=int, default=4)
    args = p.parse_args()
    store = ArtifactStore(args.store)
    folder, entries = joint_collection(args.store)
    registry = AllenRegistry(REGISTRY)
    paths = [registry.path(r['dataset_id'], r['session_id']) for r in entries]
    sources = [dict(path=str(path), size=path.stat().st_size, mtime_ns=path.stat().st_mtime_ns)
               for path in paths]
    recipe = dict(analysis='joint_e41_probe_population_coupling', collection=CID, checkpoint=CKPT,
                  target='Pearson r, 1 s counts vs sum of other retained same-probe units over embedding windows',
                  undefined='constant own or peer counts', splits=file_digest(SPLITS), registry=file_digest(REGISTRY),
                  sources=digest(sources), script=file_digest(__file__), implementation=implementation_stamp())
    with store.build('analyses', recipe, parents=[dict(kind='collections', id=CID)]) as (stage, aid):
        if stage:
            write_json(stage / 'sources.json', sources)
            # Check each release early, then stream in shard order.
            first = [next(i for i, r in enumerate(entries) if r['dataset_id'] == d and r['split'] == split)
                     for d in DATASETS for split in ('pretrain', 'eval')]
            order = first + [i for i in range(len(entries)) if i not in first]
            tasks = [(folder, entries[i], paths[i], stage) for i in order]
            results = []
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for n, item in enumerate(pool.map(session, tasks), 1):
                    results.append(item)
                    if n <= 6 or n % 25 == 0 or n == len(entries):
                        print(n, 'of', len(entries), item, flush=True)
            animals = {s: {r['animal'] for r in results if r['split'] == s} for s in ('pretrain', 'eval')}
            if animals['pretrain'] & animals['eval']:
                raise ValueError('Overlapping animal IDs')
            write_json(stage / 'sessions.json', sorted(results, key=lambda r: r['shard']))
    finish(store, aid, args.output)


if __name__ == '__main__':
    main()
