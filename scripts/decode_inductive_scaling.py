"""Compare matched single-dataset and joint 10M encoders on fixed, unseen animals.

Run as a module. Reads the four portable package inventories without importing
or editing them. The two Allen collections are in the workstation catalog.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from scripts.decode_scaling_logistic import (
    CELL, DATASET, LOGISTIC, REGIONS, VC_LABELS, cohort, load, score, table,
)

# (source run, updates per epoch, retained epochs, workstation package)
RUNS = {
    'VB': ('8zqz0ko7', 448, (*range(5, 111, 5), 112),
           'allen-inductive-50k-20261210/vb-checkpoints-and-embeddings-a958d1969453'),
    'VC': ('fgfhqhn2', 234, (*range(5, 211, 5), 214),
           'allen-inductive-50k-20261210/vc-checkpoints-and-embeddings-d08ecba4e3af'),
    'IBL': ('061dk8lx', 1110, tuple(range(5, 51, 5)),
            'inductive-ibl-joint/ibl-only-50k-ef2e80615feb'),
    'joint10': ('gy8rikh7', 3658, tuple(range(1, 42)),
                'inductive-ibl-joint/joint-150k-a79a1fbabc82'),
}
SESSIONS = {'VB': (88, 15), 'VC': (42, 16), 'IBL': (391, 29)}
# Sorted run, epoch, checkpoint ID and collection ID from the 117-row inventory.
SELECTION = '00873fbcf33a48053db5d18ac7b8c0e27912d0ed5d6e25dddcd5139b83f57ff8'


def entries(root):
    from src.artifacts.store import ArtifactStore
    selected, keys = [], []
    for model, (run, steps, epochs, package) in RUNS.items():
        base = root / '.working/packages' / package
        source = root if model in ('VB', 'VC') else base / 'artifacts'
        store = ArtifactStore(source)
        ids = {}
        with (base / 'inventory.tsv').open(newline='') as stream:
            for row in csv.DictReader(stream, delimiter='\t'):
                key = (int(row['epoch']), row['kind'])
                if row['run_id'] != run or key in ids:
                    raise ValueError(f'Wrong run or duplicate record in {package}')
                ids[key] = Path(row['path']).name
        if set(ids) != {(e, k) for e in epochs for k in ('collections', 'checkpoints')}:
            raise ValueError(f'Unexpected inventory for {model}')
        for epoch in epochs:
            cid, pid = ids[epoch, 'collections'], ids[epoch, 'checkpoints']
            keys.append(f'{run} {epoch} {pid} {cid}\n')
            c = store.read('collections', cid, verify=False)['recipe']
            p = store.read('checkpoints', pid, verify=False)['recipe']
            if (c['checkpoint_id'] != pid or p['training']['completed_epochs'] != epoch
                    or c['representation'] != 'encoder' or c['output'] != 'unit_mean'
                    or c['normalization'] != 'none'):
                raise ValueError(f'Wrong checkpoint or representation at {cid}')
            selected.append(dict(model=model, epoch=epoch, steps=epoch*steps, run_id=run,
                                 collection_id=cid, checkpoint_id=pid,
                                 checkpoint_sha256=p['checkpoint_sha256'],
                                 source=str(source.relative_to(root))))
    if hashlib.sha256(''.join(sorted(keys)).encode()).hexdigest() != SELECTION:
        raise ValueError('Checkpoint selection differs from the reviewed inventory')
    return selected


def check_split(rows, expected):
    sessions, animals = [set(), set()], [set(), set()]
    for row in rows:
        part = ('pretrain', 'eval').index(row['split'])
        sessions[part].add(row['session_id'])
        animals[part].add(row['subject_uid'])
    if sessions[0] & sessions[1] or animals[0] & animals[1]:
        raise ValueError('Session or animal leakage')
    if tuple(map(len, sessions)) != expected:
        raise ValueError('Unexpected session counts')


def matched_index(store, cid, d):
    """Require identical ordered unit records (including splits), counts and windows."""
    from src.artifacts.store import file_digest
    folder = store.path('collections', cid)
    files = store.read('collections', cid, verify=False)['files']
    if file_digest(folder/'index.json') != files['index.json']:
        raise ValueError('Collection index checksum mismatch')
    index = json.loads((folder/'index.json').read_text())
    if index['dimension'] != 256:
        raise ValueError('Expected 256-dimensional neuron means')
    result = []
    for r in index['sessions']:
        if r['dataset_id'] != DATASET[d]:
            continue
        shard = r['shard']
        meta = [files[f'{shard}/{name}.json'] for name in ('units', 'windows')]
        result.append((r['session_id'], r['split'], r['units'], r['windows'], *meta))
    return result


def prepare(root, entry, d, broad, classes, stage):
    from src.artifacts.store import ArtifactStore, digest
    from src.datasets.allen_vc_optotagging import join_vc_labels
    store = ArtifactStore(root / entry['source'])
    rows, _, _, _ = load(store, entry, d, False)
    check_split(rows, SESSIONS[d])
    if d == 'VC':
        rows = join_vc_labels(rows, root/'analyses'/VC_LABELS)
    tasks, counts = {}, []
    for task in (('region', 'cell_type') if d in CELL else ('region',)):
        expected = classes if d == 'IBL' else REGIONS if task == 'region' else CELL[d]
        idx, y, animals = cohort(rows, d, task, broad)
        units = np.asarray([rows[i]['unit_uid'] for i in idx])
        test = np.asarray([rows[i]['split'] == 'eval' for i in idx])
        for split, mask in [('pretrain', ~test), ('eval', test)]:
            if set(y[mask]) != set(expected):
                raise ValueError(f'{d} {task} {split} missing {set(expected)-set(y[mask])}')
            for label in sorted(expected):
                take = mask & (y == label)
                counts.append(dict(dataset=d, task=task, split=split, label=label,
                                   neurons=int(take.sum()), animals=len(set(animals[take]))))
        np.savez_compressed(stage/f'{d}_{task}.npz', indices=idx, labels=y, animals=animals,
                            units=units, test=test)
        tasks[task] = digest([units.tolist(), y.tolist(), animals.tolist(), test.tolist()])
        print(f'{d} {task}: {sum(~test)} train, {sum(test)} eval', flush=True)
    return tasks, counts


def readout(x, y, animals, test, dest):
    if set(animals[~test]) & set(animals[test]) or set(y[~test]) != set(y[test]):
        raise ValueError('Animal leakage or different label sets')
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter('error', ConvergenceWarning)
        model = LogisticRegression(**LOGISTIC).fit(x[~test], y[~test])
        iterations = int(model.n_iter_.max())
        if iterations >= LOGISTIC['max_iter']:
            raise ValueError('Iteration limit reached')
        pred = model.predict(x[test])
    ba, matrix = score(y[test], pred, model.classes_)
    np.savez_compressed(dest, classes=model.classes_, predictions=pred, confusion_counts=matrix,
                        coef=model.coef_, intercept=model.intercept_)
    return dict(balanced_accuracy=ba, macro_f1=float(f1_score(y[test], pred, average='macro')),
                classes=len(model.classes_), iterations=iterations, neurons=int(test.sum()),
                animals=len(set(animals[test])), train_neurons=int((~test).sum()),
                train_animals=len(set(animals[~test])))


def evaluate(root, stage, d, entry, tasks):
    from src.artifacts.store import ArtifactStore, file_digest
    import h5py
    store = ArtifactStore(root / entry['source'])
    cid = entry['collection_id']
    folder = store.path('collections', cid)
    files = store.read('collections', cid, verify=False)['files']
    index = json.loads((folder/'index.json').read_text())
    arrays = []
    for r in index['sessions']:
        if r['dataset_id'] != DATASET[d]:
            continue
        shard = r['shard']
        for name in ('embeddings.h5', 'units.json', 'windows.json'):
            if file_digest(folder/shard/name) != files[f'{shard}/{name}']:
                raise ValueError(f'Checksum mismatch: {cid}/{shard}/{name}')
        with h5py.File(folder/shard/'embeddings.h5', 'r') as handle:
            x, n = handle['unit_mean'][:], handle['observation_count'][:]
        if (x.shape != (r['units'], 256) or not np.isfinite(x).all()
                or n.shape != (len(x),) or not (n == r['windows']).all()):
            raise ValueError(f'Incomplete mean: {cid}/{shard}')
        arrays.append(x)
    means = np.concatenate(arrays)
    del arrays
    results = []
    for task, cohort_id in tasks.items():
        with np.load(stage/f'{d}_{task}.npz') as data:
            stats = readout(means[data['indices']].astype(np.float64), data['labels'],
                            data['animals'], data['test'], stage/f'{d}_{task}_{cid}.npz')
        results.append(dict(dataset=d, task=task, cohort_id=cohort_id, **entry, **stats))
    return results


def main():
    from scripts.decode_pretrain_eval_cosmos import CLASSES, cosmos_mapping
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('store', 'tree', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--workers', type=int, required=True)
    args = parser.parse_args()
    if not 1 <= args.workers <= int(os.environ.get('OMP_NUM_THREADS', os.cpu_count() or 1)):
        raise ValueError('Invalid worker count')
    for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[var] = '1'
    root = args.store.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    selected = entries(root)
    groups = {d: [e for e in selected if e['model'] in (d, 'joint10')] for d in DATASET}
    for d, group in groups.items():
        ref = None
        for entry in group:
            index = matched_index(ArtifactStore(root / entry['source']), entry['collection_id'], d)
            if ref is not None and ref != index:
                raise ValueError(f"Nonmatching neurons, split or windows: {d} {entry['collection_id']}")
            ref = index
    broad = cosmos_mapping(args.tree)
    scripts = ('decode_scaling_logistic', 'decode_pretrain_eval_cosmos',
               'compare_e10_visual_regions', Path(__file__).stem)
    recipe = dict(operation='matched_inductive_scaling_logistic_v1', entries=selected,
                  allen_areas=REGIONS, ibl_ancestors=CLASSES, atlas_sha256=file_digest(args.tree),
                  cells=CELL, vc_annotations=VC_LABELS, readout=LOGISTIC,
                  cohort='Positive-rate neurons. Fixed pretrain animals for fitting, eval for scoring.',
                  inputs='Raw neuron means. No tuning, scaling or threshold adjustment.',
                  scoring='Balanced accuracy and macro F1, pooled eval neurons.',
                  scripts={s: file_digest(Path(__file__).with_name(s+'.py')) for s in scripts},
                  implementation=implementation_stamp())
    write_json(args.output/'resolved.json', recipe)
    store = ArtifactStore(root)
    parents = [dict(kind='collections', id=e['collection_id']) for e in selected]
    parents.append(dict(kind='analyses', id=VC_LABELS))
    with store.build('analyses', recipe, 'Single vs joint NuCLR on unseen animals',
                     parents=parents) as (stage, aid):
        if stage is not None:
            jobs, coverage, metrics = [], [], []
            for d, group in groups.items():
                plans, counts = prepare(root, group[0], d, broad, CLASSES, stage)
                coverage.extend(counts)
                jobs.extend((root, stage, d, e, plans) for e in group)
            table(stage/'coverage.csv', coverage)
            table(args.output/'coverage.csv', coverage)
            # Start the larger IBL fits early to avoid a long tail.
            jobs.sort(key=lambda j: -sum(SESSIONS[j[2]]))
            with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
                futures = [pool.submit(evaluate, *job) for job in jobs]
                for i, future in enumerate(as_completed(futures), 1):
                    rows = future.result()
                    metrics.extend(rows)
                    print(f"{i}/{len(jobs)} {rows[0]['dataset']} {rows[0]['model']} E{rows[0]['epoch']}", flush=True)
                    table(args.output/'progress.csv', metrics)
            table(stage/'metrics.csv', sorted(metrics, key=lambda r: (r['dataset'], r['task'], r['model'], r['epoch'])))
            write_json(stage/'index.json', dict(metrics='metrics.csv', coverage='coverage.csv',
                                                evaluations=len(metrics), fits=len(metrics)))
    store.read('analyses', aid, verify=True)
    for name in ('metrics.csv', 'coverage.csv', 'index.json'):
        (args.output/name).write_bytes((store.path('analyses', aid)/name).read_bytes())
    write_json(args.output/'eden-result.json', dict(artifactId=aid, resolvedConfig='output/resolved.json'))
    print('Published', aid, flush=True)


if __name__ == '__main__':
    main()
