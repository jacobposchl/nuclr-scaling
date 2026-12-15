"""Complete the single-dataset region curves using the joint study's folds."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import os
from pathlib import Path

import numpy as np

from scripts.decode_inductive_scaling import RUNS, matched_index
from scripts.decode_scaling_logistic import DATASET, LOGISTIC, table
from scripts.tune_inductive_joint import BASE, GRID, check_folds, evaluate, read_csv

JOINT = '150da77359921f3e9167ea9467035759517b79ec0af23260bc2bd048733d97dd'


def single_entries(entries):
    """Require exactly one dataset-specific embedding at every saved epoch."""
    selected = [e for e in entries if e['model'] in DATASET]
    observed = [(e['model'], e['run_id'], e['epoch'], e['steps']) for e in selected]
    expected = [(d, RUNS[d][0], epoch, epoch * RUNS[d][1])
                for d in DATASET for epoch in RUNS[d][2]]
    if sorted(observed) != sorted(expected) or len({e['collection_id'] for e in selected}) != len(expected):
        raise ValueError('Unexpected single-dataset checkpoint selection')
    # Start near-50k reference points and larger cohorts first.
    return sorted(selected, key=lambda e: (abs(e['steps']-50000) > 500,
                                            ('IBL', 'VB', 'VC').index(e['model']), -e['epoch']))


def validate_assignment(data, folds, plan):
    train = ~data['test']
    animals = data['animals'][train]
    if (len(folds) != int(train.sum()) or len(folds) != plan['n_train']
            or len(set(animals)) != plan['n_animals'] or len(set(folds)) != 3):
        raise ValueError('Incompatible fold population')
    check_folds(data['labels'][train], animals, folds, data['animals'][~train])


def main():
    from src.artifacts.store import ArtifactStore, digest, file_digest, implementation_stamp, write_json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, required=True)
    args = parser.parse_args()
    if not 1 <= args.workers <= int(os.environ.get('OMP_NUM_THREADS', os.cpu_count() or 1)):
        raise ValueError('Invalid worker count')
    for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[var] = '1'
    root, output = args.store.resolve(), args.output
    output.mkdir(parents=True, exist_ok=True)
    store = ArtifactStore(root)
    base = store.read('analyses', BASE, verify=True)['recipe']
    joint = store.read('analyses', JOINT, verify=False)
    spec = joint['recipe']
    if spec['parent'] != BASE or spec['C'] != GRID or base['readout'] != LOGISTIC:
        raise ValueError('Mismatched tuning protocol')
    scripts = {s: file_digest(Path(__file__).with_name(s+'.py')) for s in spec['scripts']}
    if scripts != spec['scripts']:
        raise ValueError('The decoder implementation differs from the joint analysis')
    scripts[Path(__file__).stem] = file_digest(Path(__file__))
    entries = single_entries(base['entries'])
    ref = spec['entries'][0]
    expected = {(r['dataset'], r['collection_id']): r
                for r in read_csv(store.path('analyses', BASE)/'metrics.csv')
                if r['model'] in DATASET and r['task'] == 'region'}
    if set(expected) != {(e['model'], e['collection_id']) for e in entries}:
        raise ValueError('Missing default reference scores')
    assignments, plans = {}, {}
    for d in DATASET:
        tag = f'{d}_region'
        plan = spec['folds'][tag]
        name = tag+'_folds.npy'
        path = store.path('analyses', JOINT)/name
        if file_digest(path) != joint['files'][name]:
            raise ValueError('Saved joint fold checksum failed')
        folds = np.load(path)
        data = dict(np.load(store.path('analyses', BASE)/(tag+'.npz')))
        cohort = digest([data[k].tolist() for k in ('units', 'labels', 'animals', 'test')])
        if cohort != plan['cohort']:
            raise ValueError('Joint split identity changed')
        validate_assignment(data, folds, plan)
        assignments[name] = folds
        plans[tag] = dict(plan, sha256=joint['files'][name])
        index = matched_index(ArtifactStore(root/ref['source']), ref['collection_id'], d)
        for e in entries:
            if e['model'] != d:
                continue
            cid = e['collection_id']
            if (not index or matched_index(ArtifactStore(root/e['source']), cid, d) != index
                    or expected[d, cid]['cohort_id'] != cohort):
                raise ValueError('Units, split or pooling differ from joint encoder')
    recipe = dict(operation='matched_single_region_probe_tuning_v1', parent=BASE, fold_source=JOINT,
                  entries=entries, folds=plans, scripts=scripts, implementation=implementation_stamp(),
                  **{k: spec[k] for k in ('C', 'regions', 'selection', 'eval')})
    write_json(output/'resolved.json', recipe)
    print('Verified 76 collections and three saved animal-fold plans', flush=True)
    parents = [dict(kind='analyses', id=i) for i in (BASE, JOINT)]
    parents.extend(dict(kind='collections', id=e['collection_id']) for e in entries)
    with store.build('analyses', recipe, 'Matched single-dataset region tuning', parents) as (stage, aid):
        if stage is not None:
            for name, folds in assignments.items():
                np.save(stage/name, folds)
            results = []
            with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
                tasks = [pool.submit(evaluate, root, stage, e['model'], e, 'region') for e in entries]
                try:
                    for i, future in enumerate(as_completed(tasks), 1):
                        batch = future.result()
                        by_method = {r['method']: r for r in batch}
                        if set(by_method) != {'default', 'tuned', 'C_only', 'offsets_only'}:
                            raise ValueError('Incomplete readouts')
                        row = by_method['default']
                        baseline = expected[row['dataset'], row['collection_id']]
                        for metric in ('balanced_accuracy', 'macro_f1'):
                            np.testing.assert_allclose(row[metric], float(baseline[metric]), rtol=0, atol=1e-12)
                        results.extend(batch)
                        table(output/'pending.csv', results)
                        (output/'pending.csv').replace(output/'progress.csv')
                        print(f"{i}/{len(entries)} {row['dataset']} E{row['epoch']} "
                              f"default {row['balanced_accuracy']:.5f} "
                              f"tuned {by_method['tuned']['balanced_accuracy']:.5f}", flush=True)
                except BaseException:
                    for task in tasks:
                        task.cancel()
                    raise
            results.sort(key=lambda r: (r['dataset'], r['epoch'], r['method']))
            table(stage/'metrics.csv', results)
            write_json(stage/'index.json', dict(checkpoints=len(entries), readouts=len(results),
                      default_predictions_verified=len(entries), cv_fits=3*len(GRID)*len(entries)))
    store.read('analyses', aid, verify=True)
    for name in ('metrics.csv', 'index.json'):
        (output/name).write_bytes((store.path('analyses', aid)/name).read_bytes())
    write_json(output/'eden-result.json', dict(artifactId=aid, resolvedConfig='output/resolved.json'))
    print('Published', aid, flush=True)


if __name__ == '__main__':
    main()
