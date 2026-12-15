"""Within-dataset, animal-held-out readouts of full-cohort NuCLR neuron means.

Launch as a module. Each --entry is model:epoch:collection_id:checkpoint_sha256.
Use VB, VC, IBL for single-dataset encoders, or joint10, wide42, deep42, wide95.
The task is transductive: animal holdout is for the decoder only.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import multiprocessing
import os
from pathlib import Path
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from scripts.compare_e10_visual_regions import DATASETS, REGIONS, read_dataset

DATASET = dict(zip(('VB', 'VC', 'IBL'), DATASETS))
STEPS = {'VB': 524, 'VC': 324, 'IBL': 1288,
         'joint10': 2135, 'wide42': 2135, 'deep42': 2135, 'wide95': 2135}
WIDTH = {'VB': 256, 'VC': 256, 'IBL': 256, 'joint10': 256,
         'wide42': 512, 'deep42': 256, 'wide95': 768}
CELL = {'VB': ('Sst', 'Vip'), 'VC': ('Pvalb', 'Sst', 'Vip')}
VC_LABELS = 'c25c4dbc11cf795aa5632ee7579aac31926c22655ab4abcc61617011b901468c'
LOGISTIC = dict(C=1.0, class_weight=None, fit_intercept=True, solver='newton-cg',
                max_iter=1000, tol=1e-4)


def cohort(rows, dataset, task, broad):
    """Apply the same six-area restriction before either Allen label selection."""
    if task not in ('region', 'cell_type') or (dataset == 'IBL' and task != 'region'):
        raise ValueError('Unsupported task')
    selected, labels, animals = [], [], []
    for i, row in enumerate(rows):
        rate = row['firing_rate_hz']
        if (row['dataset_id'] != DATASET[dataset] or not row['subject_uid']
                or not np.isfinite(rate) or rate < 0):
            raise ValueError('Invalid dataset, animal or firing rate')
        if not rate:
            continue
        area = row['brain_region']
        if dataset == 'IBL':
            # Original Allen acronym, including descendants, never a Beryl label.
            label = broad[area]
            if label is None:
                continue
        else:
            if area not in REGIONS:
                continue
            label = area if task == 'region' else row['cell_type']
            if task == 'cell_type':
                if label not in CELL[dataset]:
                    continue
                if dataset == 'VB' and (row.get('optotagging_cre_positive') != 'True'
                                        or row.get('optotagged_cell_type') != label):
                    raise ValueError('VB label without positive optotagging')
        selected.append(i)
        labels.append(label)
        animals.append(row['subject_uid'])
    return np.asarray(selected, dtype=int), np.asarray(labels), np.asarray(animals)


def fold_ids(y, animals, classes):
    if set(y) != set(classes) or len(set(animals)) < 5:
        raise ValueError('Incomplete cohort or fewer than five animals')
    assigned = np.full(len(y), -1, dtype=int)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    for i, (train, test) in enumerate(splitter.split(np.zeros(len(y)), y, animals)):
        if (set(animals[train]) & set(animals[test]) or set(y[train]) != set(classes)
                or np.any(assigned[test] >= 0) or not len(test)):
            raise ValueError('Invalid animal holdout or missing training class')
        assigned[test] = i
    if np.any(assigned < 0):
        raise ValueError('Missing predictions')
    return assigned


def score(y, predictions, classes):
    matrix = confusion_matrix(y, predictions, labels=classes)
    support = matrix.sum(axis=1)
    recall = matrix.diagonal()[support > 0] / support[support > 0]
    return float(recall.mean()), matrix


def decode(x, y, animals, folds, dest):
    """Pool held-out predictions before averaging recall across classes."""
    dest.mkdir(parents=True)
    classes = np.unique(y)
    prediction = np.empty_like(y)
    heads, results = {}, []
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter('error', ConvergenceWarning)
        for f in range(5):
            train, test = folds != f, folds == f
            model = LogisticRegression(**LOGISTIC).fit(x[train], y[train])
            if not np.array_equal(model.classes_, classes) or model.n_iter_.max() >= LOGISTIC['max_iter']:
                raise ValueError('Missing class or iteration limit reached')
            prediction[test] = model.predict(x[test])
            heads[f'coef_{f}'] = model.coef_
            heads[f'intercept_{f}'] = model.intercept_
            ba, _ = score(y[test], prediction[test], classes)
            results.append(dict(fold=f, train_neurons=int(train.sum()), test_neurons=int(test.sum()),
                                test_animals=len(set(animals[test])), iterations=int(max(model.n_iter_)),
                                test_classes=len(set(y[test])), balanced_accuracy=ba))
    ba, matrix = score(y, prediction, classes)
    np.savez_compressed(dest/'readout.npz', classes=classes, predictions=prediction,
                        confusion_counts=matrix, **heads)
    return dict(balanced_accuracy=ba, macro_f1=float(f1_score(y, prediction, average='macro'))), results


def identify(store, spec):
    model, epoch, cid, sha = spec.split(':')
    epoch = int(epoch)
    if model not in STEPS or epoch <= 0:
        raise ValueError('Unknown encoder or invalid epoch')
    manifest = store.read('collections', cid, verify=False)
    recipe = manifest['recipe']
    if (recipe['representation'] != 'encoder' or recipe['output'] not in ('both', 'unit_mean')
            or recipe['normalization'] != 'none'):
        raise ValueError('Expected raw encoder neuron means')
    checkpoint = recipe['checkpoint_id']
    ck = store.read('checkpoints', checkpoint, verify=False)['recipe']
    training = ck['training']
    if ck['checkpoint_sha256'] != sha or training.get('completed_epochs', training.get('epoch')) != epoch:
        raise ValueError('Parent checkpoint hash or epoch mismatch')
    return dict(model=model, epoch=epoch, steps=epoch*STEPS[model], collection_id=cid,
                checkpoint_id=checkpoint, checkpoint_sha256=sha)


def load(store, entry, d, with_features):
    cid = entry['collection_id']
    recipe = store.read('collections', cid, verify=False)['recipe']
    return read_dataset(store, dict(collection_id=cid, recipe=recipe), DATASET[d],
                        with_embeddings=with_features)


def identity(rows, pooling):
    from src.artifacts.store import digest
    # Different extraction versions can record different historical split tags.
    # These folds use the full cohort. Check actual units, rates and windows.
    fields = ('unit_uid', 'subject_uid', 'brain_region', 'firing_rate_hz', 'probe_uid')
    return digest(([[r[k] for k in fields] for r in rows], pooling))


def table(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prepare(store, entry, d, broad, classes, stage):
    from src.artifacts.store import digest
    from src.datasets.allen_vc_optotagging import join_vc_labels

    rows, _, pooling, _ = load(store, entry, d, False)
    ref = identity(rows, pooling)
    if d == 'VC':
        rows = join_vc_labels(rows, store.path('analyses', VC_LABELS))
    plans, counts = {}, []
    tasks = ['region', 'cell_type'] if d in CELL else ['region']
    for task in tasks:
        expected = classes if d == 'IBL' else REGIONS if task == 'region' else CELL[d]
        idx, y, animals = cohort(rows, d, task, broad)
        folds = fold_ids(y, animals, expected)
        units = np.array([rows[i]['unit_uid'] for i in idx])
        key = digest([units.tolist(), y.tolist(), animals.tolist(), folds.tolist()])
        np.savez_compressed(stage/f'{d}_{task}.npz', indices=idx, labels=y, animals=animals,
                            folds=folds, units=units, source_regions=[rows[i]['brain_region'] for i in idx])
        plans[task] = key
        for label in sorted(expected):
            mask = y == label
            counts.append(dict(dataset=d, task=task, label=label, neurons=int(mask.sum()),
                               animals=len(set(animals[mask])), folds=len(set(folds[mask]))))
        print(f'{d} {task} {len(idx)} neurons, {len(set(animals))} animals', flush=True)
    return dict(identity=ref, tasks=plans), counts


def evaluate(root, stage, d, entry, plan):
    from src.artifacts.store import ArtifactStore, write_json
    rows, x, pooling, payloads = load(ArtifactStore(root), entry, d, True)
    if x.shape[1] != WIDTH[entry['model']] or identity(rows, pooling) != plan['identity']:
        raise ValueError(f'{d} {entry["collection_id"]}: mismatched units, activity, windows or dimensions')
    folder = stage / d / f"{entry['model']}_E{entry['epoch']}"
    folder.mkdir(parents=True)
    write_json(folder/'inputs.json', payloads)
    metrics, details = [], []
    for task, cohort_id in plan['tasks'].items():
        with np.load(stage/f'{d}_{task}.npz') as p:
            y, animals, folds = p['labels'], p['animals'], p['folds']
            values = np.asarray(x[p['indices']], dtype=np.float64)
        stats, cv = decode(values, y, animals, folds, folder/task)
        key = dict(dataset=d, task=task, model=entry['model'], epoch=entry['epoch'], steps=entry['steps'])
        metrics.append(dict(**key, **stats, classes=len(set(y)), neurons=len(y),
                            animals=len(set(animals)), cohort_id=cohort_id, collection_id=entry['collection_id']))
        details.extend(dict(**key, **fold) for fold in cv)
    return metrics, details

def main():
    from scripts.decode_pretrain_eval_cosmos import CLASSES, cosmos_mapping
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--tree', required=True, type=Path)
    parser.add_argument('--entry', action='append', required=True)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    if not 1 <= args.workers <= int(os.environ.get('OMP_NUM_THREADS', os.cpu_count() or 1)):
        raise ValueError('Invalid worker count')
    for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[var] = '1'
    store = ArtifactStore(args.store)
    args.output.mkdir(parents=True, exist_ok=True)
    entries = sorted((identify(store, s) for s in args.entry), key=lambda e:(e['model'], e['epoch']))
    if (len({(e['model'], e['epoch']) for e in entries}) != len(entries)
            or len({e['checkpoint_sha256'] for e in entries}) != len(entries)):
        raise ValueError('Duplicate variant/epoch or checkpoint payload')
    broad = cosmos_mapping(args.tree)
    by_dataset = {d: [e for e in entries if e['model'] == d or e['model'] not in DATASET]
                  for d in DATASET}
    by_dataset = {d: group for d, group in by_dataset.items() if group}
    recipe = dict(operation='full_cohort_scaling_logistic_v1', entries=entries,
                  allen_areas=REGIONS, ibl_ancestors=CLASSES, atlas_sha256=file_digest(args.tree),
                  cells=CELL, vc_annotations=VC_LABELS, readout=LOGISTIC,
                  inputs='Unscaled unit_mean on positive-rate neurons. No threshold or penalty tuning.',
                  scoring='Pooled out-of-fold balanced accuracy and macro F1. StratifiedGroupKFold by animal, 5, shuffle, seed 42.',
                  exposure='Transductive encoders. Held-out animals for the decoder only.',
                  script_sha256=file_digest(__file__), mapping_sha256=file_digest(Path(__file__).with_name('decode_pretrain_eval_cosmos.py')),
                  loader_sha256=file_digest(Path(__file__).with_name('compare_e10_visual_regions.py')),
                  implementation=implementation_stamp())
    write_json(args.output/'resolved.json', recipe)
    parents = [dict(kind='collections', id=e['collection_id']) for e in entries]
    if 'VC' in by_dataset:
        parents.append(dict(kind='analyses', id=VC_LABELS))
    with store.build('analyses', recipe, 'NuCLR full-cohort logistic decoding by optimizer step',
                     parents=parents) as (stage, aid):
        if stage is not None:
            jobs, coverage, metrics, details = [], [], [], []
            for d, group in by_dataset.items():
                plan, counts = prepare(store, group[0], d, broad, CLASSES, stage)
                coverage.extend(counts)
                jobs.extend((store.root, stage, d, e, plan) for e in group)
            table(stage/'coverage.csv', coverage)
            table(args.output/'coverage.csv', coverage)
            with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
                futures = [pool.submit(evaluate, *job) for job in jobs]
                for i, future in enumerate(as_completed(futures), 1):
                    scores, cv = future.result()
                    metrics.extend(scores)
                    details.extend(cv)
                    print(f"{i}/{len(jobs)} {scores[0]['dataset']} {scores[0]['model']} E{scores[0]['epoch']}", flush=True)
            order = lambda r: (r['dataset'], r['task'], r['model'], r['epoch'])
            table(stage/'metrics.csv', sorted(metrics, key=order))
            table(stage/'folds.csv', sorted(details, key=order))
            write_json(stage/'index.json', dict(metrics='metrics.csv', folds='folds.csv',
                       coverage='coverage.csv', evaluations=len(metrics), fits=len(details)))
    store.read('analyses', aid, verify=True)
    for name in ('metrics.csv', 'folds.csv', 'coverage.csv', 'index.json'):
        (args.output/name).write_bytes((store.path('analyses', aid)/name).read_bytes())
    write_json(args.output/'eden-result.json', dict(artifactId=aid, resolvedConfig='output/resolved.json'))
    print('Published', aid, flush=True)


if __name__ == '__main__':
    main()
