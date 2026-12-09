"""Refit fixed logistic probes across inductive encoder checkpoints.

VB SST/VIP and within-dataset VB/IBL Beryl readouts. All selection/scaling/fitting
uses pretrain neurons; eval animals never enter tuning. Run on allocated CPUs.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import time
import warnings

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from scripts.compare_e10_visual_regions import read_dataset
from scripts.decode_pretrain_eval_cell_types import make_cohorts
from scripts.decode_pretrain_eval_cosmos import fit_logreg
from scripts.decode_pretrain_eval_regions import bootstrap_draws, write_csv
from src.artifacts.brain_region_decoding import beryl_gray_mapping
from src.artifacts.store import ArtifactStore, digest, file_digest, implementation_stamp, write_json
from src.artifacts.tracking import tracked_execution, read_receipt

DATASETS = {'VB': 'allen_visual_behavior', 'IBL': 'ibl_brain_wide_bench_2026'}
ORDER = ['1s30rxzc', 'bnulprry', '061dk8lx', 'g3lr7ziv', 'xf6qqqr7']
COLORS = ['#df8b21', '#8060ac', '#c15c92', '#259d8c', '#277bb5']
TASKS = ['VB_cell_type', 'VB_region', 'IBL_region']


class AnalysisStore(ArtifactStore):
    def _published(self, kind, artifact_id):
        # Historical input migration may still be in progress. Do not implicitly
        # upload terabytes of existing collections to publish this small result.
        parents = self.read(kind, artifact_id, verify=False)['parents']
        ready = all((read_receipt(self, p['kind'], p['id']) or {}).get('state') == 'synced' for p in parents)
        if ready:
            return super()._published(kind, artifact_id)
        previous = os.environ.get('WANDB_MODE')
        try:
            os.environ['WANDB_MODE'] = 'offline'
            super()._published(kind, artifact_id)
        finally:
            if previous is None:
                os.environ.pop('WANDB_MODE', None)
            else:
                os.environ['WANDB_MODE'] = previous
        print('ARTIFACT_SYNC_PENDING: historical input receipts incomplete; metrics logged independently', flush=True)


def check_partitions(rows):
    if len({r['unit_uid'] for r in rows}) != len(rows):
        raise ValueError('Duplicate neurons')
    subjects, sessions = defaultdict(set), defaultdict(set)
    for r in rows:
        if r['split'] not in ('pretrain', 'eval') or not r['subject_uid']:
            raise ValueError('Missing partition or animal')
        if not np.isfinite(r['firing_rate_hz']) or r['firing_rate_hz'] < 0:
            raise ValueError('Invalid rate')
        subjects[r['split']].add(r['subject_uid'])
        sessions[(r['dataset_id'], r['session_id'])].add(r['split'])
    if subjects['pretrain'] & subjects['eval'] or any(len(v) != 1 for v in sessions.values()):
        raise ValueError('Animal/session leakage')


def region_plan(rows, mapping):
    unknown = {r['brain_region'] for r in rows} - mapping.keys()
    if unknown:
        raise ValueError(f'Unmapped atlas acronyms: {unknown}')
    labels = [mapping[r['brain_region']] for r in rows]
    active = [i for i, r in enumerate(rows) if labels[i] and r['firing_rate_hz'] > 0]
    candidates = [i for i in active if rows[i]['split'] == 'pretrain']
    counts = Counter(labels[i] for i in candidates)
    animals = defaultdict(set)
    for i in candidates:
        animals[labels[i]].add(rows[i]['subject_uid'])
    classes = sorted(c for c in counts if counts[c] >= 50 and len(animals[c]) >= 5)
    train = [i for i in candidates if labels[i] in classes]
    all_eval = [i for i in active if rows[i]['split'] == 'eval']
    test = [i for i in all_eval if labels[i] in classes]
    if len(classes) < 2 or len({labels[i] for i in test}) < 2:
        raise ValueError('Insufficient supported regions')
    coverage = [dict(region=c, train_neurons=counts[c], train_animals=len(animals[c]),
                     eval_neurons=sum(labels[i] == c for i in all_eval), included=c in classes)
                for c in sorted(set(counts) | {labels[i] for i in all_eval})]
    return dict(train=train, test=test, labels=labels, classes=classes, coverage=coverage,
                eligible_eval_neurons=len(all_eval), unsupported_eval_neurons=len(all_eval)-len(test))


def cell_plan(rows):
    c = make_cohorts(rows)['all_regions']
    return dict(train=c['indices'][c['splits'] == 'pretrain'].tolist(),
                test=c['indices'][c['splits'] == 'eval'].tolist(),
                labels=[r.get('cell_type') for r in rows], classes=['Sst', 'Vip'],
                coverage=c['coverage'], eligible_eval_neurons=int(sum(c['splits'] == 'eval')),
                unsupported_eval_neurons=0)


def fit_plain(features, labels, classes):
    """Unweighted L2 logistic regression on raw coordinates; no search."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    if set(labels) != set(classes) or not np.isfinite(features).all():
        raise ValueError('Invalid training data')
    model = LogisticRegression(C=1., class_weight=None, solver='newton-cg', max_iter=1000, tol=1e-4)
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        model.fit(np.asarray(features, dtype=np.float64), labels)
    np.testing.assert_array_equal(model.classes_, classes)
    if model.n_iter_.max() >= 1000:
        raise ValueError('Plain logistic regression did not converge')
    return model


def fit_score(x, rows, plan, folder, entry, task, probe='standardized-balanced'):
    folder.mkdir(parents=True)
    train, test = np.array(plan['train']), np.array(plan['test'])
    labels = np.array(plan['labels'], dtype=object)
    ytrain, truth = labels[train].astype(str), labels[test].astype(str)
    model = (fit_plain if probe == 'plain' else fit_logreg)(x[train], ytrain, plan['classes'])
    query = np.asarray(x[test], dtype=np.float64)
    predicted, probability = model.predict(query), model.predict_proba(query)
    if probe == 'plain':
        head = model
        mean, scale = np.zeros(x.shape[1]), np.ones(x.shape[1])
    else:
        scaler, head = model.named_steps['scaler'], model.named_steps['classifier']
        mean, scale = scaler.mean_, scaler.scale_
    coef = head.coef_ / scale[None, :]
    bias = head.intercept_ - coef @ mean
    raw = query @ coef.T + bias
    reconstructed = model.classes_[(raw[:, 0] > 0).astype(int)] if len(model.classes_) == 2 else model.classes_[raw.argmax(1)]
    np.testing.assert_array_equal(predicted, reconstructed)
    np.testing.assert_allclose(probability.sum(axis=1), 1, atol=1e-10)
    if not np.isfinite(probability).all():
        raise ValueError('Nonfinite probabilities')
    np.savez_compressed(folder / 'decoder.npz', classes=model.classes_, coef=head.coef_,
                        intercept=head.intercept_, scaler_mean=mean, scaler_scale=scale,
                        raw_coef=coef, raw_intercept=bias, iterations=head.n_iter_)
    animals = np.array([rows[i]['subject_uid'] for i in test])
    eval_classes = np.unique(truth)
    draws = bootstrap_draws(truth, animals, predicted)
    low, high = np.quantile(draws, [.025, .975])
    recalls = [float(np.mean(predicted[truth == c] == c)) for c in eval_classes]
    record = dict(run_id=entry['run_id'], variant=entry['variant'], epoch=entry['epoch'],
                  collection_id=entry['collection_id'], task=task, dimensions=x.shape[1],
                  train_neurons=len(train), train_animals=len({rows[i]['subject_uid'] for i in train}),
                  eval_neurons=len(test), eval_animals=len(set(animals)), train_classes=len(model.classes_),
                  eval_classes=len(eval_classes), eligible_eval_neurons=plan['eligible_eval_neurons'],
                  unsupported_eval_neurons=plan['unsupported_eval_neurons'],
                  balanced_accuracy=float(np.mean(recalls)),
                  macro_f1=float(f1_score(truth, predicted, labels=eval_classes, average='macro', zero_division=0)),
                  bootstrap_low=float(low), bootstrap_high=float(high), iterations=int(head.n_iter_.max()))
    np.savez_compressed(folder / 'predictions.npz', unit_uid=np.array([rows[i]['unit_uid'] for i in test]),
                        animal=animals, truth=truth, predicted=predicted, probabilities=probability,
                        classes=model.classes_, confusion=confusion_matrix(truth, predicted, labels=model.classes_),
                        bootstrap_balanced_accuracy=draws)
    write_csv(folder / 'class_recall.csv', [dict(label=c, neurons=int(sum(truth == c)), recall=r)
                                          for c, r in zip(eval_classes, recalls)])
    write_json(folder / 'metrics.json', record)
    return record


def evaluate(args):
    root, entry, plans, references, output, probe = args
    store, records, provenance = ArtifactStore(root), [], {}
    entry = dict(entry, recipe=store.read('collections', entry['collection_id'], verify=False)['recipe'])
    folder = Path(output) / entry['run_id'] / f'E{entry["epoch"]}'
    started = time.monotonic()
    for short, dataset in DATASETS.items():
        rows, x, pooling, payloads = read_dataset(store, entry, dataset)
        if dict(rows=digest(rows), pooling=digest(pooling)) != references[short]:
            raise ValueError(f'Cohort/window mismatch: {entry["label"]}/{short}')
        if x.shape != (len(rows), entry['dimension']):
            raise ValueError('Wrong dimensions')
        provenance[short] = payloads
        for task in TASKS:
            if task.startswith(short + '_'):
                records.append(fit_score(x, rows, plans[task], folder / task, entry, task, probe))
                print('FIT_COMPLETE', entry['run_id'], entry['epoch'], task,
                      f'BA={records[-1]["balanced_accuracy"]:.4f}', flush=True)
        del x
    write_json(folder / 'provenance.json', dict(collection_id=entry['collection_id'],
               consumed_payloads=provenance, references=references, elapsed_seconds=time.monotonic()-started))
    return records


def render(output, records, controls, probe='standardized-balanced'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False,
                         'svg.fonttype': 'none', 'pdf.fonttype': 42})
    for metric, ylabel in [('balanced_accuracy', 'Balanced accuracy (%)'), ('macro_f1', 'Macro F1 (%)')]:
        fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
        for ax, task, title in zip(axes, TASKS, ['VB cell type · SST / VIP', 'VB brain regions · Beryl', 'IBL brain regions · Beryl']):
            for run_id, color in zip(ORDER, COLORS):
                points = sorted([r for r in records if r['run_id'] == run_id and r['task'] == task], key=lambda r:r['epoch'])
                ax.plot([r['epoch'] for r in points], [100*r[metric] for r in points], '-o',
                        color=color, linewidth=2.3, markersize=5, label=points[0]['variant'])
            rate = next(r for r in controls if r['task'] == task)
            ax.axhline(100*rate[metric], color='#777777', ls=':', lw=1.5, label='Firing rate only')
            n = next(r for r in records if r['task'] == task)
            ax.set_title(title + f'\n{n["eval_classes"]} classes · {n["eval_neurons"]:,} neurons · {n["eval_animals"]} eval animals', fontsize=12)
            ax.set(xlabel='Encoder pretraining epoch', ylabel=ylabel, xticks=list(range(5, 51, 5)))
            ax.grid(axis='y', alpha=.2)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=3, bbox_to_anchor=(.5, .025), frameon=False)
        title = 'plain logistic regression · raw embeddings, C=1, no class weighting' if probe == 'plain' else 'logistic regression refit at each checkpoint'
        fig.suptitle('Inductive NuCLR · ' + title, fontsize=15)
        fig.tight_layout(rect=(0, .16, 1, .94))
        for ext in ('png', 'pdf', 'svg'):
            fig.savefig(Path(output) / f'trajectories_{metric}.{ext}', dpi=180)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--workers', type=int, default=9)
    p.add_argument('--probe', choices=['standardized-balanced', 'plain'], default='standardized-balanced')
    args = p.parse_args()
    store = AnalysisStore()
    entries = sorted(json.loads((args.work / 'inventory.json').read_text()), key=lambda e:(ORDER.index(e['run_id']), e['epoch']))
    expected = {run: list(range(5, 51 if run == '061dk8lx' else 31, 5)) for run in ORDER}
    if {run: sorted(e['epoch'] for e in entries if e['run_id'] == run) for run in ORDER} != expected:
        raise ValueError('Incomplete or duplicate checkpoint inventory')
    atlas = store.resolve_path('results/cache/ibl_atlas_regions')
    source_names = ['scripts/decode_inductive_trajectories.py', 'scripts/compare_e10_visual_regions.py',
                    'scripts/decode_pretrain_eval_cell_types.py', 'scripts/decode_pretrain_eval_cosmos.py',
                    'scripts/decode_pretrain_eval_regions.py', 'src/artifacts/brain_region_decoding.py']
    recipe = dict(operation='inductive_decoding_trajectories', entries=entries,
                  classifier=dict(type='logistic_regression', scaling='none' if args.probe == 'plain' else 'train_only_standard', C=1.,
                                  solver='newton-cg', class_weight=None if args.probe == 'plain' else 'balanced',
                                  max_iter=1000, tol=1e-4, tuning=False, prediction='default argmax / binary threshold 0.5'),
                  region_support=dict(min_train_neurons=50, min_train_animals=5, atlas='Beryl gray matter'),
                  evaluation='same-dataset held-out eval animals; fresh decoder every epoch; no eval tuning',
                  cell_type='positively optotagged SST/VIP; all regions; positive rate',
                  region_metric='supported eval classes only; unsupported neurons excluded and counted',
                  representation='full-recording unit_mean',
                  verification='metadata/index hashes and consumed mean/count hashes; not full HDF5 rehash',
                  bootstrap='2000 animal-cluster resamples, seed42, mean recall over classes present in draw',
                  implementation=implementation_stamp(), source_hashes={f:file_digest(f) for f in source_names},
                  atlas_hashes={f:file_digest(atlas / f) for f in ('beryl.npy', 'allen_structure_tree.csv')})
    parents = [dict(kind='collections', id=e['collection_id']) for e in entries]
    with tracked_execution(store, 'inductive_decoding', recipe, name=f'Inductive trajectories · {args.probe} logreg', group='inductive-trajectories-20261207') as run:
        with store.build('analyses', recipe, label=f'Inductive trajectories: 5 runs, 34 checkpoints, {args.probe} logistic regression', parents=parents) as (stage, aid):
            write_json(args.work / 'status.json', dict(state='running', artifact_id=aid, run_url=run.url if run else None))
            if stage is not None:
                plans, references, metadata, controls = {}, {}, {}, []
                first = dict(entries[0], recipe=store.read('collections', entries[0]['collection_id'], verify=False)['recipe'])
                mapping = beryl_gray_mapping(atlas)
                for short, dataset in DATASETS.items():
                    rows, _, pooling, _ = read_dataset(store, first, dataset, with_embeddings=False)
                    check_partitions(rows)
                    metadata[short] = rows
                    references[short] = dict(rows=digest(rows), pooling=digest(pooling))
                    plans[short + '_region'] = region_plan(rows, mapping)
                    if short == 'VB':
                        plans['VB_cell_type'] = cell_plan(rows)
                check_partitions(metadata['VB'] + metadata['IBL'])
                catalog = json.loads((store.root / 'catalog/checkpoints.json').read_text())['checkpoints']
                training_evidence = []
                for run_id in ORDER:
                    checkpoint = next(c for c in catalog if c.get('run_id') == run_id)
                    split_path = store.resolve_path(checkpoint['dataset']['split_manifest'])
                    split = json.loads(split_path.read_text())
                    trained = {(d['dataset_id'], str(s)) for d in split['partitions']['pretrain'] for s in d['sessions']}
                    heldout = {(r['dataset_id'], r['session_id']) for rows in metadata.values() for r in rows if r['split'] == 'eval'}
                    if trained & heldout:
                        raise ValueError(f'Encoder saw eval sessions: {run_id}')
                    training_evidence.append(dict(run_id=run_id, split_path=str(split_path),
                        split_sha256=file_digest(split_path), split=split, eval_session_overlap=[],
                        configuration_source=checkpoint['configuration_source'],
                        configuration_sha256=file_digest(checkpoint['configuration_source'])))
                write_json(stage / 'encoder_training_splits.json', training_evidence)
                write_json(stage / 'plans.json', plans)
                write_json(stage / 'metadata.json', metadata)
                write_json(stage / 'reference.json', references)
                write_json(stage / 'inputs.json', entries)
                (stage / 'source').mkdir()
                for name in source_names:
                    shutil.copy2(name, stage / 'source' / Path(name).name)
                for task in TASKS:
                    rows = metadata[task.split('_')[0]]
                    x = np.array([r['firing_rate_hz'] for r in rows], dtype=float)[:, None]
                    controls.append(fit_score(x, rows, plans[task], stage / 'rate_control' / task,
                        dict(run_id='rate', variant='Firing rate only', epoch=0, collection_id=first['collection_id']), task, args.probe))
                write_csv(stage / 'rate_metrics.csv', controls)
                print('COHORTS', json.dumps([{k:r[k] for k in ['task','train_neurons','train_animals','eval_neurons','eval_animals','train_classes','eval_classes','unsupported_eval_neurons']} for r in controls]), flush=True)
                records = []
                with ProcessPoolExecutor(args.workers, mp_context=mp.get_context('spawn')) as pool:
                    futures = {pool.submit(evaluate, (str(store.root), e, plans, references, str(stage), args.probe)):e for e in entries}
                    for future in as_completed(futures):
                        records.extend(future.result())
                        write_json(args.work / 'progress.json', dict(completed_checkpoints=len(records)//3, total_checkpoints=len(entries), metrics=records))
                        if run:
                            run.log({'completed_checkpoints': len(records)//3})
                if len(records) != 102 or len({(r['run_id'],r['epoch'],r['task']) for r in records}) != 102:
                    raise ValueError('Incomplete results')
                records.sort(key=lambda r:(TASKS.index(r['task']), ORDER.index(r['run_id']), r['epoch']))
                write_csv(stage / 'metrics.csv', records)
                render(stage, records, controls, args.probe)
                write_json(stage / 'validation.json', dict(fits=102, rate_fits=3, all_converged=True,
                    cohorts_and_windows_identical=True, animal_session_leakage=False,
                    raw_coefficient_predictions_verified=True, metadata_hashes_verified=True,
                    full_collection_hdf5_bytes_rehashed=False))
        store.read('analyses', aid, verify=True)
        # Commit scientific results before optional media logging so a tracking
        # failure cannot remove completed fits from the publication staging area.
        media_logging = dict(state='not_logged')
        if run:
            try:
                import wandb
                output = store.path('analyses', aid)
                records = [json.loads(path.read_text()) for path in output.glob('*/E*/*/metrics.json')]
                columns = list(records[0])
                run.log({'metrics': wandb.Table(columns=columns, data=[[r[k] for k in columns] for r in records]),
                         'balanced_accuracy': wandb.Image(str(output / 'trajectories_balanced_accuracy.png')),
                         'macro_f1': wandb.Image(str(output / 'trajectories_macro_f1.png'))})
                media_logging = dict(state='submitted', run_url=run.url)
            except Exception as exc:
                media_logging = dict(state='failed', error=repr(exc), run_url=run.url)
                print('MEDIA_LOGGING_FAILED', repr(exc), flush=True)
        write_json(args.work / 'media_logging.json', media_logging)
        write_json(args.work / 'status.json', dict(state='completed', artifact_id=aid,
                   output=str(store.path('analyses', aid)), run_url=run.url if run else None,
                   media_logging=media_logging,
                   synchronization=read_receipt(store, 'analyses', aid)))
        print('COMPLETED', store.path('analyses', aid), flush=True)


if __name__ == '__main__':
    main()
