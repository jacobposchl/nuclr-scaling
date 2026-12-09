"""Fit fixed pretrain-to-eval SST/VIP readouts for the three fresh encoders."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import time

import numpy as np

from scripts.compare_e10_cell_types import bootstrap_scores
from scripts.compare_e10_visual_regions import read_dataset
from src.artifacts.store import ArtifactStore, digest, file_digest, implementation_stamp, write_json

VB = 'allen_visual_behavior'
TYPES = ('Sst', 'Vip')
EPOCHS = (5, 10, 15, 20, 25, 30)
VARIANTS = {'NuCLR-joint-pretrain537-42M': ('Joint 42M', 512),
            'NuCLR-VB-pretrain88-10M': ('VB-only 10.5M', 256),
            'NuCLR-IBL-pretrain391-10M': ('IBL-only 10.5M', 256)}
CONTROL = 'Firing rate only'


def write_csv(path, rows):
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_cohorts(rows):
    """Check all VB animals before restricting to labeled, active neurons."""
    if not rows or any(r['dataset_id'] != VB for r in rows):
        raise ValueError('Expected VB metadata')
    if len({r['unit_uid'] for r in rows}) != len(rows):
        raise ValueError('Duplicate neuron')
    if {r['split'] for r in rows} != {'pretrain', 'eval'}:
        raise ValueError('Expected explicit pretrain/eval partitions')
    subjects = {split: {r['subject_uid'] for r in rows if r['split'] == split}
                for split in ('pretrain', 'eval')}
    if subjects['pretrain'] & subjects['eval']:
        raise ValueError('Animal leakage across pretrain and eval')
    selected = []
    for i, row in enumerate(rows):
        if row.get('cell_type') not in TYPES or row['firing_rate_hz'] <= 0:
            continue
        if (row.get('optotagging_cre_positive') != 'True'
                or row.get('optotagged_cell_type') != row['cell_type']):
            raise ValueError('Cell-type label lacks matching positive optotagging evidence')
        selected.append(i)
    cohorts = {}
    for name in ('all_regions', 'visual_cortex'):
        indices = [i for i in selected if name == 'all_regions' or
                   (rows[i]['brain_region'].startswith('VIS') and not rows[i]['brain_region'].startswith('VISC'))]
        records = [{key: rows[i][key] for key in ('unit_uid', 'session_id', 'subject_uid',
                    'split', 'cell_type', 'brain_region', 'firing_rate_hz')} for i in indices]
        labels = np.array([r['cell_type'] for r in records])
        animals = np.array([r['subject_uid'] for r in records])
        splits = np.array([r['split'] for r in records])
        if any(len(set(labels[animals == animal])) != 1 for animal in set(animals)):
            raise ValueError('Expected one optotagged genotype per animal')
        coverage = []
        for split in ('pretrain', 'eval'):
            if set(labels[splits == split]) != set(TYPES):
                raise ValueError(f'{name}/{split} lacks a cell type')
            for label in TYPES:
                mask = (splits == split) & (labels == label)
                coverage.append(dict(cohort=name, split=split, cell_type=label,
                                     neurons=int(mask.sum()), animals=len(set(animals[mask]))))
        cohorts[name] = dict(indices=np.array(indices, dtype=int), records=records,
                             labels=labels, animals=animals, splits=splits, coverage=coverage)
    return cohorts


def fit_decoder(train_x, train_y, eval_x):
    """The fitting interface deliberately receives no evaluation labels."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    if set(train_y) != set(TYPES) or min(np.sum(train_y == c) for c in TYPES) < 2:
        raise ValueError('Need at least two training neurons per cell type')
    if not np.isfinite(train_x).all() or not np.isfinite(eval_x).all():
        raise ValueError('Nonfinite features')
    model = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto', priors=np.array([.5, .5]))
    model.fit(np.asarray(train_x, dtype=np.float64), train_y)
    np.testing.assert_array_equal(model.classes_, TYPES)
    return model, model.predict(np.asarray(eval_x, dtype=np.float64))


def score_features(features, cohort, folder, model_name, variant, epoch):
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, recall_score
    folder.mkdir(parents=True)
    train, test = cohort['splits'] == 'pretrain', cohort['splits'] == 'eval'
    model, predicted = fit_decoder(features[train], cohort['labels'][train], features[test])
    truth = cohort['labels'][test]
    recalls = recall_score(truth, predicted, labels=TYPES, average=None, zero_division=0)
    np.savez_compressed(folder / 'predictions.npz', unit_uid=np.array([r['unit_uid'] for r in cohort['records']])[test],
        labels=truth, animal=cohort['animals'][test], predictions=predicted,
        probabilities=model.predict_proba(features[test]), cell_types=np.array(TYPES),
        confusion_counts=confusion_matrix(truth, predicted, labels=TYPES))
    np.savez_compressed(folder / 'decoder.npz', classes=model.classes_, coef=model.coef_,
        intercept=model.intercept_, class_means=model.means_, priors=model.priors_)
    record = dict(model=model_name, variant=variant, epoch=epoch, dimensions=features.shape[1],
        train_neurons=int(train.sum()), train_animals=len(set(cohort['animals'][train])),
        eval_neurons=int(test.sum()), eval_animals=len(set(cohort['animals'][test])),
        balanced_accuracy=float(balanced_accuracy_score(truth, predicted)),
        macro_f1=float(f1_score(truth, predicted, average='macro', zero_division=0)),
        sst_recall=float(recalls[0]), vip_recall=float(recalls[1]), chance=.5)
    write_json(folder / 'metrics.json', record)
    return record


def evaluate(task):
    root, entry, reference, output = task
    store = ArtifactStore(root)
    manifest = store.read('collections', entry['collection_id'], verify=False)
    folder = store.path('collections', entry['collection_id'])
    index = json.loads((folder / 'index.json').read_text())
    # Check the published HDF5 bytes as well as the metadata checked by read_dataset.
    for session in index['sessions']:
        if session['dataset_id'] == VB:
            relative = session['shard'] + '/embeddings.h5'
            if file_digest(folder / relative) != manifest['files'][relative]:
                raise ValueError('Embedding checksum mismatch')
    rows, x, pooling, payloads = read_dataset(store, dict(entry, recipe=manifest['recipe']), VB)
    if digest(rows) != reference['rows'] or digest(pooling) != reference['pooling']:
        raise ValueError('Checkpoints differ in neurons, metadata, splits, or pooling windows')
    if x.shape[1] != entry['dimension']:
        raise ValueError('Unexpected embedding dimension')
    results = []
    for name, cohort in make_cohorts(rows).items():
        result = score_features(x[cohort['indices']], cohort, Path(output) / name / entry['label'],
                                entry['label'], entry['variant'], entry['epoch'])
        results.append(dict(cohort=name, **result))
    write_json(Path(output) / 'provenance' / (entry['label'] + '.json'),
               dict(collection_id=entry['collection_id'], consumed_payloads=payloads))
    print('CHECKPOINT_COMPLETE ' + entry['label'], flush=True)
    return results


def summarize(stage, cohorts, entries, metrics):
    comparisons = []
    for name, cohort in cohorts.items():
        test = cohort['splits'] == 'eval'
        predictions = {}
        for model in [CONTROL] + [entry['label'] for entry in entries]:
            with np.load(stage / name / model / 'predictions.npz', allow_pickle=False) as data:
                np.testing.assert_array_equal(data['labels'], cohort['labels'][test])
                np.testing.assert_array_equal(data['animal'], cohort['animals'][test])
                np.testing.assert_array_equal(data['unit_uid'],
                    np.array([r['unit_uid'] for r in cohort['records']])[test])
                predictions[model] = data['predictions'].copy()
        intervals, differences = bootstrap_scores(cohort['labels'][test], cohort['animals'][test], predictions)
        scores = {row['model']: row['balanced_accuracy'] for row in metrics if row['cohort'] == name}
        for row in metrics:
            if row['cohort'] == name:
                row['bootstrap_low'], row['bootstrap_high'] = intervals[row['model']]
        comparisons.extend(dict(cohort=name, balanced_accuracy_difference=scores[r['candidate']]-scores[r['baseline']],
                                **r) for r in differences)
    write_csv(stage / 'metrics.csv', metrics)
    write_csv(stage / 'paired_differences.csv', comparisons)


def render(stage, metrics):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True)
    for ax, cohort, title in zip(axes, ('all_regions', 'visual_cortex'), ('All labeled regions', 'Visual cortex')):
        for variant, color in zip([v[0] for v in VARIANTS.values()], ('#2878b5', '#d88b25', '#7b5ca5')):
            rows = sorted([r for r in metrics if r['cohort'] == cohort and r['variant'] == variant], key=lambda r:r['epoch'])
            ax.plot(EPOCHS, [100*r['balanced_accuracy'] for r in rows], '-o', color=color, label=variant)
            ax.fill_between(EPOCHS, [100*r['bootstrap_low'] for r in rows],
                            [100*r['bootstrap_high'] for r in rows], color=color, alpha=.12)
        baseline = next(r for r in metrics if r['cohort'] == cohort and r['model'] == CONTROL)
        ax.axhline(100*baseline['balanced_accuracy'], color='#555555', linestyle=':', label='Firing rate only')
        ax.axhline(50, color='#999999', linestyle='--', label='Chance')
        ax.set(title=f"{title}\n{baseline['eval_neurons']} eval neurons / {baseline['eval_animals']} animals",
               xlabel='Pretraining epoch', xticks=EPOCHS, ylim=(0,100))
        ax.grid(axis='y', alpha=.2)
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Held-out eval balanced accuracy (%)')
    axes[1].legend(fontsize=9, loc='lower right')
    fig.suptitle('SST vs VIP decoding: train on pretrain animals, test on fixed eval animals', fontsize=13)
    fig.text(.5,.02,'Shading: 95% animal-bootstrap intervals (3 SST and 2 VIP eval animals). No eval tuning.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0,.05,1,.94))
    for extension in ('png','pdf','svg'):
        fig.savefig(stage / f'cell_type_decoding_epochs.{extension}', dpi=180)
    plt.close(fig)


def run(args):
    started = time.monotonic()
    store = ArtifactStore(args.store)
    entries = json.loads(args.collections.read_text())
    keys = set()
    for entry in entries:
        prefix, epoch = entry['label'].rsplit('-E', 1)
        if prefix not in VARIANTS or int(epoch) != entry['epoch']:
            raise ValueError('Unexpected variant/checkpoint label')
        entry['variant'], entry['dimension'] = VARIANTS[prefix]
        if (prefix, entry['epoch']) in keys:
            raise ValueError('Duplicate checkpoint')
        keys.add((prefix, entry['epoch']))
    if keys != {(variant, epoch) for variant in VARIANTS for epoch in EPOCHS}:
        raise ValueError('Need all 18 requested checkpoints')
    first = entries[0]
    manifest = store.read('collections', first['collection_id'], verify=False)
    rows, _, pooling, _ = read_dataset(store, dict(first, recipe=manifest['recipe']), VB, with_embeddings=False)
    cohorts = make_cohorts(rows)
    reference = dict(rows=digest(rows), pooling=digest(pooling))
    coverage = [row for cohort in cohorts.values() for row in cohort['coverage']]
    write_json(args.work / 'preflight.json', dict(reference=reference, coverage=coverage,
        all_vb_animals={split:len({r['subject_uid'] for r in rows if r['split']==split}) for split in ('pretrain','eval')},
        animal_overlap=[], checkpoint_count=len(entries)))
    recipe = dict(operation='pretrain_eval_vb_cell_types_v1', models=entries, reference=reference,
        selection='Positive-rate verified optotagged SST/VIP; all VB regions primary; VIS excluding VISC secondary',
        protocol='Fit only pretrain partition (train+validation); evaluate once per checkpoint on fixed eval animals',
        decoder='LDA lsqr, automatic covariance shrinkage, equal class priors; no tuning or epoch selection',
        controls=['Raw firing rate only'], metric='Balanced accuracy; macro F1 and class recalls',
        uncertainty='2000 paired bootstrap draws resampling eval animals within cell type, seed42; fixed fitted decoders',
        runner_sha256=file_digest(__file__), bootstrap_sha256=file_digest(Path(__file__).with_name('compare_e10_cell_types.py')),
        reader_sha256=file_digest(Path(__file__).with_name('compare_e10_visual_regions.py')), implementation=implementation_stamp())
    status = dict(state='fitting', completed_checkpoints=0, total_checkpoints=len(entries))
    write_json(args.work / 'status.json', status)
    with store.build('analyses', recipe, 'Pretrain-to-eval cell-type decoding across three encoders and six epochs',
                     [dict(kind='collections',id=e['collection_id']) for e in entries]) as (stage, aid):
        if stage is not None:
            (stage / 'provenance').mkdir()
            shutil.copyfile(__file__, stage / 'runner.py')
            write_csv(stage / 'coverage.csv', coverage)
            metrics = []
            for name, cohort in cohorts.items():
                (stage / name).mkdir()
                write_csv(stage / name / 'cohort.csv', cohort['records'])
                features = np.array([[r['firing_rate_hz']] for r in cohort['records']])
                metrics.append(dict(cohort=name, **score_features(features, cohort, stage / name / CONTROL, CONTROL, CONTROL, 0)))
            tasks = [(str(store.root), entry, reference, str(stage)) for entry in entries]
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn')) as pool:
                futures = [pool.submit(evaluate, task) for task in tasks]
                for future in as_completed(futures):
                    metrics.extend(future.result())
                    status['completed_checkpoints'] += 1
                    write_json(args.work / 'status.json', status)
            metrics.sort(key=lambda r:(r['cohort'], r['variant'], r['epoch']))
            summarize(stage, cohorts, entries, metrics)
            render(stage, metrics)
            write_json(stage / 'index.json', dict(metrics='metrics.csv', coverage='coverage.csv',
                plots=['cell_type_decoding_epochs.png','cell_type_decoding_epochs.pdf','cell_type_decoding_epochs.svg'],
                checkpoint_count=18, decoder_fits=36, control_fits=2, animal_overlap=[],
                caveats=['Only VB supports labeled cell types plus dedicated eval partition here.',
                    'Five labeled eval animals, including only two VIP animals: uncertainty is substantial.',
                    'All-regions scores can reflect region composition; visual-cortex subset is also reported.',
                    'Joint encoder is 42M; single-dataset encoders are 10.5M.',
                    'Intervals condition on one encoder seed and fixed decoders; no correction for multiple comparisons.']))
    result = dict(state='completed', analysis_id=aid, path=str(store.path('analyses', aid)),
                  completed_checkpoints=18, elapsed_seconds=time.monotonic()-started)
    write_json(args.work / 'completed.json', result)
    write_json(args.work / 'status.json', result)
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store', type=Path, required=True)
    parser.add_argument('--collections', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        parser.error('Run in an explicitly authorized existing compute allocation')
    if args.workers < 1 or args.workers > int(os.environ.get('SLURM_CPUS_PER_TASK','1')):
        parser.error('Worker count exceeds allocated CPU budget')
    args.work.mkdir(parents=True, exist_ok=True)
    try:
        run(args)
    except Exception as error:
        write_json(args.work / 'status.json', dict(state='failed', error=f'{type(error).__name__}: {error}'))
        raise


if __name__ == '__main__':
    main()
