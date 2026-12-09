"""Matched brain-region and verified cell-type probes for 42M deep E5 and E10."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

from scripts.compare_all_regions_epochs import select_cohort as region_cohort
from scripts.compare_e10_visual_regions import accuracy_interval, read_dataset
from scripts.plot_visual_region_decoding_epochs import write_csv
from scripts.visual_cortex_cell_types import bootstrap_scores, select_cohort as cell_cohort

DATASETS = ('allen_visual_behavior', 'allen_visual_coding', 'ibl_brain_wide_bench_2026')
NAMES = dict(zip(DATASETS, ('Allen Visual Behavior', 'Allen Visual Coding', 'IBL')))
EPOCHS = (5, 10)
MODEL_KEYS = ('epoch_5', 'epoch_10', 'rate_only')
LABELS = ('E5', 'E10', 'Firing rate only')
REGION_REFERENCE = '8f7ec57a22fff17142e5918b95a88ddc127e636412d4317498979dba9a86fd01'
CELL_REFERENCE = '38fe46fbe526e53b69ef0191d2c1352b8becfe7e9dedf9dc9e6eff50842b2316'


def load_entries(store, collections):
    entries = []
    for epoch, collection in zip(EPOCHS, collections, strict=True):
        manifest = store.read('collections', collection)
        recipe = manifest['recipe']
        checkpoint = store.read('checkpoints', recipe['checkpoint_id'])
        training = checkpoint['recipe']['training']
        if training['completed_epochs'] != epoch or training['family'] != 'NuCLR-42M-deep-standard':
            raise ValueError('Expected 42M deep checkpoints in E5, E10 order')
        index = json.loads((store.path('collections', collection) / 'index.json').read_text())
        if index['dimension'] != 256 or len(index['sessions']) != 613:
            raise ValueError('Expected full 256-dimensional deep embeddings')
        if recipe['output'] != 'unit_mean' or 'embedding_layout' in recipe:
            raise ValueError('Expected standard NuCLR unit means')
        if entries and dict(recipe, checkpoint_id=entries[0]['checkpoint_id']) != entries[0]['recipe']:
            raise ValueError('Epoch extraction protocols differ')
        entries.append(dict(epoch=epoch, collection_id=collection, checkpoint_id=recipe['checkpoint_id'],
                            dimension=256, recipe=recipe))
    return entries


def select_task(rows, task, dataset, atlas, coding_labels):
    from src.artifacts.brain_region_decoding import beryl_gray_mapping
    if task == 'brain_region':
        selected, labels, animals, folds, assignments, cohort, coverage = region_cohort(
            rows, beryl_gray_mapping(atlas), dataset)
    else:
        selected, cohort, labels, animals, folds, assignments = cell_cohort(rows, coding_labels)
        coverage = [dict(cell_type=label, neurons=int(sum(labels == label)),
                        animals=len(set(animals[labels == label]))) for label in sorted(set(labels))]
    return selected, labels, animals, folds, assignments, cohort, coverage


def evaluate_task(arguments):
    import numpy as np
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, recall_score
    from src.artifacts.brain_region_decoding import paired_animal_bootstrap, region_probe
    from src.artifacts.store import ArtifactStore, digest, write_json
    root, entries, task, dataset, atlas, coding_labels, output_path = arguments
    store, output = ArtifactStore(root), Path(output_path)
    output.mkdir(parents=True)
    predictions, records, fold_records, recalls, consumed = {}, [], [], [], []
    reference = None
    started = time.monotonic()
    print(f'START {task} {dataset}', flush=True)
    for entry in entries:
        rows, x, pooling, payloads = read_dataset(store, entry, dataset)
        identities = dict(rows=digest(rows), pooling=digest(pooling))
        if reference is None:
            reference = identities
            selected, labels, animals, folds, assignments, cohort, coverage = select_task(
                rows, task, dataset, atlas, coding_labels)
            reference['cohort'] = digest(cohort)
            classes = np.unique(labels)
            unit_uids = np.array([r['unit_uid'] for r in cohort])
            previous_id = REGION_REFERENCE if task == 'brain_region' else CELL_REFERENCE
            with np.load(store.path('analyses', previous_id) / dataset / 'model_0/predictions.npz',
                         allow_pickle=False) as previous:
                for key, values in dict(unit_uid=unit_uids, labels=labels, animal=animals, folds=assignments).items():
                    np.testing.assert_array_equal(values, previous[key], err_msg=f'Previous cohort changed: {key}')
            write_csv(output / 'cohort.csv', cohort)
            write_csv(output / 'coverage.csv', coverage)
            rate_features = np.array([[rows[i]['firing_rate_hz']] for i in selected])
        elif identities != {key:reference[key] for key in identities}:
            raise ValueError('Epoch neuron metadata or pooling differs')
        features = [(f"epoch_{entry['epoch']}", x[selected].astype(np.float64), entry['epoch'])]
        if entry['epoch'] == EPOCHS[-1]:
            features.append(('rate_only', rate_features, 0))
        for key, values, epoch in features:
            predicted, fold_ids, fold_stats = region_probe(values, labels, folds)
            np.testing.assert_array_equal(fold_ids, assignments)
            predictions[key] = predicted
            metric = dict(task=task, dataset=dataset, model=key, epoch=epoch,
                dimensions=values.shape[1], neurons=len(labels), animals=len(set(animals)),
                classes=len(classes), balanced_accuracy=float(balanced_accuracy_score(labels, predicted)),
                macro_f1=float(f1_score(labels, predicted, average='macro')), chance=1/len(classes))
            records.append(metric)
            fold_records.extend(dict(task=task, dataset=dataset, model=key, **r) for r in fold_stats)
            recalls.extend(dict(task=task, dataset=dataset, model=key, label=str(label), recall=float(value),
                                neurons=int(sum(labels == label)), animals=len(set(animals[labels == label])))
                           for label, value in zip(classes, recall_score(labels, predicted, labels=classes,
                                                                        average=None, zero_division=0)))
            print('FIT_COMPLETE', json.dumps(metric), flush=True)
        consumed.append(dict(collection_id=entry['collection_id'], payloads=payloads))
        del x, features
    if task == 'cell_type':
        intervals, _ = bootstrap_scores(labels, animals, predictions)
        # Use the established stratified paired bootstrap for the epoch contrast.
        _, differences = bootstrap_scores(labels, animals,
            {key:predictions[key] for key in MODEL_KEYS[:2]})
        low, high = differences[0]['bootstrap_low'], differences[0]['bootstrap_high']
        with np.load(store.path('analyses', CELL_REFERENCE) / dataset / 'rate_control/predictions.npz',
                     allow_pickle=False) as old:
            np.testing.assert_array_equal(predictions['rate_only'], old['predictions'])
    else:
        intervals = {key:accuracy_interval(labels, animals, values) for key, values in predictions.items()}
        low, high = paired_animal_bootstrap(labels, animals, predictions['epoch_5'], predictions['epoch_10'])
    for record in records:
        record['bootstrap_low'], record['bootstrap_high'] = map(float, intervals[record['model']])
    by_key = {r['model']:r for r in records}
    difference = dict(task=task, dataset=dataset, baseline='epoch_5', candidate='epoch_10',
        balanced_accuracy_difference=by_key['epoch_10']['balanced_accuracy']-by_key['epoch_5']['balanced_accuracy'],
        bootstrap_low=float(low), bootstrap_high=float(high))
    arrays = dict(unit_uid=unit_uids, labels=labels, animal=animals, folds=assignments, classes=classes)
    for key, values in predictions.items():
        arrays[key] = values
        arrays[key+'_confusion'] = confusion_matrix(labels, values, labels=classes)
    np.savez_compressed(output / 'predictions.npz', **arrays)
    for filename, values in [('metrics.csv', records), ('fold_metrics.csv', fold_records),
                             ('recalls.csv', recalls), ('paired_difference.csv', [difference])]:
        write_csv(output / filename, values)
    write_json(output / 'consumed_payloads.json', consumed)
    result = dict(task=task, dataset=dataset, metrics=records, difference=difference,
        reference=reference, previous_cohort_and_folds_matched=True,
        previous_rate_control_reproduced=(task == 'cell_type'), elapsed_seconds=time.monotonic()-started)
    write_json(output / 'index.json', result)
    print('TASK_COMPLETE', json.dumps(dict(task=task, dataset=dataset, elapsed_seconds=result['elapsed_seconds'])), flush=True)
    return result


def render(stage, results):
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import PercentFormatter
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':11, 'svg.fonttype':'none', 'pdf.fonttype':42,
                         'axes.spines.top':False, 'axes.spines.right':False})
    for task, title in [('brain_region', 'Brain-region decoding'), ('cell_type', 'Cell-type decoding')]:
        selected = [r for r in results if r['task'] == task]
        fig, axes = plt.subplots(1, len(selected), figsize=(5*len(selected), 5.8), squeeze=False, sharey=True)
        fig.subplots_adjust(left=.075, right=.985, top=.74, bottom=.24, wspace=.22)
        for ax, result in zip(axes[0], selected):
            rows = {r['model']:r for r in result['metrics']}
            y = np.array([rows[k]['balanced_accuracy'] for k in MODEL_KEYS])*100
            lows = np.array([rows[k]['bootstrap_low'] for k in MODEL_KEYS])*100
            highs = np.array([rows[k]['bootstrap_high'] for k in MODEL_KEYS])*100
            ax.bar(range(3), y, color=['#367b9c', '#d0783a', '#b6bec7'], width=.65)
            # Draw interval endpoints directly; bootstrap intervals need not enclose the point estimate.
            ax.vlines(range(3), lows, highs, color='#354352', linewidth=1.3)
            for i, value in enumerate(y):
                ax.hlines([lows[i], highs[i]], i-.08, i+.08, color='#354352', linewidth=1.3)
                ax.text(i, highs[i]+2.2, f'{value:.1f}%', ha='center', fontsize=11)
            ax.axhline(rows['epoch_5']['chance']*100, color='#7e8895', linestyle='--', linewidth=1)
            count = rows['epoch_5']
            ax.set(title=f"{NAMES[result['dataset']]}\n{count['classes']} classes · {count['neurons']:,} neurons · {count['animals']} animals",
                   ylim=(0, 100), xticks=range(3), xticklabels=['Epoch 5', 'Epoch 10', 'Rate only'])
            ax.yaxis.set_major_formatter(PercentFormatter())
            ax.grid(axis='y', alpha=.18); ax.set_axisbelow(True)
            delta = result['difference']
            ax.text(.5, -.19, f"E10 − E5: {100*delta['balanced_accuracy_difference']:+.2f} pp\n"
                    f"95% paired CI [{100*delta['bootstrap_low']:+.2f}, {100*delta['bootstrap_high']:+.2f}]",
                    transform=ax.transAxes, ha='center', fontsize=10)
        axes[0, 0].set_ylabel('Balanced accuracy')
        fig.suptitle(f'42M deep · {title}', fontsize=21, fontweight='bold', y=.97)
        subtitle = ('Beryl regions with ≥50 active neurons and ≥5 animals per dataset' if task == 'brain_region' else
                    'Verified visual-cortex labels · VB: SST / VIP · VC: PV / SST / VIP')
        fig.text(.5, .885, subtitle, ha='center', fontsize=11)
        fig.text(.075, .085, 'Same neurons and five animal-held-out folds at both epochs. Shrinkage LDA; dashed line: chance.', fontsize=9)
        fig.text(.075, .045, '95% intervals resample animals with fixed predictions. Decoder test animals were included in encoder pretraining.', fontsize=9)
        if task == 'cell_type':
            fig.text(.075, .01, 'Exploratory: limited labeled animals; region and firing-rate distributions differ across types.', fontsize=9)
        for suffix in ('png', 'pdf', 'svg'):
            fig.savefig(stage / f'{task}_deep_e5_e10.{suffix}', dpi=200, facecolor='white')
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(__doc__)
    for key in ('store', 'work', 'atlas', 'coding-labels'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--collections', nargs=2, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--threads-per-worker', type=int, default=6)
    parser.add_argument('--expected-job-id', required=True, help='Existing user-authorized allocation')
    args = parser.parse_args()
    if os.environ.get('SLURM_JOB_ID') != args.expected_job_id or not os.environ.get('SLURM_STEP_ID', '').isdigit():
        raise RuntimeError('Use the specified existing user-authorized allocation')
    if min(args.workers, args.threads_per_worker) < 1 or args.workers*args.threads_per_worker > int(os.environ['SLURM_CPUS_PER_TASK']):
        raise ValueError('CPU budget exceeded')
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        if int(os.environ[key]) != args.threads_per_worker:
            raise ValueError(f'Incorrect thread limit: {key}')
    import matplotlib
    matplotlib.use('Agg')
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json
    store = ArtifactStore(args.store)
    args.work.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    def publish(state, **extra):
        write_json(args.work / '.status.tmp', dict(state=state, job_id=os.environ['SLURM_JOB_ID'],
            step_id=os.environ['SLURM_STEP_ID'], updated_at=datetime.now(timezone.utc).isoformat(),
            elapsed_seconds=time.monotonic()-started, **extra))
        (args.work / '.status.tmp').replace(args.work / 'status.json')

    try:
        publish('validating')
        entries = load_entries(store, args.collections)
        previous = {kind:store.read('analyses', aid) for kind, aid in
                    [('brain_region', REGION_REFERENCE), ('cell_type', CELL_REFERENCE)]}
        label_hash = file_digest(args.coding_labels)
        if label_hash != previous['cell_type']['recipe']['coding_labels_sha256']:
            raise ValueError('Previous cell-type labels changed')
        atlas_hashes = {name:file_digest(args.atlas/name) for name in ('allen_structure_tree.csv', 'beryl.npy')}
        if any(atlas_hashes != manifest['recipe']['atlas'] for manifest in previous.values()):
            raise ValueError('Previous atlas changed')
        script_paths = [p for p in Path(__file__).parent.glob('*.py')]
        scripts = {p.name:file_digest(p) for p in sorted(script_paths)}
        implementation = implementation_stamp()
        recipe = dict(operation='42m_deep_e5_e10_region_cell_decoding_v1', entries=entries,
            brain_region_selection='Beryl_gray_positive_rate_min50neurons_min5animals_per_dataset',
            cell_type_selection='raw_VIS_prefix_verified_positive_optotagging_existing_label_subset; VB_SST_VIP; VC_PV_SST_VIP',
            validation='five_stratified_animal_folds_seed42_exactly_matched_to_previous_analyses',
            probe='LDA_lsqr_auto_shrinkage_equal_priors_no_tuning', control='raw_mean_firing_rate_only_same_folds',
            uncertainty='2000_paired_animal_bootstraps_seed42_fixed_OOF; cell_types_stratified_by_type; brain_regions_present_classes',
            region_reference=REGION_REFERENCE, cell_reference=CELL_REFERENCE, atlas=atlas_hashes,
            coding_labels_sha256=label_hash, implementation=implementation, scripts=scripts,
            limitations=['Decoder test animals were included in encoder pretraining.',
                         'Cell-type labels limited to verified visual-cortex subsets; IBL has no verified cell-type task.',
                         'Cell-type region and firing-rate distributions are not matched.',
                         'Intervals exclude encoder seed and decoder refit variability.'])
        parents = [dict(kind='collections', id=e['collection_id']) for e in entries]
        parents += [dict(kind='analyses', id=aid) for aid in (REGION_REFERENCE, CELL_REFERENCE)]
        with store.build('analyses', recipe, '42M deep E5 versus E10: brain-region and cell-type decoding', parents) as (stage, aid):
            if stage is not None:
                tasks = [(str(store.root), entries, task, dataset, str(args.atlas), str(args.coding_labels),
                          str(stage/task/dataset)) for task in ('brain_region', 'cell_type')
                         for dataset in (DATASETS if task == 'brain_region' else DATASETS[:2])]
                results = []
                publish('decoding', completed=0, total=len(tasks))
                with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn')) as pool:
                    futures = [pool.submit(evaluate_task, task) for task in tasks]
                    for future in as_completed(futures):
                        results.append(future.result())
                        publish('decoding', completed=len(results), total=len(tasks))
                results.sort(key=lambda r:(r['task'], DATASETS.index(r['dataset'])))
                assert len(results) == 5 and all(r['previous_cohort_and_folds_matched'] for r in results)
                assert sum(r['previous_rate_control_reproduced'] for r in results) == 2
                publish('rendering', completed=5, total=5)
                write_csv(stage/'metrics.csv', [m for r in results for m in r['metrics']])
                write_csv(stage/'paired_differences.csv', [r['difference'] for r in results])
                write_json(stage/'results.json', results)
                render(stage, results)
                if (file_digest(args.coding_labels) != label_hash or implementation_stamp() != implementation
                        or {p.name:file_digest(p) for p in sorted(script_paths)} != scripts
                        or {name:file_digest(args.atlas/name) for name in atlas_hashes} != atlas_hashes):
                    raise ValueError('Analysis implementation or annotations changed')
                write_json(stage/'index.json', dict(primary_plots=['brain_region_deep_e5_e10.png', 'cell_type_deep_e5_e10.png'],
                    metrics='metrics.csv', paired_differences='paired_differences.csv',
                    previous_cohorts_and_folds_matched=True, previous_cell_rate_controls_reproduced=True,
                    limitations=recipe['limitations']))
        store.read('analyses', aid)
        result = dict(analysis_id=aid, directory=str(store.path('analyses', aid)), elapsed_seconds=time.monotonic()-started)
        write_json(args.work/'completed.json', result)
        publish('complete', analysis_id=aid, directory=result['directory'])
        print('COMPLETE', json.dumps(result), flush=True)
    except BaseException as error:
        publish('failed', error=f'{type(error).__name__}: {error}')
        raise


if __name__ == '__main__':
    main()
