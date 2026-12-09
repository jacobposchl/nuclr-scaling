"""Matched six-area E10 comparison: VB-only NuCLR versus multi-dataset NuCLR/RD."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import combinations
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

from scripts.plot_visual_region_decoding_epochs import write_csv

DATASETS = ('allen_visual_behavior', 'allen_visual_coding', 'ibl_brain_wide_bench_2026')
REGIONS = ('VISal', 'VISam', 'VISl', 'VISp', 'VISpm', 'VISrl')
MODELS = ('NuCLR VB-only', 'NuCLR VB+VC+IBL', 'NuCLR-RD VB+VC+IBL')


def read_dataset(store, entry, dataset, with_embeddings=True):
    import h5py
    import numpy as np
    from src.artifacts.store import file_digest
    folder = store.path('collections', entry['collection_id'])
    manifest = store.read('collections', entry['collection_id'], verify=False)
    if manifest['recipe'] != entry['recipe']:
        raise ValueError('Collection recipe mismatch')
    if file_digest(folder / 'index.json') != manifest['files']['index.json']:
        raise ValueError('Corrupt collection index')
    index = json.loads((folder / 'index.json').read_text())
    rows, arrays, pooling, payloads = [], [], [], []
    for session in index['sessions']:
        if session['dataset_id'] != dataset:
            continue
        shard = session['shard']
        checksums = {}
        for name in ('units.json', 'windows.json'):
            checksums[name] = file_digest(folder / shard / name)
            if checksums[name] != manifest['files'][f'{shard}/{name}']:
                raise ValueError('Metadata checksum mismatch')
        metadata = json.loads((folder / shard / 'units.json').read_text())
        bounds = json.loads((folder / shard / 'windows.json').read_text())
        if len(metadata) != session['units'] or len(bounds) != session['windows']:
            raise ValueError('Invalid session population or window count')
        if any(r['dataset_id'] != dataset or r['session_id'] != session['session_id'] for r in metadata):
            raise ValueError('Incorrect session metadata')
        rows.extend(metadata)
        pooling.append(dict(session=session['session_id'], windows_sha256=checksums['windows.json']))
        payload = dict(shard=shard, metadata_sha256=checksums)
        if with_embeddings:
            with h5py.File(folder / shard / 'embeddings.h5', 'r') as handle:
                values, counts = handle['unit_mean'][:], handle['observation_count'][:]
            if values.shape != (len(metadata), index['dimension']) or not np.isfinite(values).all():
                raise ValueError('Invalid embeddings')
            if counts.shape != (len(metadata),) or not np.all(counts == len(bounds)):
                raise ValueError('Incomplete window averaging')
            arrays.append(values)
            payload.update(unit_mean_sha256=hashlib.sha256(values.tobytes()).hexdigest(),
                           observation_count_sha256=hashlib.sha256(counts.tobytes()).hexdigest(),
                           published_hdf5_sha256=manifest['files'][f'{shard}/embeddings.h5'])
        payloads.append(payload)
    if not rows or len({r['unit_uid'] for r in rows}) != len(rows):
        raise ValueError('Missing or duplicated neurons')
    return rows, np.concatenate(arrays) if arrays else None, pooling, payloads


def select_cohort(rows, mapping):
    import numpy as np
    from src.artifacts.brain_region_decoding import animal_folds
    unknown = {r['brain_region'] for r in rows} - mapping.keys()
    if unknown:
        raise ValueError(f'Unknown atlas labels: {unknown}')
    selected = np.array([i for i, row in enumerate(rows)
                         if row['firing_rate_hz'] > 0 and mapping[row['brain_region']] in REGIONS])
    labels = np.array([mapping[rows[i]['brain_region']] for i in selected])
    groups = np.array([rows[i]['subject_uid'] for i in selected])
    if set(labels) != set(REGIONS):
        raise ValueError('All six requested regions must be present')
    coverage = [dict(region=region, neurons=int(sum(labels == region)),
                     animals=len(set(groups[labels == region]))) for region in REGIONS]
    if any(r['neurons'] < 50 or r['animals'] < 3 for r in coverage):
        raise ValueError('Insufficient support for requested six-region comparison')
    folds = animal_folds(labels, groups)
    fold_ids = np.full(len(labels), -1, dtype=int)
    for fold, (_, test) in enumerate(folds):
        fold_ids[test] = fold
    if np.any(fold_ids < 0):
        raise ValueError('Incomplete animal holdout')
    return selected, labels, groups, folds, fold_ids, coverage


def accuracy_interval(labels, groups, predictions, repeats=2000):
    import numpy as np
    classes, y = np.unique(labels, return_inverse=True)
    animals, g = np.unique(groups, return_inverse=True)
    counts = np.zeros((len(animals), len(classes)))
    correct = np.zeros_like(counts)
    np.add.at(counts, (g, y), 1)
    np.add.at(correct, (g, y), (predictions == labels).astype(float))
    weights = np.random.default_rng(42).multinomial(len(animals), np.full(len(animals), 1/len(animals)), repeats)
    denominators = weights @ counts
    recalls = np.divide(weights @ correct, denominators,
                        out=np.full_like(denominators, np.nan), where=denominators > 0)
    return np.quantile(np.nanmean(recalls, axis=1), [.025, .975])


def evaluate(task):
    import numpy as np
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, recall_score
    from src.artifacts.brain_region_decoding import beryl_gray_mapping, paired_animal_bootstrap, region_probe
    from src.artifacts.store import ArtifactStore, digest, write_json
    root, entries, dataset, atlas, output = task
    models = tuple(entry['model'] for entry in entries)
    if len(set(models)) != len(models):
        raise ValueError('Model names must be unique')
    store, output = ArtifactStore(root), Path(output)
    output.mkdir()
    mapping = beryl_gray_mapping(atlas)
    reference, pooling_reference = None, None
    metrics, fold_records, recalls, predictions, differences, provenance = [], [], [], {}, [], []
    arrays = {}
    for model_index, entry in enumerate(entries):
        rows, x, pooling, payloads = read_dataset(store, entry, dataset)
        if reference is None:
            reference, pooling_reference = rows, pooling
            selected, labels, groups, folds, fold_ids, coverage = select_cohort(rows, mapping)
            cohort = [dict(unit_uid=rows[i]['unit_uid'], dataset=dataset, animal=str(groups[j]),
                           area=str(labels[j]), fold=int(fold_ids[j]), firing_rate_hz=rows[i]['firing_rate_hz'])
                      for j, i in enumerate(selected)]
            arrays.update(unit_uid=np.array([r['unit_uid'] for r in cohort]), labels=labels,
                          animal=groups, folds=fold_ids, regions=np.array(REGIONS))
        elif rows != reference or pooling != pooling_reference:
            raise ValueError('Models differ in neurons, metadata, rates, ordering or windows')
        if 'embedding_layout' in entry['recipe']:
            layout = entry['recipe']['embedding_layout']
            if layout['rate_coordinate'] != 0 or layout['content_coordinates'] != list(range(1, x.shape[1])):
                raise ValueError('Unexpected RD content layout')
            x = x[:, 1:]
        print(f'FIT {entry["model"]} {dataset}: {len(selected)} neurons', flush=True)
        predicted, assignments, stats = region_probe(x[selected].astype(np.float64), labels, folds)
        np.testing.assert_array_equal(assignments, fold_ids)
        low, high = accuracy_interval(labels, groups, predicted)
        key = dict(model=entry['model'], epoch=entry.get('epoch', 10), dataset=dataset)
        record = dict(**key, neurons=len(selected), animals=len(set(groups)), regions=6, dimensions=x.shape[1],
            balanced_accuracy=float(balanced_accuracy_score(labels, predicted)),
            macro_f1=float(f1_score(labels, predicted, average='macro')),
            bootstrap_low=float(low), bootstrap_high=float(high), chance=1/6)
        metrics.append(record)
        fold_records.extend(dict(**key, **row) for row in stats)
        recalls.extend(dict(**key, region=region, recall=float(score)) for region, score in zip(
            REGIONS, recall_score(labels, predicted, labels=REGIONS, average=None, zero_division=0)))
        predictions[entry['model']] = predicted
        arrays[f'model_{model_index}_predictions'] = predicted
        arrays[f'model_{model_index}_confusion_counts'] = confusion_matrix(labels, predicted, labels=REGIONS)
        provenance.append(dict(model=entry['model'], collection_id=entry['collection_id'], consumed_payloads=payloads))
        print(json.dumps(record), flush=True)
        del x
    for baseline, candidate in combinations(models, 2):
        low, high = paired_animal_bootstrap(labels, groups, predictions[baseline], predictions[candidate])
        differences.append(dict(dataset=dataset, baseline=baseline, candidate=candidate,
            balanced_accuracy_difference=float(balanced_accuracy_score(labels, predictions[candidate]) -
                                               balanced_accuracy_score(labels, predictions[baseline])),
            bootstrap_low=float(low), bootstrap_high=float(high)))
    arrays['model_names'] = np.array(models)
    np.savez_compressed(output / 'predictions.npz', **arrays)
    for filename, values in [('metrics.csv', metrics), ('fold_metrics.csv', fold_records),
                             ('region_recall.csv', recalls), ('cohort.csv', cohort),
                             ('region_coverage.csv', coverage), ('paired_differences.csv', differences)]:
        write_csv(output / filename, values)
    write_json(output / 'consumed_payloads.json', provenance)
    result = dict(dataset=dataset, metrics=metrics, recalls=recalls, differences=differences,
                  cohort_identity=digest(cohort), pooling_identity=digest(pooling_reference))
    write_json(output / 'index.json', result)
    return result


def plot(folder, results):
    import numpy as np
    import matplotlib.pyplot as plt
    colors = ['#7562b5', '#2769b3', '#d45a38']
    names = ['Allen Visual Behavior', 'Allen Visual Coding', 'IBL']
    ticks = ['NuCLR\nVB only', 'NuCLR\nVB+VC+IBL', 'NuCLR-RD\nVB+VC+IBL']
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.8), sharey=True)
    fig.subplots_adjust(left=.06, right=.99, bottom=.24, top=.78, wspace=.10)
    for ax, dataset, title in zip(axes, DATASETS, names):
        records = next(r['metrics'] for r in results if r['dataset'] == dataset)
        records = [next(r for r in records if r['model'] == model) for model in MODELS]
        scores = np.array([r['balanced_accuracy'] for r in records])*100
        ax.bar(range(3), scores, color=colors, width=.65)
        for i, row in enumerate(records):
            low, high = 100*row['bootstrap_low'], 100*row['bootstrap_high']
            ax.vlines(i, low, high, color='#333333', linewidth=1.4)
            ax.hlines([low, high], i-.07, i+.07, color='#333333', linewidth=1.4)
            ax.text(i, max(high, scores[i])+2, f'{scores[i]:.1f}%', ha='center', fontsize=11)
        ax.axhline(100/6, color='#777777', linestyle='--', linewidth=1)
        ax.set(title=f"{title}\n{records[0]['neurons']:,} neurons · {records[0]['animals']} animals",
               xticks=range(3), xticklabels=ticks, ylim=(0, 105))
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y', alpha=.2)
    axes[0].set_ylabel('Animal-held-out balanced accuracy (%)')
    fig.suptitle('E10 visual-area decoding: VB-only versus multi-dataset pretraining\n'
                 'Six shared regions · identical neurons and five animal folds per dataset', fontsize=14)
    fig.text(.5, .05, 'VISal · VISam · VISl · VISp · VISpm · VISrl | Dashed line: 16.7% chance | RD: content coordinates only\n'
             'Whiskers: 95% animal-bootstrap intervals on fixed probe predictions. IBL VISal: 86 neurons / 3 animals.\n'
             'E10 matches epoch count, not training steps or learning-rate schedule. Animal holdout applies to probe fitting.',
             ha='center', fontsize=9)
    for suffix in ('png', 'pdf', 'svg'):
        fig.savefig(folder / f'e10_visual_region_comparison.{suffix}', dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), layout='constrained')
    for ax, dataset, title in zip(axes, DATASETS, names):
        rows = next(r['recalls'] for r in results if r['dataset'] == dataset)
        matrix = np.array([[next(r['recall'] for r in rows if r['model'] == model and r['region'] == region)
                            for region in REGIONS] for model in MODELS])*100
        im = ax.imshow(matrix, vmin=0, vmax=100, cmap='Blues', aspect='auto')
        ax.set(title=title, xticks=range(6), xticklabels=REGIONS, yticks=range(3), yticklabels=ticks)
        for i in range(3):
            for j in range(6):
                ax.text(j, i, f'{matrix[i,j]:.0f}', ha='center', va='center',
                        color='white' if matrix[i,j] > 55 else 'black', fontsize=10)
    fig.colorbar(im, ax=axes, label='Held-out recall (%)', shrink=.8)
    fig.suptitle('E10 decoding by visual area · same six-region task in every dataset')
    for suffix in ('png', 'pdf', 'svg'):
        fig.savefig(folder / f'e10_visual_region_recall.{suffix}', dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--single', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--atlas', type=Path, default=Path('artifacts/.working/cache/ibl_atlas_regions'))
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        raise RuntimeError('Use an existing compute allocation')
    if not 1 <= args.workers <= int(os.environ['SLURM_CPUS_PER_TASK']):
        raise ValueError('Invalid worker count')
    import matplotlib
    matplotlib.use('Agg')
    from src.artifacts.brain_region_decoding import beryl_gray_mapping
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json
    store = ArtifactStore('artifacts')
    args.work.mkdir(parents=True, exist_ok=True)
    original = json.loads((args.reference / 'plan.json').read_text())['collections']
    multi = [dict(next(e for e in original if e['label'] == label), model=model)
             for label, model in zip(('NuCLR-E10', 'NuCLR-RD-E10'), MODELS[1:])]
    mapping = beryl_gray_mapping(args.atlas)
    preflight = []
    for dataset in DATASETS:
        rows, _, _, _ = read_dataset(store, multi[0], dataset, with_embeddings=False)
        selected, labels, groups, folds, fold_ids, coverage = select_cohort(rows, mapping)
        preflight.append(dict(dataset=dataset, neurons=len(selected), animals=len(set(groups)),
                              regions=coverage, every_training_fold_has_all_six_regions=True))
    write_json(args.work / 'preflight.json', preflight)
    print('PREFLIGHT ' + json.dumps(preflight), flush=True)
    if args.preflight_only:
        return
    print('WAITING_FOR_VB_ONLY_EXTRACTION', flush=True)
    while not (args.single / 'completed.json').exists():
        if (args.single / 'analysis_commands_completed.json').exists():
            raise RuntimeError('Extraction command ended without published collections')
        time.sleep(10)
    single = json.loads((args.single / 'plan.json').read_text())['collections']
    completed = json.loads((args.single / 'completed.json').read_text())['collections']
    if len(single) != 1 or {e['collection_id'] for e in single} != {e['collection_id'] for e in completed}:
        raise ValueError('VB-only extraction incomplete')
    entries = [dict(single[0], model=MODELS[0]), *multi]
    for entry in entries:
        manifest = store.read('checkpoints', entry['checkpoint_id'])
        if manifest['recipe']['training']['completed_epochs'] != 10:
            raise ValueError('All checkpoints must be E10')
        if entry['recipe']['selection'] != entries[0]['recipe']['selection'] or entry['recipe']['window'] != entries[0]['recipe']['window']:
            raise ValueError('Models use different session/window selections')
        if entry['recipe']['sources'] != entries[0]['recipe']['sources']:
            raise ValueError('Models use different source versions')
        if entry['recipe']['dtype'] != entries[0]['recipe']['dtype']:
            raise ValueError('Inference precision mismatch')
    recipe = dict(operation='six_shared_visual_regions_e10_v1',
        models=[dict(model=e['model'], collection_id=e['collection_id']) for e in entries], regions=list(REGIONS),
        selection='same_positive_rate_neurons_all_reference_windows; six_requested_regions; >=50_neurons_and_3_animals',
        probe='LDA_lsqr_auto_shrinkage_equal_priors; no_hyperparameter_tuning',
        validation='five_StratifiedGroupKFold_animal_folds_seed42_within_dataset; identical_across_models',
        uncertainty='2000_animal_bootstrap_draws_fixed_OOF_predictions; paired_model_differences; present_classes_per_draw',
        RD='content_coordinates_only', script_sha256=file_digest(__file__), implementation=implementation_stamp(),
        atlas_files={name: file_digest(args.atlas / name) for name in ('allen_structure_tree.csv', 'beryl.npy')},
        caveat='E10 matches epochs, not updates/data exposure or LR schedules (VB-only 10-epoch schedule versus multi 30). '
               'Animal holdout applies to probe fitting; VB-only encoder never pretrained on VC/IBL. '
               'IBL VISal has only three animals; some test folds omit it, but all training folds contain all six classes. '
               'Bootstrap does not capture encoder seed or probe refit uncertainty.')
    with store.build('analyses', recipe, 'E10 comparison on six shared visual regions',
                     [dict(kind='collections', id=e['collection_id']) for e in entries]) as (stage, aid):
        if stage is not None:
            tasks = [(str(store.root), entries, dataset, str(args.atlas.resolve()), str(stage / dataset)) for dataset in DATASETS]
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn')) as pool:
                results = list(pool.map(evaluate, tasks))
            for name in ('metrics', 'recalls', 'differences'):
                write_csv(stage / f'{name}.csv', [row for result in results for row in result[name]])
            write_json(stage / 'results.json', results)
            write_json(stage / 'preflight.json', preflight)
            plot(stage, results)
            write_json(stage / 'index.json', dict(primary_plot='e10_visual_region_comparison.png',
                region_plot='e10_visual_region_recall.png', caveat=recipe['caveat']))
    result = dict(analysis_id=aid, directory=str(store.path('analyses', aid)))
    write_json(args.work / 'completed.json', result)
    print('COMPARISON_COMPLETE ' + json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
