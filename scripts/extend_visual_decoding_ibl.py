"""Add IBL to the saved VB/VC visual-area probe trajectories without refitting Allen."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path

from scripts.plot_rate_encoding_epochs import DATASETS
from scripts.plot_visual_region_decoding_epochs import write_csv

IBL = DATASETS[2]


def evaluate(task):
    import h5py
    import numpy as np
    from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score
    from src.artifacts.brain_region_decoding import animal_folds, beryl_gray_mapping, region_cohorts, region_probe
    from src.artifacts.store import ArtifactStore, digest, file_digest, write_json
    store_root, source_id, entry, atlas, output = task
    store, output = ArtifactStore(store_root), Path(output)
    output.mkdir()
    reference = store.path('analyses', source_id) / entry['label']
    collection = store.path('collections', entry['collection_id'])
    manifest = store.read('collections', entry['collection_id'], verify=False)
    if manifest['recipe'] != entry['recipe']:
        raise ValueError('Collection recipe mismatch')
    payloads = {p['shard']: p for p in json.loads((reference / 'consumed_payloads.json').read_text())}
    rows, arrays, pooling, consumed = [], [], [], []
    for number, selection in enumerate(entry['recipe']['selection']):
        if selection['dataset_id'] != IBL:
            continue
        shard = f'session-{number:05d}'
        expected = payloads[shard]
        for filename in ('units.json', 'windows.json'):
            actual = file_digest(collection / shard / filename)
            if actual != expected['metadata_sha256'][filename] or actual != manifest['files'][f'{shard}/{filename}']:
                raise ValueError('Metadata checksum mismatch')
        metadata = json.loads((collection / shard / 'units.json').read_text())
        with h5py.File(collection / shard / 'embeddings.h5', 'r') as handle:
            values = handle['unit_mean'][:]
        if hashlib.sha256(values.tobytes()).hexdigest() != expected['unit_mean_sha256']:
            raise ValueError('Embeddings changed since the firing-rate analysis')
        if len(metadata) != len(values) or any(r['dataset_id'] != IBL for r in metadata):
            raise ValueError('Invalid neuron metadata')
        rows.extend(metadata)
        arrays.append(values)
        pooling.append(dict(session=selection['session_id'], windows_sha256=expected['metadata_sha256']['windows.json']))
        consumed.append(expected)
    if not rows or len({r['unit_uid'] for r in rows}) != len(rows):
        raise ValueError('Missing or duplicated IBL neurons')
    x = np.concatenate(arrays)
    mapping = beryl_gray_mapping(atlas)
    mapping = {key: value if value and value.startswith('VIS') and not value.startswith('VISC') else None
               for key, value in mapping.items()}
    cohorts, coverage = region_cohorts(rows, mapping, min_neurons=50, min_animals=5)
    indices = cohorts[IBL]
    labels = np.array([mapping[rows[i]['brain_region']] for i in indices])
    groups = np.array([rows[i]['subject_uid'] for i in indices])
    folds = animal_folds(labels, groups)
    assignments = np.empty(len(indices), dtype=int)
    for fold, (_, test) in enumerate(folds):
        assignments[test] = fold
    cohort = [dict(unit_uid=rows[i]['unit_uid'], dataset=IBL, animal=groups[j], area=labels[j],
                   fold=int(assignments[j]), firing_rate_hz=rows[i]['firing_rate_hz']) for j, i in enumerate(indices)]
    variant, epoch = entry['label'].rsplit('-E', 1)
    epoch = int(epoch)
    features = [('full', x[indices].astype(np.float64))]
    if variant == 'NuCLR-RD':
        layout = entry['recipe']['embedding_layout']
        if layout['rate_coordinate'] != 0 or layout['content_coordinates'] != list(range(1, x.shape[1])):
            raise ValueError('Unexpected RD coordinate layout')
        features.append(('content_only', x[indices, 1:].astype(np.float64)))
    if variant == 'NuCLR' and epoch == 5:
        features.append(('firing_rate_only', np.array([[rows[i]['firing_rate_hz']] for i in indices])))
    metrics, fold_records, recalls, predictions = [], [], [], []
    classes = np.unique(labels)
    for representation, values in features:
        print(f'FIT {entry["label"]} IBL {representation}: {len(labels)} neurons, '
              f'{len(classes)} areas, {len(set(groups))} animals', flush=True)
        predicted, fold_ids, stats = region_probe(values, labels, folds)
        np.testing.assert_array_equal(assignments, fold_ids)
        key = dict(variant=variant, epoch=epoch, dataset=IBL, representation=representation)
        record = dict(**key, neurons=len(labels), animals=len(set(groups)), regions=len(classes),
            dimensions=values.shape[1], balanced_accuracy=float(balanced_accuracy_score(labels, predicted)),
            macro_f1=float(f1_score(labels, predicted, average='macro')), chance=1 / len(classes))
        metrics.append(record)
        fold_records.extend(dict(**key, **row) for row in stats)
        recalls.extend(dict(**key, area=str(area), recall=float(score)) for area, score in
                       zip(classes, recall_score(labels, predicted, labels=classes, average=None, zero_division=0)))
        predictions.extend(dict(**key, unit_uid=rows[i]['unit_uid'], animal=groups[j], area=labels[j],
                                fold=int(fold_ids[j]), predicted=predicted[j]) for j, i in enumerate(indices))
        print(json.dumps(record), flush=True)
    for filename, records in [('metrics.csv', metrics), ('fold_metrics.csv', fold_records),
                              ('region_recall.csv', recalls), ('predictions.csv', predictions),
                              ('cohort.csv', cohort), ('region_coverage.csv', coverage)]:
        write_csv(output / filename, records)
    result = dict(label=entry['label'], metrics=metrics, cohort_identity=digest(cohort),
                  pooling_identity=digest(pooling), consumed_payloads=consumed)
    write_json(output / 'provenance.json', result)
    return result


def plot(folder, metrics, content=False):
    import matplotlib.pyplot as plt
    names = ['Allen Visual Behavior', 'Allen Visual Coding', 'IBL']
    fig, axes = plt.subplots(1, 3, figsize=(16, 6), sharey=True)
    fig.subplots_adjust(left=.06, right=.99, top=.76, bottom=.24, wspace=.08)
    for ax, dataset, name in zip(axes, DATASETS, names):
        for variant, color, marker in [('NuCLR', '#2769b3', 'o'), ('NuCLR-RD', '#d45a38', 's')]:
            space = 'content_only' if content and variant == 'NuCLR-RD' else 'full'
            selected = sorted([r for r in metrics if r['dataset'] == dataset and r['variant'] == variant
                               and r['representation'] == space], key=lambda r: r['epoch'])
            ax.plot([r['epoch'] for r in selected], [100*r['balanced_accuracy'] for r in selected],
                    color=color, marker=marker, linewidth=2.2, label=variant)
        rate = next(r for r in metrics if r['dataset'] == dataset and r['representation'] == 'firing_rate_only')
        ax.axhline(100*rate['balanced_accuracy'], color='#888888', linestyle=':', label='Firing rate only')
        ax.axhline(100*rate['chance'], color='#555555', linestyle='--', linewidth=1, label='Chance')
        ax.set(title=f"{name} · {rate['regions']} areas\n{rate['neurons']:,} neurons · {rate['animals']} animals",
               xlabel='Epoch', xticks=[5, 10, 15, 20, 25, 30], xlim=(4, 31), ylim=(0, 100))
        ax.grid(axis='y', color='#e5e7eb')
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Animal-held-out balanced accuracy (%)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, .07), ncols=4, frameon=False)
    subtitle = 'NuCLR-RD content coordinates only' if content else 'Full embeddings'
    fig.suptitle(f'Visual cortical area decoding across pretraining\n{subtitle} · five-fold linear probe', fontsize=15)
    fig.text(.5, .025, 'Animals held out from probe fitting only; all were included in encoder pretraining. '
             'Supported area sets differ by dataset.', ha='center', fontsize=9)
    stem = 'visual_region_decoding_content_only' if content else 'visual_region_decoding'
    for extension in ('png', 'pdf', 'svg'):
        fig.savefig(folder / f'{stem}.{extension}', dpi=200, facecolor='white', bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--reference', required=True)
    parser.add_argument('--rate-source', required=True)
    parser.add_argument('--extraction', type=Path, required=True)
    parser.add_argument('--store', type=Path, default=Path('artifacts'))
    parser.add_argument('--atlas', type=Path, default=Path('artifacts/.working/cache/ibl_atlas_regions'))
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        raise RuntimeError('Use an existing CPU allocation')
    if not 1 <= args.workers <= int(os.environ['SLURM_CPUS_PER_TASK']):
        raise ValueError('Invalid worker count')
    import matplotlib
    matplotlib.use('Agg')
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json
    store = ArtifactStore(args.store)
    reference = store.read('analyses', args.reference)
    rate_source = store.read('analyses', args.rate_source)
    if reference['recipe']['operation'] != 'visual_cortical_area_decoding_trajectories_v1':
        raise ValueError('Expected the previous VB/VC visual-area analysis')
    plan_hash = file_digest(args.extraction / 'plan.json')
    if plan_hash != reference['recipe']['extraction_plan_sha256'] or plan_hash != rate_source['recipe']['plan_sha256']:
        raise ValueError('Extraction plans do not match')
    for filename, checksum in reference['recipe']['atlas_files'].items():
        if file_digest(args.atlas / filename) != checksum:
            raise ValueError('Atlas changed')
    entries = json.loads((args.extraction / 'plan.json').read_text())['collections']
    with (store.path('analyses', args.reference) / 'metrics.csv').open() as stream:
        original = list(csv.DictReader(stream))
    for row in original:
        for key in ('epoch', 'neurons', 'animals', 'regions', 'dimensions'):
            row[key] = int(row[key])
        for key in ('balanced_accuracy', 'macro_f1', 'chance'):
            row[key] = float(row[key])
    recipe = dict(operation='visual_area_decoding_with_ibl_v1', reference=args.reference, rate_source=args.rate_source,
        script_sha256=file_digest(__file__), implementation=implementation_stamp(),
        atlas_files=reference['recipe']['atlas_files'], selection=reference['recipe']['selection'],
        probe=reference['recipe']['probe'], validation=reference['recipe']['validation'],
        reuse='VB/VC metrics reused exactly; only IBL probes fitted; IBL neurons/windows/folds matched across checkpoints',
        verification='IBL unit_mean checksums from published rate analysis; published metadata checksums; full HDF5 payload not reread',
        caveat='Supported visual-area sets differ across datasets. Animal holdout applies to probes, not pretraining.')
    with store.build('analyses', recipe, 'Visual-area decoding: Allen VB, Allen VC and IBL',
                     [dict(kind='analyses', id=s) for s in (args.reference, args.rate_source)]) as (stage, aid):
        if stage is not None:
            tasks = [(str(store.root), args.rate_source, entry, str(args.atlas.resolve()), str(stage / entry['label']))
                     for entry in entries]
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn')) as pool:
                results = list(pool.map(evaluate, tasks))
            for key in ('cohort_identity', 'pooling_identity'):
                if len({r[key] for r in results}) != 1:
                    raise ValueError(f'Mismatched IBL {key}')
            metrics = original + [row for result in results for row in result['metrics']]
            write_csv(stage / 'metrics.csv', metrics)
            write_json(stage / 'provenance.json', results)
            plot(stage, metrics)
            plot(stage, metrics, content=True)
            write_json(stage / 'index.json', dict(primary_plot='visual_region_decoding.png',
                secondary_plot='visual_region_decoding_content_only.png', metrics='metrics.csv',
                original_allen_analysis=args.reference, caveat=recipe['caveat']))
    result = dict(analysis_id=aid, directory=str(store.path('analyses', aid)))
    write_json(args.extraction / 'visual_region_decoding_all_datasets.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
