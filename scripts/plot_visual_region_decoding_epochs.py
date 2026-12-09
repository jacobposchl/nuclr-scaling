"""Animal-held-out visual-area decoding trajectories from completed VB/VC shards.

Run only within an existing CPU Slurm allocation. Reuses the established
five-fold shrinkage-LDA probe; never reads the large window-level embeddings.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path

from scripts.plot_variant_centroid_distances import DATASETS, collect_checkpoint


def write_csv(path, rows):
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(task):
    import h5py
    import numpy as np
    from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score
    from src.artifacts.brain_region_decoding import (
        animal_folds, beryl_gray_mapping, region_cohorts, region_probe,
    )
    from src.artifacts.store import digest, file_digest, write_json

    root, entry, atlas, output = task
    verified = collect_checkpoint((root, entry))
    root, output = Path(root), Path(output)
    output.mkdir()
    rows, arrays = [], []
    for payload in verified['consumed_payloads']:
        folder = root / entry['collection_id'] / payload['shard']
        if file_digest(folder / 'units.json') != payload['metadata_sha256']['units.json']:
            raise ValueError('Metadata changed after verification')
        metadata = json.loads((folder / 'units.json').read_text())
        with h5py.File(folder / 'embeddings.h5', 'r') as source:
            values = source['unit_mean'][:]
        if hashlib.sha256(values.tobytes()).hexdigest() != payload['unit_mean_sha256']:
            raise ValueError('Embeddings changed after verification')
        rows.extend(metadata)
        arrays.append(values)
    x = np.concatenate(arrays)
    mapping = beryl_gray_mapping(atlas)
    # Beryl merges cortical layers; VISC denotes visceral, not visual, cortex.
    mapping = {key: value if value and value.startswith('VIS') and not value.startswith('VISC') else None
               for key, value in mapping.items()}
    cohorts, coverage = region_cohorts(rows, mapping, min_neurons=50, min_animals=5)
    metrics, fold_records, recalls, predictions, cohort = [], [], [], [], []
    variant, epoch = verified['row']['variant'], verified['row']['epoch']
    for dataset, indices in cohorts.items():
        labels = np.array([mapping[rows[i]['brain_region']] for i in indices])
        groups = np.array([rows[i]['subject_uid'] for i in indices])
        folds = animal_folds(labels, groups)
        assignments = np.empty(len(indices), dtype=int)
        for fold, (_, test) in enumerate(folds):
            assignments[test] = fold
        for j, i in enumerate(indices):
            cohort.append(dict(unit_uid=rows[i]['unit_uid'], dataset=dataset, animal=groups[j],
                               area=labels[j], fold=int(assignments[j]),
                               firing_rate_hz=rows[i]['firing_rate_hz']))
        features = [('full', x[indices].astype(np.float64))]
        if variant == 'NuCLR-RD':
            features.append(('content_only', x[indices, 1:].astype(np.float64)))
        if variant == 'NuCLR' and epoch == 5:
            features.append(('firing_rate_only', np.array([[rows[i]['firing_rate_hz']] for i in indices])))
        classes = np.unique(labels)
        for representation, values in features:
            print(f'FIT {entry["label"]} {dataset} {representation}: {len(labels)} neurons, '
                  f'{len(classes)} areas, {len(set(groups))} animals', flush=True)
            predicted, fold_ids, stats = region_probe(values, labels, folds)
            if not np.array_equal(assignments, fold_ids):
                raise ValueError('Probe changed the fold assignment')
            key = dict(variant=variant, epoch=epoch, dataset=dataset, representation=representation)
            record = dict(**key, neurons=len(labels), animals=len(set(groups)), regions=len(classes),
                          dimensions=values.shape[1], balanced_accuracy=float(balanced_accuracy_score(labels, predicted)),
                          macro_f1=float(f1_score(labels, predicted, average='macro')), chance=1 / len(classes))
            metrics.append(record)
            fold_records.extend(dict(**key, **row) for row in stats)
            recalls.extend(dict(**key, area=str(area), recall=float(score)) for area, score in
                           zip(classes, recall_score(labels, predicted, labels=classes, average=None, zero_division=0)))
            predictions.extend(dict(**key, unit_uid=rows[i]['unit_uid'], animal=groups[j],
                                    area=labels[j], fold=int(fold_ids[j]), predicted=predicted[j])
                               for j, i in enumerate(indices))
            print(json.dumps(record), flush=True)
    for filename, records in [('metrics.csv', metrics), ('fold_metrics.csv', fold_records),
                              ('region_recall.csv', recalls), ('predictions.csv', predictions),
                              ('cohort.csv', cohort), ('region_coverage.csv', coverage)]:
        write_csv(output / filename, records)
    result = dict(label=entry['label'], metrics=metrics, cohort_identity=digest(cohort),
                  pooling_identity=verified['cohort_identity'], consumed_payloads=verified['consumed_payloads'])
    write_json(output / 'provenance.json', result)
    return result


def plot(path, metrics, content=False):
    import matplotlib.pyplot as plt
    names = dict(zip(DATASETS, ['Allen Visual Behavior', 'Allen Visual Coding']))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), sharey=True, layout='constrained')
    for ax, dataset in zip(axes, DATASETS):
        for variant, color, marker in [('NuCLR', '#2769b3', 'o'), ('NuCLR-RD', '#d45a38', 's')]:
            space = 'content_only' if content and variant == 'NuCLR-RD' else 'full'
            selected = sorted([r for r in metrics if r['dataset'] == dataset and r['variant'] == variant
                               and r['representation'] == space], key=lambda r: r['epoch'])
            ax.plot([r['epoch'] for r in selected], [100*r['balanced_accuracy'] for r in selected],
                    color=color, marker=marker, linewidth=2.2, label=variant)
        rate = next(r for r in metrics if r['dataset'] == dataset and r['representation'] == 'firing_rate_only')
        ax.axhline(100*rate['balanced_accuracy'], color='#888888', linestyle=':', label='Firing rate only')
        ax.axhline(100*rate['chance'], color='#555555', linestyle='--', linewidth=1, label='Chance')
        ax.set(title=f"{names[dataset]} · {rate['regions']} areas\n"
                     f"{rate['neurons']:,} neurons · {rate['animals']} animals",
               xlabel='Epoch', xticks=[5, 10, 15, 20, 25, 30], xlim=(4, 31), ylim=(0, 100))
        ax.grid(axis='y', color='#e5e7eb')
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(frameon=False, fontsize=9, loc='center right')
    axes[0].set_ylabel('Animal-held-out balanced accuracy (%)')
    subtitle = 'NuCLR-RD content coordinates only' if content else 'Full embeddings'
    fig.suptitle(f'Visual cortical area decoding across pretraining\n{subtitle} · five-fold linear probe', fontsize=15)
    fig.supxlabel('Animals held out from probe fitting only; all were included in encoder pretraining.', fontsize=9)
    for extension in ('png', 'pdf', 'svg'):
        fig.savefig(Path(path).with_suffix('.' + extension), dpi=200, facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--extraction', type=Path, required=True)
    parser.add_argument('--store', type=Path, default=Path('artifacts'))
    parser.add_argument('--atlas', type=Path, default=Path('artifacts/.working/cache/ibl_atlas_regions'))
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        raise RuntimeError('Use an existing CPU Slurm allocation, never the login node')
    if not 1 <= args.workers <= int(os.environ['SLURM_CPUS_PER_TASK']):
        raise ValueError('Invalid CPU worker count')
    import matplotlib
    matplotlib.use('Agg')
    from src.artifacts.store import ArtifactStore, digest, file_digest, implementation_stamp, write_json
    root = args.extraction.resolve(strict=True)
    entries = json.loads((root / 'plan.json').read_text())['collections']
    expected = {'NuCLR': [5, 10, 15, 20, 25, 30], 'NuCLR-RD': [5, 10, 15, 20, 25, 29]}
    if sorted(e['label'] for e in entries) != sorted(f'{variant}-E{epoch}' for variant, epochs in expected.items() for epoch in epochs):
        raise ValueError('Unexpected checkpoint set')
    recipe = dict(operation='visual_cortical_area_decoding_trajectories_v1', datasets=list(DATASETS),
        extraction_plan_sha256=file_digest(root / 'plan.json'), script_sha256=file_digest(__file__),
        loader_sha256=file_digest(Path(__file__).with_name('plot_variant_centroid_distances.py')),
        implementation=implementation_stamp(),
        atlas_files={name: file_digest(args.atlas / name) for name in ('allen_structure_tree.csv', 'beryl.npy')},
        selection='Beryl VIS areas excluding VISC; positive rate; >=50 neurons and >=5 animals per area per dataset',
        validation='five_stratified_animal_folds_within_dataset_seed42; exact_same_neurons_and_folds_across_models',
        probe='LDA_lsqr_auto_shrinkage_uniform_class_priors_no_tuning',
        features='time_averaged_neuron_embeddings; full_and_RD_content_only; rate_only_control',
        metric='pooled_out_of_fold_macro_recall', epochs=expected,
        verification='completed shard metadata checksums and consumed unit_mean checksums; full window payload not reread')
    store = ArtifactStore(args.store)
    for entry in entries:
        checkpoint = store.read('checkpoints', entry['checkpoint_id'])
        if checkpoint['recipe']['training']['completed_epochs'] != int(entry['label'].split('-E')[-1]):
            raise ValueError('Checkpoint epoch mismatch')
    parents = [dict(kind='checkpoints', id=e['checkpoint_id']) for e in entries]
    with store.build('analyses', recipe, 'Visual cortical area decoding across epochs', parents) as (stage, aid):
        if stage is not None:
            tasks = [(str(root), entry, str(args.atlas.resolve()), str(stage / entry['label'])) for entry in entries]
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn')) as pool:
                results = list(pool.map(evaluate, tasks))
            for key in ('cohort_identity', 'pooling_identity'):
                if len({r[key] for r in results}) != 1:
                    raise ValueError(f'Model comparisons use mismatched {key}')
            metrics = [row for result in results for row in result['metrics']]
            write_csv(stage / 'metrics.csv', metrics)
            write_json(stage / 'provenance.json', dict(results=results, consumed_payloads_sha256=digest(results)))
            plot(stage / 'visual_region_decoding', metrics)
            plot(stage / 'visual_region_decoding_content_only', metrics, content=True)
            write_json(stage / 'index.json', dict(primary_plot='visual_region_decoding.png',
                secondary_plot='visual_region_decoding_content_only.png', metrics='metrics.csv',
                caveat='Probe-held-out animals were seen in encoder pretraining. Single seed; curves are point estimates.',
                details='Each checkpoint folder contains OOF predictions, fixed cohorts, area recall, fold scores and input hashes.'))
    result = dict(analysis_id=aid, directory=str(store.path('analyses', aid)))
    write_json(root / 'visual_region_decoding_analysis.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
