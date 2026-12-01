"""Plot VB–VC centroid trajectories from completed multi-checkpoint session shards.

Reads only unit means, observation counts and metadata, not all window arrays.
Completed VB/VC shards may be analyzed while other datasets are still extracting.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import re


DATASETS = ('allen_visual_behavior', 'allen_visual_coding')


def collect_checkpoint(task):
    import h5py
    import numpy as np
    from src.artifacts.store import digest, file_digest
    root, entry = task
    root = Path(root)
    match = re.fullmatch(r'(NuCLR(?:-RD)?)-E(\d+)', entry['label'])
    if not match:
        raise ValueError(f"Unexpected checkpoint label: {entry['label']}")
    variant, epoch = match[1], int(match[2])
    sums, counts, session_counts = {}, {}, {}
    cohort, provenance = [], []
    seen = set()
    for number, selection in enumerate(entry['recipe']['selection']):
        dataset = selection['dataset_id']
        if dataset not in DATASETS:
            continue
        shard = f'session-{number:05d}'
        folder = root/entry['collection_id']/shard
        marker = json.loads((folder/'complete.json').read_text())
        summary = marker['summary']
        if summary['dataset_id'] != dataset or summary['session_id'] != selection['session_id']:
            raise ValueError('Session metadata mismatch')
        hashes = {name: file_digest(folder/name) for name in ('units.json', 'windows.json')}
        if any(marker['files'][name] != value for name, value in hashes.items()):
            raise ValueError('Completed shard metadata checksum mismatch')
        rows = json.loads((folder/'units.json').read_text())
        bounds = json.loads((folder/'windows.json').read_text())
        with h5py.File(folder/'embeddings.h5', 'r') as source:
            values = source['unit_mean'][:]
            observations = source['observation_count'][:]
        if (values.ndim != 2 or values.shape[0] != len(rows) or len(rows) != summary['units']
                or len(bounds) != summary['windows'] or observations.shape != (len(rows),)
                or not np.all(observations == len(bounds)) or not np.isfinite(values).all()):
            raise ValueError('Invalid unit means or pooling window counts')
        uids = [row['unit_uid'] for row in rows]
        if any(row['dataset_id'] != dataset for row in rows) or len(set(uids)) != len(uids) or seen.intersection(uids):
            raise ValueError('Invalid dataset labels or duplicate units')
        seen.update(uids)
        sums[dataset] = sums.get(dataset, np.zeros(values.shape[1], dtype=np.float64)) + values.sum(axis=0, dtype=np.float64)
        counts[dataset] = counts.get(dataset, 0) + len(rows)
        session_counts[dataset] = session_counts.get(dataset, 0) + 1
        cohort.append(dict(dataset=dataset, session=selection['session_id'], units=uids,
                           windows_sha256=hashes['windows.json']))
        provenance.append(dict(shard=shard, dataset=dataset, session=selection['session_id'],
            metadata_sha256=hashes, completed_hdf5_sha256=marker['files']['embeddings.h5'],
            unit_mean_sha256=hashlib.sha256(values.tobytes()).hexdigest(),
            observation_count_sha256=hashlib.sha256(observations.tobytes()).hexdigest(),
            shape=list(values.shape), dtype=str(values.dtype)))
    if set(sums) != set(DATASETS):
        raise ValueError('Both VB and VC must be present')
    centers = {d: sums[d]/counts[d] for d in DATASETS}
    difference = centers[DATASETS[0]] - centers[DATASETS[1]]
    layout = entry['recipe'].get('embedding_layout')
    if variant == 'NuCLR-RD':
        if layout is None or layout['rate_coordinate'] != 0:
            raise ValueError('RD content coordinates must be explicitly declared')
        content = layout['content_coordinates']
        if content != list(range(1, len(difference))):
            raise ValueError('Unexpected RD layout')
        content_distance = float(np.linalg.norm(difference[content]))
        rate_gap = float(difference[layout['rate_coordinate']])
        np.testing.assert_allclose(np.linalg.norm(difference)**2,
                                   content_distance**2 + rate_gap**2, rtol=1e-12)
    else:
        if layout is not None:
            raise ValueError('Baseline unexpectedly declares a rate coordinate')
        content_distance, rate_gap = float(np.linalg.norm(difference)), None
    recipe = entry['recipe']
    identity = digest(dict(cohort=cohort, sources=[s for s in recipe['sources'] if s['dataset_id'] in DATASETS],
        extraction={key: recipe[key] for key in ('window', 'population', 'normalization', 'device', 'dtype')}))
    row = dict(variant=variant, epoch=epoch, centroid_distance=float(np.linalg.norm(difference)),
               content_only_distance=content_distance, vb_minus_vc_rate_coordinate=rate_gap,
               vb_neurons=counts[DATASETS[0]], vc_neurons=counts[DATASETS[1]],
               vb_sessions=session_counts[DATASETS[0]], vc_sessions=session_counts[DATASETS[1]],
               dimensions=len(difference), collection_id=entry['collection_id'], checkpoint_id=entry['checkpoint_id'])
    print(f"MEASURED {entry['label']} distance={row['centroid_distance']:.6f}", flush=True)
    return dict(row=row, cohort_identity=identity, centroids={k: v.tolist() for k, v in centers.items()},
                consumed_payloads=provenance)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--extraction', type=Path, required=True)
    parser.add_argument('--store', type=Path, default=Path('artifacts'))
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        raise RuntimeError('Run inside the existing CPU analysis allocation')
    if args.workers < 1 or args.workers > int(os.environ['SLURM_CPUS_PER_TASK']):
        raise ValueError('Workers exceed the allocated CPUs')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from src.artifacts.store import ArtifactStore, digest, file_digest, write_json
    root = args.extraction.resolve(strict=True)
    entries = json.loads((root/'plan.json').read_text())['collections']
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn')) as pool:
        results = list(pool.map(collect_checkpoint, [(str(root), entry) for entry in entries]))
    if len({r['cohort_identity'] for r in results}) != 1:
        raise ValueError('Checkpoints do not use the same neurons, windows and extraction settings')
    results.sort(key=lambda r: (r['row']['variant'], r['row']['epoch']))
    rows = [r['row'] for r in results]
    if len({(r['variant'], r['epoch']) for r in rows}) != len(rows):
        raise ValueError('Duplicate variant/epoch')
    expected = {'NuCLR': [5, 10, 15, 20, 25, 30], 'NuCLR-RD': [5, 10, 15, 20, 25, 29]}
    for variant, epochs in expected.items():
        if [r['epoch'] for r in rows if r['variant'] == variant] != epochs:
            raise ValueError(f'Missing requested checkpoint epochs for {variant}')
    store = ArtifactStore(args.store)
    for row in rows:
        manifest = store.read('checkpoints', row['checkpoint_id'])
        if manifest['recipe']['training']['completed_epochs'] != row['epoch']:
            raise ValueError('Checkpoint epoch provenance mismatch')
    recipe = dict(operation='variant_vb_vc_centroid_trajectory_v1',
        metric='euclidean_distance_between_dataset_centroids',
        pooling='mean_over_all_valid_windows_per_neuron_then_equal_weight_per_neuron_within_dataset',
        normalization='none', cohort_identity=results[0]['cohort_identity'],
        extraction_plan_sha256=file_digest(root/'plan.json'), source_payloads_sha256=digest(results),
        script_sha256=file_digest(__file__),
        input_state='completed_immutable_VB_VC_shards; full_three_dataset_collections_may_be_pending',
        verification='SHA256 of consumed unit means/counts; metadata checked against completion markers; full window payload not reread',
        variants=expected, primary_space='full_encoder_embedding', secondary_space='RD_content_coordinates_only')
    parents = [dict(kind='checkpoints', id=row['checkpoint_id']) for row in rows]
    with store.build('analyses', recipe, 'VB–VC centroid distance: NuCLR vs NuCLR-RD', parents) as (stage, aid):
        if stage is not None:
            with (stage/'centroid_distances.csv').open('w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            write_json(stage/'measurements.json', results)
            np.savez(stage/'centroids.npz', **{f"{r['row']['variant']}_E{r['row']['epoch']}_{d}": np.asarray(v)
                                               for r in results for d, v in r['centroids'].items()})
            for name, metric, subtitle in (
                    ('centroid_distance', 'centroid_distance', 'Full embeddings · equal weight per neuron'),
                    ('centroid_distance_content_only', 'content_only_distance', 'NuCLR-RD content coordinates only · equal weight per neuron')):
                with plt.rc_context({'font.size': 11, 'axes.titlesize': 16, 'axes.labelsize': 12}):
                    fig, ax = plt.subplots(figsize=(8.5, 5.5), layout='constrained')
                    for variant, color, marker in (('NuCLR', '#2769b3', 'o'), ('NuCLR-RD', '#d45a38', 's')):
                        selected = [row for row in rows if row['variant'] == variant]
                        ax.plot([r['epoch'] for r in selected], [r[metric] for r in selected],
                                color=color, marker=marker, linewidth=2.4, markersize=6, label=variant)
                    ax.set(xlabel='Epoch', ylabel='VB–VC centroid distance (Euclidean)',
                           xticks=[5, 10, 15, 20, 25, 29, 30], xlim=(4, 31), ylim=(0, None))
                    ax.set_title('Allen VB–VC embedding centroid distance', loc='left', pad=25, fontweight='bold')
                    ax.text(0, 1.025, subtitle, transform=ax.transAxes, fontsize=10, color='#555555')
                    ax.grid(axis='y', color='#e4e7eb', linewidth=.8)
                    ax.spines[['top', 'right']].set_visible(False)
                    ax.set_axisbelow(True)
                    ax.legend(frameon=False)
                    for suffix in ('png', 'pdf', 'svg'):
                        fig.savefig(stage/f'{name}.{suffix}', dpi=200, facecolor='white')
                    plt.close(fig)
            write_json(stage/'index.json', dict(measurements='centroid_distances.csv',
                primary_plot='centroid_distance.png', secondary_plot='centroid_distance_content_only.png',
                primary_note='Raw Euclidean distances; RD includes its rate coordinate. Embedding scales may change between checkpoints.',
                datasets=list(DATASETS), neurons={'VB': rows[0]['vb_neurons'], 'VC': rows[0]['vc_neurons']},
                sessions={'VB': rows[0]['vb_sessions'], 'VC': rows[0]['vc_sessions']}))
    result = dict(analysis_id=aid, directory=str(store.path('analyses', aid).resolve()))
    write_json(root/'centroid_analysis.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
