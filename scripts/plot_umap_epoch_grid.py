"""Dataset-colored UMAP grid for the twelve jointly pretrained checkpoints.

Use an existing CPU allocation. Read verified metadata and unit means only,
without scanning the much larger window-level embedding payloads.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

DATASETS = ('allen_visual_behavior', 'allen_visual_coding', 'ibl_brain_wide_bench_2026')
PALETTE = dict(zip(DATASETS, ['#3b4cc0', '#b40426', '#13866e']))


def sample_cohort(rows, per_dataset, seed=42):
    import numpy as np
    if (per_dataset is not None and per_dataset < 1) or len({r['unit_uid'] for r in rows}) != len(rows):
        raise ValueError('Need a positive sample count and unique unit IDs')
    if {r['dataset_id'] for r in rows} != set(DATASETS):
        raise ValueError('Expected exactly the three requested datasets')
    rng = np.random.default_rng(seed)
    selected, coverage = [], []
    for dataset in DATASETS:
        pool = sorted([r for r in rows if r['dataset_id'] == dataset], key=lambda r: r['unit_uid'])
        if per_dataset is not None and len(pool) < per_dataset:
            raise ValueError(f'Not enough neurons in {dataset} for the requested balanced sample')
        subset = pool if per_dataset is None else [pool[i] for i in sorted(rng.choice(len(pool), per_dataset, replace=False))]
        selected.extend(subset)
        coverage.append(dict(dataset=dataset, available_neurons=len(pool), sampled_neurons=len(subset),
                             available_sessions=len({r['session_uid'] for r in pool}),
                             sampled_sessions=len({r['session_uid'] for r in subset}),
                             sampled_animals=len({r['subject_uid'] for r in subset})))
    return selected, coverage


def collection_metadata(store, entry):
    from src.artifacts.store import file_digest
    folder = store.path('collections', entry['collection_id'])
    manifest = store.read('collections', entry['collection_id'], verify=False)
    if manifest['recipe'] != entry['recipe']:
        raise ValueError('Published collection differs from extraction plan')
    if file_digest(folder / 'index.json') != manifest['files']['index.json']:
        raise ValueError('Collection index checksum mismatch')
    index = json.loads((folder / 'index.json').read_text())
    if [(s['dataset_id'], s['session_id']) for s in index['sessions']] != [
            (s['dataset_id'], s['session_id']) for s in entry['recipe']['selection']]:
        raise ValueError('Session selection mismatch')
    rows, fingerprints = [], []
    for session in index['sessions']:
        shard = session['shard']
        hashes = {}
        for name in ('units.json', 'windows.json'):
            relative = f'{shard}/{name}'
            hashes[name] = file_digest(folder / relative)
            if hashes[name] != manifest['files'][relative]:
                raise ValueError('Collection metadata checksum mismatch')
        units = json.loads((folder / shard / 'units.json').read_text())
        if len(units) != session['units'] or any(
                r['dataset_id'] != session['dataset_id'] or r['session_id'] != session['session_id'] for r in units):
            raise ValueError('Unit/session metadata mismatch')
        rows.extend(units)
        fingerprints.append(dict(shard=shard, metadata_sha256=hashes))
    return folder, index, manifest, rows, fingerprints


def fit_panel(task):
    import h5py
    import joblib
    import numpy as np
    from umap import UMAP
    from src.artifacts.store import ArtifactStore, digest, file_digest, write_json
    store_root, entry, cohort_file, expected_metadata, options, implementation = task
    start = time.monotonic()
    store = ArtifactStore(store_root)
    cohort = json.loads(Path(cohort_file).read_text())
    folder, index, manifest, rows, fingerprints = collection_metadata(store, entry)
    if digest(fingerprints) != expected_metadata:
        raise ValueError('Neurons, labels or pooling windows differ across checkpoints')
    row_index = {row['unit_uid']: i for i, row in enumerate(cohort)}
    if len(row_index) != len(cohort) or len({r['unit_uid'] for r in rows}) != len(rows):
        raise ValueError('Duplicate neuron identities')
    x = np.empty((len(cohort), index['dimension']), dtype=np.float32)
    seen, provenance = set(), []
    for session in index['sessions']:
        shard = session['shard']
        units = json.loads((folder / shard / 'units.json').read_text())
        with h5py.File(folder / shard / 'embeddings.h5', 'r') as source:
            values = source['unit_mean'][:]
            counts = source['observation_count'][:]
        if (values.shape != (session['units'], index['dimension']) or counts.shape != (session['units'],)
                or not np.all(counts == session['windows']) or not np.isfinite(values).all()):
            raise ValueError('Invalid means or pooling counts')
        for i, row in enumerate(units):
            uid = row['unit_uid']
            if uid in row_index:
                if row != cohort[row_index[uid]] or uid in seen:
                    raise ValueError('Changed or duplicate sampled neuron')
                seen.add(uid)
                x[row_index[uid]] = values[i]
        provenance.append(dict(shard=shard, unit_mean_sha256=hashlib.sha256(values.tobytes()).hexdigest(),
            observation_count_sha256=hashlib.sha256(counts.tobytes()).hexdigest(),
            published_hdf5_sha256=manifest['files'][f'{shard}/embeddings.h5']))
    if seen != set(row_index):
        raise ValueError('Incomplete sample')
    variant, epoch = entry['label'].rsplit('-E', 1)
    recipe = dict(operation='matched_neuron_umap_epoch_projection_v1', collection_id=entry['collection_id'],
        cohort_sha256=file_digest(cohort_file), sampled_means_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
        metadata_identity=expected_metadata, umap=options, implementation=implementation,
        representation='full_encoder_embedding', scaling='none', dimensions=index['dimension'],
        verification='consumed means/counts hashed; metadata checked against manifests; window arrays not reread')
    with store.build('analyses', recipe, f'{entry["label"]}: matched-neuron UMAP',
                     [dict(kind='collections', id=entry['collection_id'])]) as (stage, aid):
        if stage is not None:
            print(f'FIT {entry["label"]}: {len(x):,} neurons, {x.shape[1]} dimensions', flush=True)
            model = UMAP(**options)
            coordinates = model.fit_transform(x)
            if coordinates.shape != (len(x), 2) or not np.isfinite(coordinates).all():
                raise ValueError('Invalid UMAP coordinates')
            np.save(stage / 'coordinates.npy', coordinates, allow_pickle=False)
            joblib.dump(model, stage / 'umap_model.joblib', compress=3)
            write_json(stage / 'cohort.json', cohort)
            write_json(stage / 'input_provenance.json', provenance)
            write_json(stage / 'index.json', dict(label=entry['label'], variant=variant, epoch=int(epoch),
                coordinates='coordinates.npy', model='umap_model.joblib', neurons=len(x),
                elapsed_seconds=time.monotonic() - start))
    print(f'DONE {entry["label"]}: {(time.monotonic()-start)/60:.1f} min', flush=True)
    return dict(label=entry['label'], variant=variant, epoch=int(epoch), projection_id=aid)


def plot_grid(folder, store, panels, cohort, per_dataset):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import numpy as np
    colors = np.array([PALETTE[r['dataset_id']] for r in cohort])
    order = np.random.default_rng(42).permutation(len(cohort))
    fig, axes = plt.subplots(2, 6, figsize=(23, 8.4))
    fig.subplots_adjust(left=.055, right=.995, bottom=.085, top=.81, wspace=.06, hspace=.19)
    for row, variant in enumerate(('NuCLR', 'NuCLR-RD')):
        selected = sorted([p for p in panels if p['variant'] == variant], key=lambda p: p['epoch'])
        if len(selected) != 6:
            raise ValueError('Need six checkpoints per variant')
        for col, panel in enumerate(selected):
            ax = axes[row, col]
            xy = np.load(store.path('analyses', panel['projection_id']) / 'coordinates.npy', allow_pickle=False)
            ax.scatter(*xy[order].T, c=colors[order], s=1.1, alpha=.65, linewidths=0, rasterized=True)
            ax.set_title(f'Epoch {panel["epoch"]}', fontsize=13, pad=7)
            ax.set_aspect('equal', adjustable='datalim')
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color('#d9dde4')
            if col == 0:
                ax.set_ylabel(variant, fontsize=17, fontweight='bold', labelpad=14)
    fig.suptitle('Embedding UMAPs across pretraining', fontsize=22, y=.985)
    selection_label = (f'{per_dataset:,} per dataset' if per_dataset is not None else
                       'all neurons · ' + ' / '.join(f'{sum(r["dataset_id"] == d for r in cohort):,} {name}'
                                                    for d, name in zip(DATASETS, ['VB', 'VC', 'IBL'])))
    fig.text(.5, .927, f'{len(cohort):,} identical neurons in every panel · {selection_label} · full embeddings',
             ha='center', fontsize=12, color='#555555')
    handles = [Line2D([], [], color=PALETTE[d], marker='o', linestyle='none', markersize=7, label=name)
               for d, name in zip(DATASETS, ['Allen Visual Behavior', 'Allen Visual Coding', 'IBL'])]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .906), ncols=3, frameon=False, fontsize=12)
    fig.text(.5, .027, 'Independent UMAP fits with identical settings; orientation and between-panel distances are not directly comparable.',
             ha='center', fontsize=10, color='#555555')
    for extension in ('png', 'pdf', 'svg'):
        fig.savefig(folder / f'umap_epoch_grid.{extension}', dpi=220, facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--extraction', type=Path, required=True)
    parser.add_argument('--store', type=Path, default=Path('artifacts'))
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--per-dataset', type=int, default=10000)
    selection.add_argument('--all-neurons', action='store_true', help='Fit and plot every neuron; no subsampling')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if args.all_neurons:
        args.per_dataset = None
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        raise RuntimeError('Use an existing CPU allocation, never the login node')
    if not 1 <= args.workers <= int(os.environ['SLURM_CPUS_PER_TASK']):
        raise ValueError('Invalid CPU count')
    import matplotlib
    matplotlib.use('Agg')
    from src.artifacts.store import ArtifactStore, digest, file_digest, implementation_stamp, write_json
    store = ArtifactStore(args.store)
    root = args.extraction.resolve(strict=True)
    entries = json.loads((root / 'plan.json').read_text())['collections']
    completed = json.loads((root / 'completed.json').read_text())['collections']
    if {r['collection_id'] for r in completed} != {r['collection_id'] for r in entries}:
        raise ValueError('Not all collections are published')
    expected = {f'{variant}-E{epoch}' for variant, epochs in
                [('NuCLR', [5,10,15,20,25,30]), ('NuCLR-RD', [5,10,15,20,25,29])] for epoch in epochs}
    if {entry['label'] for entry in entries} != expected or len(entries) != 12:
        raise ValueError('Unexpected checkpoint set')
    _, _, _, rows, fingerprints = collection_metadata(store, entries[0])
    cohort, coverage = sample_cohort(rows, args.per_dataset)
    del rows
    implementation = dict(source=implementation_stamp(), script_sha256=file_digest(__file__))
    options = dict(n_components=2, n_neighbors=15, min_dist=.1, metric='euclidean',
                   n_epochs=200, init='random', random_state=42, transform_seed=42, n_jobs=1)
    cohort_recipe = dict(operation='all_neuron_umap_cohort_v1' if args.all_neurons else 'dataset_balanced_umap_cohort_v1', reference_collection=entries[0]['collection_id'],
        sampling='all_neurons; sorted_unit_ids_within_dataset' if args.all_neurons else 'uniform_without_replacement_within_dataset; sorted_unit_ids; numpy_rng_seed42',
        per_dataset=args.per_dataset, cohort_identity=digest(cohort), metadata_identity=digest(fingerprints))
    with store.build('analyses', cohort_recipe, 'Fixed neuron cohort for epoch UMAPs',
                     [dict(kind='collections', id=entries[0]['collection_id'])]) as (stage, cohort_id):
        if stage is not None:
            write_json(stage / 'cohort.json', cohort)
            write_json(stage / 'coverage.json', coverage)
    print('COHORT ' + json.dumps(coverage), flush=True)
    tasks = [(str(args.store.resolve()), entry, str(store.path('analyses', cohort_id) / 'cohort.json'),
              digest(fingerprints), options, implementation) for entry in entries]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn')) as pool:
        panels = list(pool.map(fit_panel, tasks))
    recipe = dict(operation='dataset_colored_umap_epoch_grid_v1', panels=panels, cohort_id=cohort_id,
                  palette=PALETTE, per_dataset=args.per_dataset, implementation=implementation,
                  note='Independent fits on the same neurons; no alignment or cross-panel coordinate interpretation')
    parents = [dict(kind='analyses', id=cohort_id)] + [dict(kind='analyses', id=p['projection_id']) for p in panels]
    with store.build('analyses', recipe, 'NuCLR and NuCLR-RD: dataset-colored UMAPs across epochs', parents) as (stage, aid):
        if stage is not None:
            plot_grid(stage, store, panels, cohort, args.per_dataset)
            write_json(stage / 'index.json', dict(plot='umap_epoch_grid.png', pdf='umap_epoch_grid.pdf',
                       panels=panels, coverage=coverage, cohort_id=cohort_id,
                       note='Full raw 256-dimensional neuron means, including RD rate coordinate; no scaling or PCA.'))
    result = dict(analysis_id=aid, directory=str(store.path('analyses', aid)))
    write_json(root / ('umap_epoch_grid_all_neurons_analysis.json' if args.all_neurons else 'umap_epoch_grid_analysis.json'), result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
