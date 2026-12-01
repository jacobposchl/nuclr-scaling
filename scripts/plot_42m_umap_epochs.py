"""All-neuron and visual-region UMAP grids across the six retained 42M epochs."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

from scripts.analyze_42m_epochs import EPOCHS, VARIANTS, load_entries
from scripts.plot_umap_epoch_grid import DATASETS, PALETTE, collection_metadata, fit_panel

REFERENCE = 'ef4a59d1daaf229fb13873b5f20cd7a79da24712620278ab684c96020126e404'
REGION_PALETTE = dict(zip(('VISal', 'VISam', 'VISl', 'VISp', 'VISpm', 'VISrl'),
                         ['#0072B2', '#E69F00', '#009E73', '#CC79A7', '#D55E00', '#6D5EA8']))


def render(folder, store, panels, cohorts, region_selection):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import numpy as np
    names = dict(zip(DATASETS, ['Allen Visual Behavior', 'Allen Visual Coding', 'IBL']))
    for scope, colorway, filename, subtitle in [
            ('all', 'dataset', 'all_neurons_by_dataset', 'All neurons · colored by dataset'),
            ('visual', 'dataset', 'visual_neurons_by_dataset', 'Six shared visual regions · colored by dataset'),
            ('visual', 'region', 'visual_neurons_by_region', 'Six shared visual regions · colored by region')]:
        rows = cohorts[scope]
        selected = sorted([p for p in panels if p['scope'] == scope], key=lambda p: p['epoch'])
        if len(selected) not in (1, 6):
            raise ValueError('Expected either an E10 preflight or six retained epochs')
        shape = (1, 1) if len(selected) == 1 else (2, 3)
        fig, axes = plt.subplots(*shape, figsize=(15, 11.5) if len(selected) == 6 else (10, 9), squeeze=False)
        fig.subplots_adjust(left=.035, right=.99, bottom=.09, top=.76, hspace=.15, wspace=.04)
        palette = PALETTE if colorway == 'dataset' else REGION_PALETTE
        labels = [row['dataset_id'] if colorway == 'dataset' else region_selection['raw_to_area'][row['brain_region']] for row in rows]
        colors = np.array([palette[label] for label in labels])
        order = np.random.default_rng(42).permutation(len(rows))
        for ax, panel in zip(axes.flat, selected, strict=True):
            xy = np.load(store.path('analyses', panel['projection_id'])/'coordinates.npy', allow_pickle=False)
            if xy.shape != (len(rows), 2) or not np.isfinite(xy).all():
                raise ValueError('Invalid saved UMAP coordinates')
            ax.scatter(*xy[order].T, c=colors[order], s=.45 if scope == 'all' else .8, alpha=.65,
                       linewidths=0, rasterized=True)
            ax.set_title(f"Epoch {panel['epoch']}", fontsize=16, pad=8)
            ax.set_aspect('equal', adjustable='datalim')
            ax.set(xticks=[], yticks=[])
            ax.margins(.04)
            for spine in ax.spines.values():
                spine.set_color('#d9dde4')
        handles = [Line2D([], [], color=color, marker='o', linestyle='none', markersize=7,
                          label=f"{names[key] if colorway == 'dataset' else key} ({labels.count(key):,})")
                   for key, color in palette.items()]
        fig.suptitle(f'NuCLR 42M UMAPs across pretraining\n{subtitle}', y=.98, fontsize=21)
        fig.text(.5, .9, f'{len(rows):,} identical neurons at every epoch · no subsampling', ha='center', fontsize=12)
        fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .88),
                   ncols=3, frameon=False, fontsize=10)
        fig.text(.5, .043, 'Raw 512-dimensional neuron averages · 15 neighbors · min_dist 0.1 · seed 42 · zero-rate neurons retained',
                 ha='center', fontsize=10)
        fig.text(.5, .022, 'Independent fits: orientations and distances between panels are not directly comparable. E10 uses its original saved fit.',
                 ha='center', fontsize=9.5)
        for extension in ('png', 'pdf', 'svg'):
            fig.savefig(folder/f'{filename}.{extension}', dpi=220, facecolor='white')
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(__doc__)
    for name in ('store', 'extractions', 'work'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--preflight-e10', action='store_true')
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        raise RuntimeError('Use an existing allocation, never the login node')
    if int(os.environ['SLURM_CPUS_PER_TASK']) < 4:
        raise ValueError('Four independent UMAP workers require four allocated CPUs')
    import matplotlib
    matplotlib.use('Agg')
    from src.artifacts.store import ArtifactStore, digest, file_digest, implementation_stamp, write_json
    start = time.monotonic()
    store = ArtifactStore(args.store)
    epochs = (10,) if args.preflight_e10 else EPOCHS
    entries = [e for e in load_entries(store, args.extractions, epochs) if e['variant'] == VARIANTS[1]]
    reference = store.read('analyses', REFERENCE)
    index = json.loads((store.path('analyses', REFERENCE)/'index.json').read_text())
    options = index['umap']
    e10 = next(e for e in entries if e['epoch'] == 10)
    _, _, _, _, fingerprints = collection_metadata(store, e10)
    metadata_identity = digest(fingerprints)
    cohorts, panels, tasks = {}, [], []
    source = implementation_stamp()
    implementation = dict(source=source, script_sha256=file_digest(__file__),
                          helper_sha256=file_digest(Path(__file__).with_name('plot_umap_epoch_grid.py')))
    for scope, cohort_id in index['cohorts'].items():
        store.read('analyses', cohort_id)
        cohort_file = store.path('analyses', cohort_id)/'cohort.json'
        cohorts[scope] = json.loads(cohort_file.read_text())
        old_panel = index['panels'][scope]
        prior = store.read('analyses', old_panel['projection_id'])['recipe']
        expected = dict(collection_id=e10['collection_id'], cohort_sha256=file_digest(cohort_file),
                        metadata_identity=metadata_identity, umap=options, dimensions=512)
        if any(prior[k] != value for k, value in expected.items()):
            raise ValueError('E10 cached projection is incompatible with this trajectory')
        panels.append(dict(old_panel, scope=scope))
        for entry in entries:
            if entry['epoch'] != 10:
                tasks.append((scope, (str(store.root), entry, str(cohort_file), metadata_identity, options, implementation)))
    args.work.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context('spawn')) as pool:
        futures = {pool.submit(fit_panel, task): scope for scope, task in tasks}
        for future in as_completed(futures):
            panels.append(dict(future.result(), scope=futures[future]))
            write_json(args.work/'umap_progress.json', dict(completed=panels, expected_panels=2*len(epochs)))
    panels.sort(key=lambda p: (p['scope'], p['epoch']))
    recipe = dict(operation='nuclr_42m_retained_epoch_umap_grids_v1', epochs=epochs, reference=REFERENCE,
        panels=panels, cohorts=index['cohorts'], umap=options, implementation=implementation,
        palettes=dict(dataset=PALETTE, region=REGION_PALETTE),
        note='Independent raw-embedding fits on fixed cohorts; full population, zero rates retained; no PCA/normalization; reuse original E10.')
    parents = [dict(kind='analyses', id=REFERENCE)] + [dict(kind='analyses', id=p['projection_id']) for p in panels]
    with store.build('analyses', recipe, 'NuCLR 42M: UMAPs at E5 through E30', parents) as (stage, aid):
        if stage is not None:
            render(stage, store, panels, cohorts, reference['recipe']['region_selection'])
            write_json(stage/'index.json', dict(plots=['all_neurons_by_dataset.png', 'visual_neurons_by_dataset.png',
                                                     'visual_neurons_by_region.png'], panels=panels, coverage=index['coverage'],
                                               neurons=index['neurons'], note=recipe['note']))
            if implementation_stamp() != source:
                raise ValueError('Source changed while fitting UMAPs')
    result = dict(analysis_id=aid, directory=str(store.path('analyses', aid)), elapsed_seconds=time.monotonic()-start)
    write_json(args.work/('umap_preflight.json' if args.preflight_e10 else 'umap_completed.json'), result)
    print('UMAP_COMPLETE '+json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
