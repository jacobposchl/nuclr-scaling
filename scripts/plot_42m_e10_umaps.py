"""All-neuron and six-shared-visual-area UMAPs for the 42M E10 collection."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

from plot_umap_epoch_grid import DATASETS, PALETTE, collection_metadata, fit_panel, sample_cohort
from plot_probe_balanced_umaps import SHARED_VISUAL_REGIONS, visual_cohort

REGION_PALETTE = dict(zip(SHARED_VISUAL_REGIONS,
    ['#0072B2', '#E69F00', '#009E73', '#CC79A7', '#D55E00', '#6D5EA8']))
NAMES = dict(zip(DATASETS, ['Allen Visual Behavior', 'Allen Visual Coding', 'IBL']))


def scatter(ax, xy, labels, palette, size):
    import numpy as np
    order = np.random.default_rng(42).permutation(len(xy))
    colors = np.array([palette[label] for label in labels])
    ax.scatter(*xy[order].T, c=colors[order], s=size, alpha=.65, linewidths=0, rasterized=True)
    ax.set_aspect('equal', adjustable='datalim')
    ax.set(xticks=[], yticks=[], xlabel='UMAP 1', ylabel='UMAP 2')
    ax.margins(.04)
    for spine in ax.spines.values():
        spine.set_color('#d9dde4')


def legend(palette, labels, names):
    from matplotlib.lines import Line2D
    return [Line2D([], [], color=color, marker='o', linestyle='none', markersize=7,
                   label=f'{names[key]} ({labels.count(key):,})') for key, color in palette.items()]


def render(folder, store, panels, cohorts, region_selection):
    import matplotlib.pyplot as plt
    import numpy as np
    options = 'Raw 512-dimensional neuron averages · 15 neighbors · min_dist 0.1 · seed 42 · no subsampling'
    data = {}
    for scope in ('all', 'visual'):
        xy = np.load(store.path('analyses', panels[scope]['projection_id']) / 'coordinates.npy', allow_pickle=False)
        rows = cohorts[scope]['rows']
        if xy.shape != (len(rows), 2) or not np.isfinite(xy).all():
            raise ValueError('Invalid projection')
        data[scope] = xy, rows
    xy, rows = data['all']
    labels = [row['dataset_id'] for row in rows]
    fig, ax = plt.subplots(figsize=(11, 9))
    fig.subplots_adjust(left=.06, right=.98, bottom=.10, top=.80)
    scatter(ax, xy, labels, PALETTE, .65)
    fig.suptitle('NuCLR 42M · epoch 10\nAll neurons, colored by dataset', y=.98, fontsize=20)
    fig.text(.5, .875, f'{len(rows):,} neurons across all 613 sessions', ha='center', fontsize=12)
    fig.legend(handles=legend(PALETTE, labels, NAMES), loc='upper center', bbox_to_anchor=(.5, .856),
               ncols=3, frameon=False, fontsize=11)
    fig.text(.5, .043, options, ha='center', fontsize=9, color='#555555')
    for extension in ('png', 'pdf', 'svg'):
        fig.savefig(folder / f'all_neurons_by_dataset.{extension}', dpi=220, facecolor='white')
    plt.close(fig)
    xy, rows = data['visual']
    datasets = [row['dataset_id'] for row in rows]
    regions = [region_selection['raw_to_area'][row['brain_region']] for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(16, 8.5))
    fig.subplots_adjust(left=.045, right=.985, bottom=.20, top=.78, wspace=.10)
    scatter(axes[0], xy, datasets, PALETTE, 1.1)
    scatter(axes[1], xy, regions, REGION_PALETTE, 1.1)
    axes[0].set_title('Colored by dataset', fontsize=14, pad=12)
    axes[1].set_title('Colored by visual area', fontsize=14, pad=12)
    axes[0].legend(handles=legend(PALETTE, datasets, NAMES), loc='upper center',
                   bbox_to_anchor=(.5, -.075), ncols=1, frameon=False, fontsize=10)
    axes[1].legend(handles=legend(REGION_PALETTE, regions, {r: r for r in SHARED_VISUAL_REGIONS}),
                   loc='upper center', bbox_to_anchor=(.5, -.075), ncols=3, frameon=False, fontsize=10)
    fig.suptitle('NuCLR 42M · epoch 10\nUMAP fit only on the six shared visual areas', y=.98, fontsize=20)
    fig.text(.5, .865, f'{len(rows):,} neurons · ' + ' · '.join(SHARED_VISUAL_REGIONS), ha='center', fontsize=12)
    fig.text(.5, .055, options, ha='center', fontsize=10, color='#555555')
    fig.text(.5, .027, 'Both panels use identical coordinates. This is a separate fit from the all-neuron UMAP; axes are not aligned.',
             ha='center', fontsize=10, color='#555555')
    for extension in ('png', 'pdf', 'svg'):
        fig.savefig(folder / f'shared_visual_regions.{extension}', dpi=220, facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--extraction', type=Path, required=True)
    parser.add_argument('--store', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--atlas', type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        raise RuntimeError('Use an existing allocation, never the login node')
    if int(os.environ['SLURM_CPUS_PER_TASK']) < 2:
        raise RuntimeError('Two independent UMAP fits require at least two allocated CPUs')
    import matplotlib
    matplotlib.use('Agg')
    from src.artifacts.store import ArtifactStore, digest, file_digest, implementation_stamp, write_json
    start = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=True)

    def status(state, **extra):
        record = dict(state=state, updated_at=datetime.now(timezone.utc).isoformat(),
                      elapsed_seconds=time.monotonic()-start, job_id=os.environ['SLURM_JOB_ID'], **extra)
        write_json(args.output / 'status.tmp.json', record)
        (args.output / 'status.tmp.json').replace(args.output / 'status.json')
        print(json.dumps(record), flush=True)

    try:
        status('reading_metadata')
        store = ArtifactStore(args.store)
        entries = json.loads((args.extraction / 'plan.json').read_text())['collections']
        completed = json.loads((args.extraction / 'completed.json').read_text())['collections']
        if len(entries) != 1 or entries[0]['label'] != 'NuCLR-42M-E10':
            raise ValueError('Expected the 42M E10 collection')
        entry = entries[0]
        if len(completed) != 1 or completed[0]['collection_id'] != entry['collection_id']:
            raise ValueError('Extraction is not fully published')
        _, index, _, rows, fingerprints = collection_metadata(store, entry)
        if index['dimension'] != 512 or len(index['sessions']) != 613 or len(rows) != 179540:
            raise ValueError('Unexpected embedding dimension or population')
        visual, region_coverage, selection = visual_cohort(rows, args.atlas)
        source_stamp = implementation_stamp()
        implementation = dict(source=source_stamp, script_sha256=file_digest(__file__),
            helpers={name: file_digest(Path(__file__).with_name(name)) for name in
                     ('plot_umap_epoch_grid.py', 'plot_probe_balanced_umaps.py')})
        options = dict(n_components=2, n_neighbors=15, min_dist=.1, metric='euclidean', n_epochs=200,
                       init='random', random_state=42, transform_seed=42, n_jobs=1)
        cohorts = {}
        for scope, population in [('all', rows), ('visual', visual)]:
            cohort, coverage = sample_cohort(population, None)
            recipe = dict(operation='nuclr_42m_e10_umap_cohort_v1', collection_id=entry['collection_id'],
                          scope=scope, sampling='all_matching_neurons; sorted_unit_ids_within_dataset; zero-rate retained',
                          cohort_identity=digest(cohort), metadata_identity=digest(fingerprints),
                          selection=selection if scope == 'visual' else None)
            with store.build('analyses', recipe, f'42M E10 {scope} neuron cohort',
                             [dict(kind='collections', id=entry['collection_id'])]) as (stage, aid):
                if stage is not None:
                    write_json(stage / 'cohort.json', cohort)
                    write_json(stage / 'coverage.json', coverage)
                    if scope == 'visual':
                        write_json(stage / 'region_coverage.json', region_coverage)
            cohorts[scope] = dict(cohort_id=aid, rows=cohort, coverage=coverage)
        counts = {scope: len(value['rows']) for scope, value in cohorts.items()}
        print('COHORTS ' + json.dumps({scope: value['coverage'] for scope, value in cohorts.items()}), flush=True)
        panels = {}
        status('fitting', neurons=counts, completed=[])
        with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
            futures = {pool.submit(fit_panel, (str(args.store), entry,
                       str(store.path('analyses', value['cohort_id']) / 'cohort.json'),
                       digest(fingerprints), options, implementation)): scope for scope, value in cohorts.items()}
            for future in as_completed(futures):
                scope = futures[future]
                panels[scope] = future.result()
                status('fitting', neurons=counts, completed=sorted(panels))
        if implementation_stamp() != source_stamp:
            raise ValueError('Source changed during analysis')
        recipe = dict(operation='nuclr_42m_e10_all_and_shared_visual_umaps_v1', collection_id=entry['collection_id'],
                      panels=panels, cohorts={k: v['cohort_id'] for k, v in cohorts.items()},
                      region_selection=selection, umap=options, palettes=dict(dataset=PALETTE, region=REGION_PALETTE),
                      implementation=implementation)
        parents = [dict(kind='analyses', id=value['projection_id']) for value in panels.values()]
        parents += [dict(kind='analyses', id=value['cohort_id']) for value in cohorts.values()]
        status('plotting', neurons=counts)
        with store.build('analyses', recipe, '42M NuCLR E10: all neurons and six shared visual regions', parents) as (stage, aid):
            if stage is not None:
                render(stage, store, panels, cohorts, selection)
                write_json(stage / 'index.json', dict(plots=['all_neurons_by_dataset.png', 'shared_visual_regions.png'],
                    neurons=counts, coverage={k: v['coverage'] for k, v in cohorts.items()},
                    cohorts={k: v['cohort_id'] for k, v in cohorts.items()}, panels=panels,
                    region_coverage=region_coverage, umap=options,
                    note='Raw 512-dimensional neuron means; no scaling, normalization, PCA, or subsampling. Zero-rate neurons retained.'))
        store.read('analyses', aid)
        result = dict(analysis_id=aid, directory=str(store.path('analyses', aid)), neurons=counts)
        write_json(args.output / 'completed.json', result)
        status('complete', **result)
    except Exception as error:
        status('failed', error=repr(error))
        raise


if __name__ == '__main__':
    main()
