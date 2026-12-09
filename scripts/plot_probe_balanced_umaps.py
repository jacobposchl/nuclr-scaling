"""Fit matched-neuron UMAPs for the four probe-balanced checkpoints."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

from plot_umap_epoch_grid import DATASETS, PALETTE, collection_metadata, fit_panel, sample_cohort

SHARED_VISUAL_REGIONS = ('VISal', 'VISam', 'VISl', 'VISp', 'VISpm', 'VISrl')


def visual_cohort(rows, atlas):
    from src.artifacts.brain_region_decoding import beryl_gray_mapping
    from src.artifacts.store import file_digest

    mapping = beryl_gray_mapping(atlas)
    unknown = {row['brain_region'] for row in rows} - mapping.keys()
    if unknown:
        raise ValueError(f'Unknown atlas labels: {sorted(unknown)}')
    selected = [row for row in rows if mapping[row['brain_region']] in SHARED_VISUAL_REGIONS]
    coverage = []
    for dataset in DATASETS:
        for region in SHARED_VISUAL_REGIONS:
            group = [row for row in selected
                     if row['dataset_id'] == dataset and mapping[row['brain_region']] == region]
            if not group:
                raise ValueError(f'Missing shared region {region} in {dataset}')
            coverage.append(dict(dataset=dataset, region=region, neurons=len(group),
                                 animals=len({row['subject_uid'] for row in group}),
                                 sessions=len({row['session_uid'] for row in group})))
    selection = dict(regions=list(SHARED_VISUAL_REGIONS),
                     rule='All neurons mapped to the six shared visual areas; layers pooled; observed counts retained',
                     atlas_files={name: file_digest(atlas / name)
                                  for name in ('allen_structure_tree.csv', 'beryl.npy')},
                     raw_to_area={label: mapping[label] for label in sorted({row['brain_region'] for row in selected})})
    return selected, coverage, selection


def render(folder, store, panels, cohort, regions=None):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import numpy as np

    order = np.random.default_rng(42).permutation(len(cohort))
    colors = np.array([PALETTE[row['dataset_id']] for row in cohort])
    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    fig.subplots_adjust(left=.035, right=.985, bottom=.09, top=.79 if regions else .83, wspace=.06, hspace=.12)
    for ax, panel in zip(axes.flat, panels, strict=True):
        xy = np.load(store.path('analyses', panel['projection_id']) / 'coordinates.npy', allow_pickle=False)
        if xy.shape != (len(cohort), 2) or not np.isfinite(xy).all():
            raise ValueError('Invalid panel coordinates')
        ax.scatter(*xy[order].T, c=colors[order], s=.6, alpha=.65, linewidths=0, rasterized=True)
        ax.set_title(f'Epoch {panel["epoch"]}', fontsize=17, pad=9)
        ax.set_aspect('equal', adjustable='datalim')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.margins(.04)
        for spine in ax.spines.values():
            spine.set_color('#d9dde4')
    fig.suptitle('Probe-balanced NuCLR' + (' · shared visual cortex' if regions else ''),
                 fontsize=23 if regions else 25, y=.975)
    fig.text(.5, .928, f'UMAP refitted on the same {len(cohort):,} neurons at each epoch',
             ha='center', fontsize=14, color='#444444')
    if regions:
        fig.text(.5, .897, ' · '.join(regions) + '   |   All matching neurons; observed dataset and area counts',
                 ha='center', fontsize=10.5, color='#555555')
    names = ('Allen Visual Behavior', 'Allen Visual Coding', 'IBL')
    handles = [Line2D([], [], color=PALETTE[dataset], marker='o', linestyle='none', markersize=8,
                      label=f'{name} ({sum(r["dataset_id"] == dataset for r in cohort):,})')
               for dataset, name in zip(DATASETS, names, strict=True)]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .873 if regions else .902),
               ncols=3, frameon=False, fontsize=11.5, columnspacing=1.7)
    fig.text(.5, .047, 'Full 256-dimensional neuron means · no scaling or PCA · 15 neighbors · min_dist 0.1 · seed 42',
             ha='center', fontsize=10, color='#555555')
    fig.text(.5, .024, 'Independent fits: compare dataset mixing within panels; orientation and distances across panels are arbitrary.',
             ha='center', fontsize=10, color='#555555')
    for suffix in ('png', 'pdf'):
        fig.savefig(folder / f'umap_epochs_by_dataset.{suffix}', dpi=220, facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--extraction', type=Path, required=True)
    parser.add_argument('--store', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--shared-visual-regions', action='store_true',
                        help='Refit on all neurons in VISal, VISam, VISl, VISp, VISpm and VISrl')
    parser.add_argument('--atlas', type=Path, default=Path('artifacts/.working/cache/ibl_atlas_regions'))
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        raise RuntimeError('Run inside an existing allocation, never on the login node')
    if int(os.environ.get('SLURM_CPUS_PER_TASK', '1')) < 4:
        raise RuntimeError('Four concurrent UMAP fits require at least four CPUs')
    import matplotlib
    matplotlib.use('Agg')
    from src.artifacts.store import ArtifactStore, digest, file_digest, implementation_stamp, write_json

    start = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=True)

    def status(state, **extra):
        value = dict(state=state, updated_at=datetime.now(timezone.utc).isoformat(),
                     job_id=os.environ['SLURM_JOB_ID'], step_id=os.environ['SLURM_STEP_ID'],
                     elapsed_seconds=time.monotonic() - start, **extra)
        write_json(args.output / 'status.tmp.json', value)
        (args.output / 'status.tmp.json').replace(args.output / 'status.json')
        print(json.dumps(value), flush=True)

    try:
        status('preparing')
        store = ArtifactStore(args.store)
        entries = json.loads((args.extraction / 'plan.json').read_text())['collections']
        completed = json.loads((args.extraction / 'completed.json').read_text())['collections']
        epochs = [5, 10, 20, 30]
        expected = {f'NuCLR-probe-balanced-E{epoch}' for epoch in epochs}
        if len(entries) != 4 or {entry['label'] for entry in entries} != expected:
            raise ValueError('Expected balanced NuCLR epochs 5, 10, 20, 30')
        if {entry['collection_id'] for entry in entries} != {entry['collection_id'] for entry in completed}:
            raise ValueError('Incomplete extraction')
        entries.sort(key=lambda entry: int(entry['label'].rsplit('-E', 1)[1]))
        _, index, _, rows, fingerprints = collection_metadata(store, entries[0])
        if index['dimension'] != 256 or len(index['sessions']) != 613 or len(rows) != 179540:
            raise ValueError('Unexpected source population or embedding dimension')
        region_coverage, region_selection = [], None
        if args.shared_visual_regions:
            rows, region_coverage, region_selection = visual_cohort(rows, args.atlas)
        cohort, coverage = sample_cohort(rows, None)
        del rows
        source_stamp = implementation_stamp()
        implementation = dict(source=source_stamp, script_sha256=file_digest(__file__),
                              helper_sha256=file_digest(Path(__file__).with_name('plot_umap_epoch_grid.py')))
        options = dict(n_components=2, n_neighbors=15, min_dist=.1, metric='euclidean',
                       n_epochs=200, init='random', random_state=42, transform_seed=42, n_jobs=1)
        cohort_recipe = dict(operation='all_neuron_umap_cohort_v1', reference_collection=entries[0]['collection_id'],
            sampling='all_neurons; sorted_unit_ids_within_dataset', per_dataset=None,
            cohort_identity=digest(cohort), metadata_identity=digest(fingerprints))
        if region_selection:
            cohort_recipe.update(operation='six_shared_visual_region_umap_cohort_v1', selection=region_selection,
                                 sampling='all_selected_region_neurons; sorted_unit_ids_within_dataset')
        with store.build('analyses', cohort_recipe, 'Fixed neuron cohort for balanced NuCLR epoch UMAPs',
                         [dict(kind='collections', id=entries[0]['collection_id'])]) as (stage, cohort_id):
            if stage is not None:
                write_json(stage / 'cohort.json', cohort)
                write_json(stage / 'coverage.json', coverage)
                if region_selection:
                    write_json(stage / 'region_coverage.json', region_coverage)
        print('COHORT ' + json.dumps(coverage), flush=True)
        if region_selection:
            print('REGIONS ' + json.dumps(region_coverage), flush=True)
        tasks = [(str(args.store), entry, str(store.path('analyses', cohort_id) / 'cohort.json'),
                  digest(fingerprints), options, implementation) for entry in entries]
        panels = []
        status('fitting', completed_epochs=[], neurons=len(cohort), workers=4)
        with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context('spawn')) as pool:
            for future in as_completed([pool.submit(fit_panel, task) for task in tasks]):
                panels.append(future.result())
                status('fitting', completed_epochs=sorted(panel['epoch'] for panel in panels),
                       neurons=len(cohort), workers=4)
        panels.sort(key=lambda panel: panel['epoch'])
        if [panel['epoch'] for panel in panels] != epochs or implementation_stamp() != source_stamp:
            raise ValueError('Unexpected panels or changed source')
        status('plotting', completed_epochs=epochs)
        recipe = dict(operation='probe_balanced_dataset_colored_umap_epoch_grid_v1', panels=panels,
                      cohort_id=cohort_id, palette=PALETTE, per_dataset=None, implementation=implementation,
                      note='Independent fits on identical neurons; no alignment or cross-panel distances')
        if region_selection:
            recipe.update(operation='probe_balanced_six_visual_regions_umap_epoch_grid_v1', selection=region_selection)
        parents = [dict(kind='analyses', id=cohort_id)] + [dict(kind='analyses', id=p['projection_id']) for p in panels]
        with store.build('analyses', recipe, 'Probe-balanced NuCLR: epochs 5, 10, 20, 30 by dataset',
                         parents) as (stage, aid):
            if stage is not None:
                render(stage, store, panels, cohort, SHARED_VISUAL_REGIONS if region_selection else None)
                write_json(stage / 'index.json', dict(plot='umap_epochs_by_dataset.png', pdf='umap_epochs_by_dataset.pdf',
                    panels=panels, coverage=coverage, cohort_id=cohort_id, umap=options,
                    selection=region_selection, region_coverage=region_coverage,
                    note='Raw 256-dimensional neuron means; no scaling, normalization or PCA.'))
        store.read('analyses', aid)
        result = dict(analysis_id=aid, directory=str(store.path('analyses', aid)), epochs=epochs, neurons=len(cohort))
        write_json(args.output / 'summary.json', result)
        pointer = ('umap_epoch_grid_shared_visual_regions_analysis.json' if region_selection
                   else 'umap_epoch_grid_all_neurons_analysis.json')
        write_json(args.extraction / pointer, result)
        status('complete', **result)
    except Exception as error:
        status('failed', error=str(error))
        raise


if __name__ == '__main__':
    main()
