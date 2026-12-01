"""Recolor retained 42M UMAPs and compare 10M/42M dataset centroids on fixed cohorts."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from itertools import combinations
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

from scripts.analyze_42m_epochs import COLORS, EPOCHS, VARIANTS, load_entries
from scripts.compare_e10_visual_regions import DATASETS, read_dataset
from scripts.plot_visual_region_decoding_epochs import write_csv
from scripts.recolor_umap_epoch_grid import rate_color_scale

NAMES = dict(zip(DATASETS, ('VB', 'VC', 'IBL')))
SCOPES = {'all': 'All neurons', 'visual': 'Six shared visual regions'}


def summarize_population(values):
    """Equal-neuron centroid and population mean squared radius, in float64."""
    import numpy as np
    values = np.asarray(values)
    if values.ndim != 2 or min(values.shape) < 1 or not np.isfinite(values).all():
        raise ValueError('Expected a nonempty finite neuron-by-coordinate matrix')
    center = values.mean(axis=0, dtype=np.float64)
    squared_sum = 0.
    for start in range(0, len(values), 4096):
        residual = values[start:start+4096].astype(np.float64) - center
        squared_sum += float(np.einsum('ij,ij->', residual, residual))
    return dict(centroid=center.tolist(), mean_squared_radius=squared_sum/len(values),
                neurons=len(values), dimensions=values.shape[1])


def pair_metrics(left, right):
    import numpy as np
    a, b = np.asarray(left['centroid']), np.asarray(right['centroid'])
    if a.shape != b.shape or a.ndim != 1 or len(a) == 0:
        raise ValueError('Centroids must be in the same coordinate space')
    distance = float(np.linalg.norm(a-b))
    radius = float(np.sqrt((left['mean_squared_radius']+right['mean_squared_radius'])/2))
    if not np.isfinite(distance) or not np.isfinite(radius) or radius <= 0:
        raise ValueError('Need finite centroids and positive within-dataset spread')
    return dict(euclidean_distance=distance, pooled_within_dataset_rms=radius,
                spread_normalized_distance=distance/radius)


def verified_file(store, kind, artifact_id, filename):
    from src.artifacts.store import file_digest
    manifest = store.read(kind, artifact_id, verify=False)
    path = store.path(kind, artifact_id)/filename
    if file_digest(path) != manifest['files'][filename]:
        raise ValueError(f'Payload checksum mismatch: {artifact_id}/{filename}')
    return path


def load_cohorts(store, source_id):
    from src.artifacts.store import file_digest
    source = store.read('analyses', source_id, verify=False)
    if source['recipe']['operation'] != 'nuclr_42m_retained_epoch_umap_grids_v1':
        raise ValueError('Expected the completed retained-epoch 42M UMAP grids')
    index = json.loads(verified_file(store, 'analyses', source_id, 'index.json').read_text())
    cohorts, paths, hashes = {}, {}, {}
    for scope, cohort_id in source['recipe']['cohorts'].items():
        path = verified_file(store, 'analyses', cohort_id, 'cohort.json')
        cohorts[scope] = json.loads(path.read_text())
        paths[scope], hashes[scope] = str(path), file_digest(path)
        rows = cohorts[scope]
        if len({r['unit_uid'] for r in rows}) != len(rows) or {r['dataset_id'] for r in rows} != set(DATASETS):
            raise ValueError('Invalid cohort identities or datasets')
    if set(cohorts) != set(SCOPES):
        raise ValueError('Need both all-neuron and visual-region cohorts')
    all_rows = {r['unit_uid']: r for r in cohorts['all']}
    if any(all_rows.get(r['unit_uid']) != r for r in cohorts['visual']):
        raise ValueError('Visual cohort must be an unchanged subset of all neurons')
    return index, cohorts, paths, hashes


def collect_centroids(task):
    import numpy as np
    from src.artifacts.store import ArtifactStore, digest
    root, entry, cohort_paths = task
    store = ArtifactStore(root)
    cohorts = {scope: json.loads(Path(path).read_text()) for scope, path in cohort_paths.items()}
    statistics = {scope: {} for scope in SCOPES}
    pooling, provenance = {}, []
    expected_dimension = 256 if entry['variant'] == VARIANTS[0] else 512
    for dataset in DATASETS:
        rows, x, windows, payloads = read_dataset(store, entry, dataset)
        if x.shape[1] != expected_dimension:
            raise ValueError('Unexpected embedding dimension')
        lookup = {r['unit_uid']: i for i, r in enumerate(rows)}
        if len(lookup) != len(rows):
            raise ValueError('Duplicate neuron')
        for scope, cohort in cohorts.items():
            selected = [r for r in cohort if r['dataset_id'] == dataset]
            if scope == 'all' and len(selected) != len(rows):
                raise ValueError('All-neuron population changed')
            indices = []
            for row in selected:
                i = lookup.get(row['unit_uid'])
                if i is None or rows[i] != row:
                    raise ValueError('Changed neuron metadata or firing rate')
                indices.append(i)
            stats = summarize_population(x[np.asarray(indices, dtype=int)])
            stats.update(animals=len({r['subject_uid'] for r in selected}),
                         sessions=len({r['session_uid'] for r in selected}))
            statistics[scope][dataset] = stats
        pooling[dataset] = digest(windows)
        provenance.append(dict(dataset=dataset, consumed_payloads=payloads))
        del x
    records = []
    for scope in SCOPES:
        for a, b in combinations(DATASETS, 2):
            left, right = statistics[scope][a], statistics[scope][b]
            records.append(dict(scope=scope, variant=entry['variant'], epoch=entry['epoch'],
                dataset_a=a, dataset_b=b, pair=f'{NAMES[a]}–{NAMES[b]}',
                neurons_a=left['neurons'], neurons_b=right['neurons'], dimensions=expected_dimension,
                **pair_metrics(left, right)))
    print(f"CENTROIDS_COMPLETE {entry['label']}", flush=True)
    return dict(label=entry['label'], variant=entry['variant'], epoch=entry['epoch'],
                collection_id=entry['collection_id'], checkpoint_id=entry['checkpoint_id'],
                statistics=statistics, records=records, pooling=pooling, consumed_payloads=provenance)


def render_rates(folder, store, index, cohorts, hashes, scale):
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.cm import ScalarMappable
    from src.artifacts.store import file_digest
    plots, provenance = [], []
    low, high = scale['vmin_hz'], scale['vmax_hz']
    norm = LogNorm(low, high, clip=True)
    for scope, rows in cohorts.items():
        panels = sorted([p for p in index['panels'] if p['scope'] == scope], key=lambda p: p['epoch'])
        if [p['epoch'] for p in panels] != list(EPOCHS):
            raise ValueError('Missing or duplicate retained-epoch projection')
        rates = np.clip([r['firing_rate_hz'] for r in rows], low, high)
        order = np.random.default_rng(42).permutation(len(rows))
        fig, axes = plt.subplots(2, 3, figsize=(15, 11.5))
        fig.subplots_adjust(left=.035, right=.99, bottom=.09, top=.76, hspace=.15, wspace=.04)
        for ax, panel in zip(axes.flat, panels, strict=True):
            pid = panel['projection_id']
            coordinate_file = verified_file(store, 'analyses', pid, 'coordinates.npy')
            cohort_file = verified_file(store, 'analyses', pid, 'cohort.json')
            if file_digest(cohort_file) != hashes[scope]:
                raise ValueError('Projection neuron ordering changed')
            xy = np.load(coordinate_file, allow_pickle=False)
            if xy.shape != (len(rows), 2) or not np.isfinite(xy).all():
                raise ValueError('Invalid saved coordinates')
            ax.scatter(*xy[order].T, c=rates[order], norm=norm, cmap='viridis',
                       s=.45 if scope == 'all' else .8, alpha=.8, linewidths=0, rasterized=True)
            ax.set_title(f"Epoch {panel['epoch']}", fontsize=16, pad=8)
            ax.set_aspect('equal', adjustable='datalim')
            ax.set(xticks=[], yticks=[])
            ax.margins(.04)
            for spine in ax.spines.values():
                spine.set_color('#d9dde4')
            provenance.append(dict(scope=scope, epoch=panel['epoch'], projection_id=pid,
                                   coordinates_sha256=file_digest(coordinate_file), cohort_sha256=hashes[scope]))
        fig.suptitle(f'NuCLR 42M UMAPs across pretraining\n{SCOPES[scope]} · colored by firing rate', y=.98, fontsize=21)
        fig.text(.5, .90, f'{len(rows):,} identical neurons · original coordinates · no subsampling', ha='center', fontsize=12)
        cax = fig.add_axes([.33, .831, .34, .012])
        ticks = [low, *[v for v in (.01, .02, .05, .1, .2, .5, 1, 2, 5, 10, 20, 50) if low*1.4 < v < high/1.4], high]
        bar = fig.colorbar(ScalarMappable(norm=norm, cmap='viridis'), cax=cax, orientation='horizontal', extend='both', ticks=ticks)
        bar.ax.set_xticklabels([f'{v:.2g}' for v in ticks])
        bar.ax.minorticks_off()
        bar.ax.tick_params(labelsize=10, pad=2)
        bar.ax.set_title('Firing rate (Hz) · log scale · pooled 5th–95th percentile', fontsize=11, pad=7)
        fig.text(.5, .043, 'One color scale for both figures and every epoch; percentiles use all 179,540 neurons. Out-of-range values are clipped.',
                 ha='center', fontsize=9.5)
        fig.text(.5, .022, 'Zeros use the lower endpoint color. Independent UMAP fits; positions and distances across panels are not directly comparable.',
                 ha='center', fontsize=9.5)
        stem = f'{scope}_neurons_by_firing_rate'
        for extension in ('png', 'pdf', 'svg'):
            fig.savefig(folder/f'{stem}.{extension}', dpi=220, facecolor='white')
        plt.close(fig)
        plots.append(stem+'.png')
    return plots, provenance


def render_centroids(folder, records):
    import matplotlib.pyplot as plt
    plots = []
    for scope in SCOPES:
        fig, axes = plt.subplots(2, 3, figsize=(14, 9))
        fig.subplots_adjust(left=.075, right=.985, bottom=.23, top=.79, wspace=.23, hspace=.34)
        for column, (a, b) in enumerate(combinations(DATASETS, 2)):
            for row, metric in enumerate(('euclidean_distance', 'spread_normalized_distance')):
                ax = axes[row, column]
                for variant in VARIANTS:
                    selected = sorted([r for r in records if r['scope'] == scope and r['variant'] == variant
                                       and r['dataset_a'] == a and r['dataset_b'] == b], key=lambda r: r['epoch'])
                    if [r['epoch'] for r in selected] != list(EPOCHS):
                        raise ValueError('Incomplete centroid trajectory')
                    ax.plot(EPOCHS, [r[metric] for r in selected], color=COLORS[variant],
                            marker='o', linewidth=2.2, label=variant)
                ax.set(xlabel='Epoch', xticks=EPOCHS, xlim=(4, 31), ylim=(0, None))
                if row == 0:
                    ax.set_title(f'{NAMES[a]}–{NAMES[b]}', fontsize=15)
                if column == 0:
                    ax.set_ylabel('Raw Euclidean distance' if row == 0 else 'Centroid distance /\nwithin-dataset RMS radius')
                ax.spines[['top', 'right']].set_visible(False)
                ax.grid(axis='y', alpha=.2)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .88), ncols=2, frameon=False, fontsize=12)
        fig.suptitle(f'Dataset-centroid distances across pretraining\n{SCOPES[scope]} · scaled NuCLR 10M versus 42M', fontsize=18, y=.98)
        fig.text(.5, .045, 'Centroids use original embeddings: average windows within each neuron, then weight neurons equally within each dataset.\n'
                 'Top: raw distances depend on embedding scale and dimension (256 vs 512). Bottom: divide by pooled within-dataset RMS radius.\n'
                 'Same neurons and windows at every epoch; zero-rate neurons retained. Descriptive distances; no resampling intervals.',
                 ha='center', va='bottom', fontsize=9.5, linespacing=1.5)
        stem = f'{scope}_dataset_centroid_distances'
        for extension in ('png', 'pdf', 'svg'):
            fig.savefig(folder/f'{stem}.{extension}', dpi=220, facecolor='white')
        plt.close(fig)
        plots.append(stem+'.png')
    return plots


def main():
    parser = argparse.ArgumentParser(__doc__)
    for name in ('store', 'extractions', 'work'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--source', required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        raise RuntimeError('Use an existing allocation; never compute on the login node')
    if not 1 <= args.workers <= int(os.environ['SLURM_CPUS_PER_TASK']):
        raise ValueError('Workers exceed allocated CPUs')
    import matplotlib
    matplotlib.use('Agg')
    import numpy as np
    from src.artifacts.store import ArtifactStore, digest, file_digest, implementation_stamp, write_json
    start = time.monotonic()
    args.work.mkdir(parents=True, exist_ok=True)

    def status(state, **extra):
        value = dict(state=state, updated_at=datetime.now(timezone.utc).isoformat(),
                     job_id=os.environ['SLURM_JOB_ID'], step_id=os.environ['SLURM_STEP_ID'],
                     elapsed_seconds=time.monotonic()-start)
        value.update(extra)
        write_json(args.work/'status.tmp.json', value)
        (args.work/'status.tmp.json').replace(args.work/'status.json')
        print(json.dumps(value), flush=True)

    try:
        status('validating')
        store = ArtifactStore(args.store)
        index, cohorts, paths, hashes = load_cohorts(store, args.source)
        _, scale = rate_color_scale(cohorts['all'])
        entries = load_entries(store, args.extractions)
        source = implementation_stamp()
        implementation = dict(source=source, script_sha256=file_digest(__file__),
            helpers={name: file_digest(Path(__file__).with_name(name+'.py')) for name in
                     ('analyze_42m_epochs', 'compare_e10_visual_regions', 'compare_e10_model_sizes',
                      'compare_e10_single_scaled', 'recolor_umap_epoch_grid')})
        status('measuring_centroids', completed=0, total=len(entries))
        results = []
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn')) as pool:
            futures = [pool.submit(collect_centroids, (str(store.root), entry, paths)) for entry in entries]
            for future in as_completed(futures):
                results.append(future.result())
                status('measuring_centroids', completed=len(results), total=len(entries))
        results.sort(key=lambda r: (r['variant'], r['epoch']))
        if len({digest(r['pooling']) for r in results}) != 1:
            raise ValueError('Pooling windows changed across models or epochs')
        records = [row for result in results for row in result['records']]
        # A single reference cohort is checked exactly in every worker, including firing rates.
        recipe = dict(operation='nuclr_model_sizes_firing_rate_umaps_and_centroids_v1',
            source_umaps=args.source, cohorts_sha256=hashes, epochs=EPOCHS, variants=VARIANTS,
            rate_color_scale=scale, coordinate_policy='reuse_exact_saved_42M_coordinates_without_refitting',
            centroid_space='full_original_encoder_embeddings', pooling='equal_windows_per_neuron_then_equal_neurons_per_dataset',
            population='fixed_all_neurons_and_six_visual_region_subset_including_zero_rates',
            primary_metric='Euclidean distance between each pair of dataset centroids',
            secondary_metric='Euclidean distance / sqrt((mean squared radius A + mean squared radius B)/2)',
            normalization_note='Equal dataset weights in denominator; removes uniform scale, translation, and coordinate-replication effects; not all geometry differences',
            source_payloads_sha256=digest(results), implementation=implementation)
        parents = [dict(kind='analyses', id=args.source)] + [dict(kind='collections', id=e['collection_id']) for e in entries]
        status('rendering')
        with store.build('analyses', recipe, '10M/42M centroid trajectories and rate-colored 42M UMAPs', parents) as (stage, aid):
            if stage is not None:
                rate_plots, projections = render_rates(stage, store, index, cohorts, hashes, scale)
                centroid_plots = render_centroids(stage, records)
                write_csv(stage/'centroid_distances.csv', records)
                write_json(stage/'measurements.json', results)
                write_json(stage/'color_scale.json', scale)
                write_json(stage/'projection_provenance.json', projections)
                np.savez(stage/'centroids.npz', **{f"{r['label']}_{scope}_{dataset}": np.asarray(stats['centroid'])
                    for r in results for scope, populations in r['statistics'].items() for dataset, stats in populations.items()})
                write_json(stage/'index.json', dict(plots=rate_plots+centroid_plots, epochs=EPOCHS,
                    source_umaps=args.source, firing_rate_scale=scale, centroid_metrics='centroid_distances.csv',
                    coverage=index['coverage'], neurons=index['neurons'], normalization=recipe['secondary_metric']))
                if implementation_stamp() != source:
                    raise ValueError('Runtime source changed during analysis')
        result = dict(analysis_id=aid, directory=str(store.path('analyses', aid)), elapsed_seconds=time.monotonic()-start)
        write_json(args.work/'completed.json', result)
        status('complete', **result)
    except Exception as exc:
        status('failed', error=repr(exc))
        raise


if __name__ == '__main__':
    main()
