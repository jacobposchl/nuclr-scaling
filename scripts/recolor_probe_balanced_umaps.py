"""Recolor the saved six-region NuCLR UMAPs by visual area and measured rate."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

from recolor_umap_epoch_grid import rate_color_scale

REGION_COLORS = {
    'VISp': '#0072b2', 'VISl': '#e69f00', 'VISal': '#009e73',
    'VISam': '#cc79a7', 'VISpm': '#d55e00', 'VISrl': '#56b4e9',
}


def render(folder, panels, coordinates, rows, scale):
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LogNorm
    from matplotlib.lines import Line2D
    import numpy as np

    order = np.random.default_rng(42).permutation(len(rows))
    counts = Counter(row['visual_area'] for row in rows)
    area_colors = np.array([REGION_COLORS[row['visual_area']] for row in rows])
    rates = np.array([row['firing_rate_hz'] for row in rows], dtype=float)
    low, high = scale['vmin_hz'], scale['vmax_hz']
    norm = LogNorm(low, high, clip=True)
    clipped = np.clip(rates, low, high)
    plots = []
    with PdfPages(folder / 'umap_brain_region_and_firing_rate.pdf') as combined:
        for colorway, title in [('brain_region', 'Brain region'), ('firing_rate', 'Firing rate')]:
            fig, axes = plt.subplots(2, 2, figsize=(13, 11))
            # Match the dataset-colored source figure's panel layout and limits.
            fig.subplots_adjust(left=.035, right=.985, bottom=.09, top=.79, wspace=.06, hspace=.12)
            for ax, panel in zip(axes.flat, panels, strict=True):
                xy = coordinates[panel['label']]
                color_args = (dict(c=area_colors[order]) if colorway == 'brain_region'
                              else dict(c=clipped[order], norm=norm, cmap='viridis'))
                ax.scatter(*xy[order].T, **color_args, s=.6, alpha=.85, linewidths=0, rasterized=True)
                ax.set_title(f'Epoch {panel["epoch"]}', fontsize=17, pad=9)
                ax.set_aspect('equal', adjustable='datalim')
                ax.set_xticks([])
                ax.set_yticks([])
                ax.margins(.04)
                for spine in ax.spines.values():
                    spine.set_color('#d9dde4')
            fig.suptitle(f'Shared visual cortex · {title.lower()}', fontsize=25, y=.975)
            fig.text(.5, .928, f'Probe-balanced NuCLR · {len(rows):,} identical neurons · original UMAP coordinates',
                     ha='center', fontsize=13.5, color='#444444')
            if colorway == 'brain_region':
                handles = [Line2D([], [], color=color, marker='o', linestyle='none', markersize=8,
                                  label=f'{region} ({counts[region]:,})')
                           for region, color in REGION_COLORS.items()]
                fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .88),
                           ncols=6, frameon=False, fontsize=11, columnspacing=1.2, handletextpad=.45)
                footer = 'Six shared visual areas; cortical layers merged. Each area has the same color at every epoch.'
            else:
                cax = fig.add_axes([.30, .858, .40, .014])
                ticks = [low, *[v for v in (.1, .2, .5, 1, 2, 5, 10, 20, 50) if low*1.3 < v < high/1.3], high]
                bar = fig.colorbar(ScalarMappable(norm=norm, cmap='viridis'), cax=cax,
                                   orientation='horizontal', extend='both', ticks=ticks)
                bar.ax.set_xticklabels([f'{v:.2g}' for v in ticks])
                bar.ax.minorticks_off()
                bar.ax.tick_params(labelsize=10, pad=2)
                bar.ax.set_title('Firing rate (Hz) · logarithmic scale · pooled 5th–95th percentile', fontsize=11, pad=7)
                footer = 'One shared color scale; values outside the range, including zero, use the endpoint colors.'
            fig.text(.5, .047, footer, ha='center', fontsize=10, color='#555555')
            fig.text(.5, .024, 'Saved coordinates and neuron order are unchanged. Independent fits; positions across epochs are arbitrary.',
                     ha='center', fontsize=10, color='#555555')
            stem = f'umap_epochs_by_{colorway}'
            for suffix in ('png', 'pdf'):
                fig.savefig(folder / f'{stem}.{suffix}', dpi=220, facecolor='white')
            combined.savefig(fig, dpi=220, facecolor='white')
            plt.close(fig)
            plots.append(f'{stem}.png')
            print(f'RENDERED {stem}', flush=True)
    return plots


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--store', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        raise RuntimeError('Render inside an existing allocation, never on the login node')
    import matplotlib
    matplotlib.use('Agg')
    import numpy as np
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json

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
        status('validating')
        store = ArtifactStore(args.store)
        source = store.read('analyses', args.source)
        if source['recipe']['operation'] != 'probe_balanced_six_visual_regions_umap_epoch_grid_v1':
            raise ValueError('Expected the saved balanced-model visual-cortex UMAPs')
        index = json.loads((store.path('analyses', args.source) / 'index.json').read_text())
        store.read('analyses', index['cohort_id'])
        cohort_path = store.path('analyses', index['cohort_id']) / 'cohort.json'
        cohort_hash = file_digest(cohort_path)
        original = json.loads(cohort_path.read_text())
        if len(original) != 46442 or len({row['unit_uid'] for row in original}) != len(original):
            raise ValueError('Unexpected or duplicate source neuron cohort')
        panels = sorted(index['panels'], key=lambda panel: panel['epoch'])
        if [panel['epoch'] for panel in panels] != [5, 10, 20, 30]:
            raise ValueError('Expected epochs 5, 10, 20, 30')
        coordinates, inputs = {}, []
        for panel in panels:
            manifest = store.read('analyses', panel['projection_id'], verify=False)
            folder = store.path('analyses', panel['projection_id'])
            hashes = {name: file_digest(folder / name) for name in ('coordinates.npy', 'cohort.json')}
            if any(value != manifest['files'][name] for name, value in hashes.items()):
                raise ValueError('Projection checksum mismatch')
            if hashes['cohort.json'] != cohort_hash:
                raise ValueError('Neuron identities, order or metadata differ between epochs')
            xy = np.load(folder / 'coordinates.npy', allow_pickle=False)
            if xy.shape != (len(original), 2) or not np.isfinite(xy).all():
                raise ValueError('Invalid saved coordinates')
            coordinates[panel['label']] = xy
            inputs.append(dict(label=panel['label'], projection_id=panel['projection_id'], files_sha256=hashes))
        mapping = index['selection']['raw_to_area']
        rows = [dict(row, visual_area=mapping[row['brain_region']]) for row in original]
        if {row['visual_area'] for row in rows} != set(REGION_COLORS):
            raise ValueError('Unexpected visual area mapping')
        observed = Counter((row['dataset_id'], row['visual_area']) for row in rows)
        expected = {(row['dataset'], row['region']): row['neurons'] for row in index['region_coverage']}
        if dict(observed) != expected:
            raise ValueError('Region coverage differs from the source analysis')
        _, scale = rate_color_scale(rows)
        stamp = implementation_stamp()
        recipe = dict(operation='probe_balanced_visual_umap_metadata_colors_v1', source_analysis=args.source,
            input_projections=inputs, coordinates='exact_saved_coordinates; no_refit_or_resampling',
            region_mapping=index['selection'], region_palette=REGION_COLORS, firing_rate_scale=scale,
            firing_rate_source='measured spikes per second over each collection neuron\'s extraction windows',
            implementation=stamp, script_sha256=file_digest(__file__),
            helper_sha256=file_digest(Path(__file__).with_name('recolor_umap_epoch_grid.py')))
        status('rendering', neurons=len(rows), firing_rate_scale=scale)
        with store.build('analyses', recipe, 'Balanced NuCLR visual cortex: brain-region and firing-rate colors',
                         [dict(kind='analyses', id=args.source)]) as (stage, aid):
            if stage is not None:
                plots = render(stage, panels, coordinates, rows, scale)
                write_json(stage / 'color_scales.json', dict(brain_region=REGION_COLORS, firing_rate=scale))
                fields = ['unit_uid', 'dataset_id', 'brain_region', 'visual_area', 'firing_rate_hz']
                with (stage / 'plot_metadata.csv').open('w', newline='') as stream:
                    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
                    writer.writeheader()
                    writer.writerows(rows)
                write_json(stage / 'index.json', dict(plots=plots, combined_pdf='umap_brain_region_and_firing_rate.pdf',
                    source_analysis=args.source, panels=panels, neurons=len(rows),
                    brain_region_counts=dict(Counter(row['visual_area'] for row in rows)),
                    firing_rate_scale=scale, input_projections=inputs))
                if implementation_stamp() != stamp:
                    raise ValueError('Source changed during rendering')
        store.read('analyses', aid)
        result = dict(analysis_id=aid, directory=str(store.path('analyses', aid)), neurons=len(rows))
        write_json(args.output / 'summary.json', result)
        status('complete', **result)
    except Exception as error:
        status('failed', error=str(error))
        raise


if __name__ == '__main__':
    main()
