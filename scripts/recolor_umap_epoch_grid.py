"""Recolor the saved epoch UMAPs without refitting or changing the neuron cohort."""
import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path


def rate_color_scale(rows):
    import numpy as np
    rates = np.array([r['firing_rate_hz'] for r in rows], dtype=float)
    if not np.isfinite(rates).all() or np.any(rates < 0):
        raise ValueError('Expected finite nonnegative firing rates')
    low, high = np.percentile(rates, [5, 95])
    if not 0 < low < high:
        raise ValueError('The requested log scale requires a positive fifth percentile below the 95th')
    return rates, dict(vmin_hz=float(low), vmax_hz=float(high), percentiles=[5, 95],
                      below_range=int(sum(rates < low)), above_range=int(sum(rates > high)),
                      zero_rate_neurons=int(sum(rates == 0)), normalization='logarithmic',
                      cohort=f'all {len(rows)} plotted neurons pooled across datasets; shared across panels',
                      out_of_range='clipped to endpoint colors; zeros use the lower endpoint color')


def render(folder, panels, coordinates, rows, palettes, rate_scale):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.lines import Line2D
    from matplotlib.cm import ScalarMappable
    from matplotlib.backends.backend_pdf import PdfPages
    import numpy as np

    order = np.random.default_rng(42).permutation(len(rows))
    rates = np.array([r['firing_rate_hz'] for r in rows])
    region_counts = Counter(r['display_brain_region'] for r in rows)
    cell_counts = Counter(r['cell_type'] for r in rows)
    titles = {'firing_rate': 'Firing rate', 'brain_region': 'Brain region', 'cell_type': 'Cell type'}
    stems = []
    with PdfPages(folder / 'umap_colorways.pdf') as combined:
        for colorway in titles:
            extra = max(3.6, .17*((len(region_counts)+13)//14)+.6) if colorway == 'brain_region' else 0.
            height = 8.4 + extra
            fig, axes = plt.subplots(2, 6, figsize=(23, height))
            # Preserve the physical size of every panel across all colorways.
            fig.subplots_adjust(left=.055, right=.995, bottom=(.085*8.4+extra)/height,
                                top=(.81*8.4+extra)/height, wspace=.06, hspace=.19)
            for row_number, variant in enumerate(('NuCLR', 'NuCLR-RD')):
                selected = sorted([p for p in panels if p['variant'] == variant], key=lambda p: p['epoch'])
                if len(selected) != 6:
                    raise ValueError('Expected six checkpoints for each variant')
                for column, panel in enumerate(selected):
                    ax = axes[row_number, column]
                    xy = coordinates[panel['label']]
                    common = dict(linewidths=0, rasterized=True)
                    if colorway == 'firing_rate':
                        norm = LogNorm(rate_scale['vmin_hz'], rate_scale['vmax_hz'], clip=True)
                        clipped = np.clip(rates, rate_scale['vmin_hz'], rate_scale['vmax_hz'])
                        ax.scatter(*xy[order].T, c=clipped[order], norm=norm, cmap='viridis', s=1.1, alpha=.75, **common)
                    elif colorway == 'brain_region':
                        colors = np.array([palettes['brain_region'][r['display_brain_region']] for r in rows])
                        ax.scatter(*xy[order].T, c=colors[order], s=1.1, alpha=.75, **common)
                    else:
                        known = np.array([r['cell_type'] != 'Unlabeled' for r in rows])
                        ax.scatter(*xy[~known].T, color=palettes['cell_type']['Unlabeled'], s=1.1, alpha=.3, **common)
                        show = order[known[order]]
                        colors = np.array([palettes['cell_type'][r['cell_type']] for r in rows])
                        ax.scatter(*xy[show].T, c=colors[show], s=10, alpha=.95, **common)
                    ax.set_title(f'Epoch {panel["epoch"]}', fontsize=13, pad=7)
                    ax.set_aspect('equal', adjustable='datalim')
                    ax.set_xticks([])
                    ax.set_yticks([])
                    for spine in ax.spines.values():
                        spine.set_color('#d9dde4')
                    if column == 0:
                        ax.set_ylabel(variant, fontsize=17, fontweight='bold', labelpad=14)
            fig.suptitle(f'Embedding UMAPs across pretraining · {titles[colorway]}', fontsize=22, y=1-.126/height)
            subtitle = f'{len(rows):,} identical neurons · original UMAP coordinates · full embeddings'
            if colorway == 'brain_region':
                subtitle += f' · Beryl areas, cortical layers merged ({len(region_counts)-1} areas + unassigned)'
            fig.text(.5, 1-.6132/height, subtitle, ha='center', fontsize=12, color='#555555')
            if colorway == 'firing_rate':
                bar_axis = fig.add_axes([.35, 1-1.16/height, .3, .13/height])
                norm = LogNorm(rate_scale['vmin_hz'], rate_scale['vmax_hz'], clip=True)
                low, high = rate_scale['vmin_hz'], rate_scale['vmax_hz']
                ticks = [low, *[value for value in [1, 2, 5, 10, 20] if low < value < high], high]
                bar = fig.colorbar(ScalarMappable(norm=norm, cmap='viridis'), cax=bar_axis,
                                   orientation='horizontal', extend='both', ticks=ticks)
                bar.ax.set_xticklabels([f'{value:.2f}' if value in (low, high) else f'{value:g}' for value in ticks])
                bar.ax.minorticks_off()
                bar.ax.tick_params(labelsize=9, pad=2)
                bar.ax.set_title('Firing rate (Hz) · log scale · 5th–95th percentile', fontsize=10, pad=5)
                footer = 'Shared color range across all panels; values outside the range, including zero, use the endpoint colors.'
            elif colorway == 'brain_region':
                labels = sorted(region_counts, key=lambda value: (value == 'Unassigned', value))
                handles = [Line2D([], [], marker='o', linestyle='none', markersize=4,
                                  color=palettes['brain_region'][label], label=label) for label in labels]
                fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.52, (extra+.05)/height),
                           ncols=14, frameon=False, fontsize=8, columnspacing=1.35, handletextpad=.25, labelspacing=.5)
                footer = 'Unassigned includes non-gray-matter and unmapped gray-area labels. Each Beryl area has one fixed color across panels.'
            else:
                names = {'Sst': 'SST', 'Vip': 'VIP', 'Pvalb': 'PVALB', 'Unlabeled': 'Unlabeled / unavailable'}
                handles = [Line2D([], [], marker='o', linestyle='none', markersize=6,
                                  color=palettes['cell_type'][label], label=f'{names[label]} (n={cell_counts[label]:,})')
                           for label in ('Sst', 'Vip', 'Pvalb', 'Unlabeled')]
                fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, 1-.7896/height),
                           ncols=4, frameon=False, fontsize=11)
                footer = 'Annotated neurons highlighted over gray unlabeled neurons. VB: stored optotagging labels; VC: recovered Zen labels; IBL: unavailable.'
            fig.text(.5, .24/height, footer + '\nAll figures reuse independent fits; between-panel positions are not directly comparable.',
                     ha='center', va='center', fontsize=9, color='#555555')
            stem = f'umap_epoch_grid_{colorway}'
            for extension in ('png', 'pdf', 'svg'):
                fig.savefig(folder / f'{stem}.{extension}', dpi=220, facecolor='white')
            combined.savefig(fig, dpi=220, facecolor='white')
            plt.close(fig)
            stems.append(stem)
            print(f'RENDERED {stem}', flush=True)
    return stems


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--store', type=Path, default=Path('artifacts'))
    parser.add_argument('--coding-labels', type=Path, required=True)
    parser.add_argument('--atlas', type=Path, default=Path('artifacts/.working/cache/ibl_atlas_regions'))
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        raise RuntimeError('Run on the existing CPU analysis allocation')
    import matplotlib
    matplotlib.use('Agg')
    import numpy as np
    from src.artifacts.brain_region_decoding import beryl_gray_mapping
    from src.artifacts.embedding_overview import add_coding_labels, categorical_palettes
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json

    store = ArtifactStore(args.store)
    source = store.read('analyses', args.source)
    if source['recipe']['operation'] != 'dataset_colored_umap_epoch_grid_v1':
        raise ValueError('Expected the existing dataset-colored UMAP epoch grid')
    source_folder = store.path('analyses', args.source)
    index = json.loads((source_folder / 'index.json').read_text())
    store.read('analyses', index['cohort_id'])
    cohort_path = store.path('analyses', index['cohort_id']) / 'cohort.json'
    original = json.loads(cohort_path.read_text())
    coordinates, inputs = {}, []
    for panel in index['panels']:
        manifest = store.read('analyses', panel['projection_id'], verify=False)
        folder = store.path('analyses', panel['projection_id'])
        hashes = {name: file_digest(folder / name) for name in ('coordinates.npy', 'cohort.json')}
        if any(value != manifest['files'][name] for name, value in hashes.items()):
            raise ValueError('Projection payload checksum mismatch')
        if hashes['cohort.json'] != file_digest(cohort_path):
            raise ValueError('UMAP panels do not use identical ordered neurons')
        xy = np.load(folder / 'coordinates.npy', allow_pickle=False)
        if xy.shape != (len(original), 2) or not np.isfinite(xy).all():
            raise ValueError('Invalid saved coordinates')
        coordinates[panel['label']] = xy
        inputs.append(dict(label=panel['label'], projection_id=panel['projection_id'], files_sha256=hashes))
    rows = add_coding_labels(original, args.coding_labels)
    mapping = beryl_gray_mapping(args.atlas)
    unknown = {r['brain_region'] for r in rows} - mapping.keys()
    if unknown:
        raise ValueError(f'Unknown atlas region acronyms: {sorted(unknown)}')
    for row in rows:
        row['display_brain_region'] = mapping[row['brain_region']] or 'Unassigned'
    _, scale = rate_color_scale(rows)
    palette_rows = [dict(r, brain_region=r['display_brain_region']) for r in rows]
    palettes = categorical_palettes(palette_rows)
    palettes = {key: palettes[key] for key in ('brain_region', 'cell_type')}
    palettes['brain_region']['Unassigned'] = '#b8bdc5'
    palettes['cell_type']['Unlabeled'] = '#b8bdc5'
    recipe = dict(operation='umap_epoch_grid_metadata_colorways_v1', source=args.source, input_projections=inputs,
        coordinates='exact_saved_coordinates_no_refit_no_resampling', rate_scale=scale,
        region_mapping='Beryl gray areas; cortical layers merged; non-gray/unassigned in gray',
        atlas_files={name: file_digest(args.atlas / name) for name in ('allen_structure_tree.csv', 'beryl.npy')},
        coding_annotations_sha256=file_digest(args.coding_labels),
        cell_types='VB source labels + recovered VC lolcat_celltype annotation; wt/unavailable=Unlabeled; IBL unavailable',
        palettes=palettes, implementation=implementation_stamp(), script_sha256=file_digest(__file__))
    with store.build('analyses', recipe, 'Epoch UMAPs colored by firing rate, brain region and cell type',
                     [dict(kind='analyses', id=args.source)]) as (stage, aid):
        if stage is not None:
            stems = render(stage, index['panels'], coordinates, rows, palettes, scale)
            write_json(stage / 'color_scales.json', dict(firing_rate=scale, palettes=palettes))
            fields = ['unit_uid', 'dataset_id', 'firing_rate_hz', 'brain_region', 'display_brain_region', 'cell_type', 'cell_type_source']
            with (stage / 'plot_metadata.csv').open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
                writer.writeheader()
                writer.writerows(rows)
            write_json(stage / 'index.json', dict(plots=[f'{stem}.png' for stem in stems],
                       combined_pdf='umap_colorways.pdf', source_analysis=args.source, neurons=len(rows),
                       cell_type_counts=dict(Counter(r['cell_type'] for r in rows)),
                       brain_region_counts=dict(Counter(r['display_brain_region'] for r in rows)),
                       firing_rate_scale=scale))
    result = dict(analysis_id=aid, directory=str(store.path('analyses', aid)))
    pointer = ('umap_colorways_all_neurons_analysis.json' if source['recipe']['per_dataset'] is None
               else 'umap_colorways_analysis.json')
    pointer_directory = store.root / 'catalog' / 'views' / args.source
    pointer_directory.mkdir(parents=True, exist_ok=True)
    write_json(pointer_directory / pointer, result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
