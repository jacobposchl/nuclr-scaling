"""Matched-neuron UMAP fits and dataset, rate, and cell-type comparison figures."""

from collections import Counter
import json
from pathlib import Path
import time

import numpy as np

from .collections import load_unit_means
from .embedding_overview import DATASET_LABELS, add_coding_labels
from .store import ArtifactStore, digest, write_json


VARIANTS = ('10m-vb', '10m-vc', '10m-ibl', '10m-scaled', '42m-deep', '42m-wide', '95m-wide')
TITLES = ('10M VB', '10M VC', '10M IBL', '10M scaled', '42M deep', '42M wide', '95M wide')
DATASET_COLORS = dict(zip(DATASET_LABELS, ('#3b4cc0', '#b40426', '#13866e')))
CELL_COLORS = {'Sst': '#1565c0', 'Vip': '#d81b60', 'Pvalb': '#2e7d32', 'Unlabeled': '#b8bdc5'}


def prepare_metadata(store, entry, labels_path):
    folder = store.path('collections', entry['collection_id'])
    store.read('collections', entry['collection_id'])
    index = json.loads((folder / 'index.json').read_text())
    original = [row for session in index['sessions']
                for row in json.loads((folder / session['shard'] / 'units.json').read_text())]
    if len(original) != int(entry['neurons']) or len({r['unit_uid'] for r in original}) != len(original):
        raise ValueError('Unexpected or duplicate neuron identities')
    rows = add_coding_labels(original, labels_path)
    if set(r['cell_type'] for r in rows) - CELL_COLORS.keys():
        raise ValueError('Unknown cell-type label')
    if set(r['dataset_id'] for r in rows) != DATASET_COLORS.keys():
        raise ValueError('Expected all three datasets')
    rates = np.array([r['firing_rate_hz'] for r in rows], dtype=float)
    if not np.isfinite(rates).all() or np.any(rates < 0):
        raise ValueError('Firing rates must be finite and nonnegative')
    low, high = np.percentile(rates, [5, 95])
    if not 0 < low < high:
        raise ValueError('Logarithmic color limits require a positive fifth percentile')
    scale = dict(vmin_hz=float(low), vmax_hz=float(high), percentiles=[5, 95],
                 zero_rate_neurons=int((rates == 0).sum()), normalization='logarithmic',
                 out_of_range='clip to endpoint colors', population='all neurons pooled across datasets')
    return rows, digest(original), scale


def fit_checkpoint(store_root, entry, metadata_identity, options, implementation):
    from umap import UMAP

    start = time.monotonic()
    store = ArtifactStore(store_root)
    recipe = dict(operation='checkpoint_comparison_umap_v1', collection_id=entry['collection_id'],
                  metadata_identity=metadata_identity, umap=options, implementation=implementation,
                  representation='full unit_mean; no scaling, normalization, PCA, or subsampling')
    label = f"{entry['variant']} E{entry['epoch']}"
    with store.build('analyses', recipe, label,
                     [dict(kind='collections', id=entry['collection_id'])]) as (stage, analysis_id):
        if stage is not None:
            values, rows = load_unit_means(store, [entry['collection_id']], max_rows=int(entry['neurons']))
            for row in rows:
                row.pop('collection_id')
            if digest(rows) != metadata_identity:
                raise ValueError(f'{label}: neurons, ordering, or metadata differ across checkpoints')
            if values.shape != (int(entry['neurons']), int(entry['dimension'])):
                raise ValueError(f'{label}: unexpected embedding dimensions')
            print(f'Fitting {label}: {values.shape[0]:,} neurons, {values.shape[1]} dimensions', flush=True)
            coordinates = UMAP(**options).fit_transform(values)
            if coordinates.shape != (len(rows), 2) or not np.isfinite(coordinates).all():
                raise ValueError(f'{label}: invalid UMAP coordinates')
            np.save(stage / 'coordinates.npy', coordinates, allow_pickle=False)
            write_json(stage / 'index.json', dict(neurons=len(rows), dimension=values.shape[1],
                       metadata_identity=metadata_identity, elapsed_seconds=time.monotonic() - start))
    print(f"Completed {label} in {(time.monotonic() - start) / 60:.1f} min", flush=True)
    return dict(variant=entry['variant'], epoch=int(entry['epoch']), collection_id=entry['collection_id'],
                projection_id=analysis_id, path=str(store.path('analyses', analysis_id) / 'coordinates.npy'))



def render_comparison(output, panels, rows, rate_scale):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LogNorm
    from matplotlib.lines import Line2D

    output = Path(output)
    coordinates = {(p['variant'], int(p['epoch'])): np.load(p['path'], allow_pickle=False) for p in panels}
    if len(coordinates) != len(panels):
        raise ValueError('Duplicate variant/epoch projections')
    if any(x.shape != (len(rows), 2) or not np.isfinite(x).all() for x in coordinates.values()):
        raise ValueError('Invalid saved projection')
    variants = [v for v in VARIANTS if any(p['variant'] == v for p in panels)]
    epochs = sorted({int(p['epoch']) for p in panels})
    across_epochs = any(sum(p['variant'] == v for p in panels) > 1 for v in variants)
    if across_epochs:
        nrows, ncols = len(variants), len(epochs)
        slots = [(v, e) for v in variants for e in epochs]
    else:
        ncols = min(4, len(panels))
        nrows = (len(panels) + ncols - 1) // ncols
        slots = [(p['variant'], int(p['epoch'])) for p in panels]
    order = np.random.default_rng(42).permutation(len(rows))
    dataset_colors = np.array([DATASET_COLORS[r['dataset_id']] for r in rows])
    cell_colors = np.array([CELL_COLORS[r['cell_type']] for r in rows])
    labeled = np.array([r['cell_type'] != 'Unlabeled' for r in rows])
    rates = np.clip([r['firing_rate_hz'] for r in rows], rate_scale['vmin_hz'], rate_scale['vmax_hz'])
    norm = LogNorm(rate_scale['vmin_hz'], rate_scale['vmax_hz'], clip=True)
    titles = {'dataset': 'Dataset', 'firing_rate': 'Firing rate', 'cell_type': 'Cell type'}
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11})
    paths = []
    for colorway, title in titles.items():
        width = 5*ncols + (2.4 if across_epochs else 0)
        fig, axes = plt.subplots(nrows, ncols, figsize=(width, 4.4*nrows+1.5), squeeze=False)
        fig.subplots_adjust(left=.145 if across_epochs else .06, right=.985,
                            bottom=.045, top=.86, wspace=.12, hspace=.18)
        fig.suptitle(f'Pretrained embeddings · {title}', fontsize=24, y=.98)
        for ax in axes.flat:
            ax.set_axis_off()
        for index, key in enumerate(slots):
            ax = axes.flat[index]
            if key not in coordinates:
                continue
            variant, epoch = key
            ax.set_axis_on()
            xy = coordinates[key]
            common = dict(linewidths=0, rasterized=True)
            if colorway == 'dataset':
                ax.scatter(*xy[order].T, c=dataset_colors[order], s=.65, alpha=.65, **common)
            elif colorway == 'firing_rate':
                ax.scatter(*xy[order].T, c=rates[order], norm=norm, cmap='viridis', s=.65, alpha=.8, **common)
            else:
                ax.scatter(*xy[~labeled].T, color=CELL_COLORS['Unlabeled'], s=.65, alpha=.24, **common)
                selected = order[labeled[order]]
                ax.scatter(*xy[selected].T, c=cell_colors[selected], s=7, alpha=.9, **common)
            name = TITLES[VARIANTS.index(variant)]
            if not across_epochs or index < ncols:
                ax.set_title(f'Epoch {epoch}' if across_epochs else f'{name} · E{epoch}', fontsize=15, pad=9)
            low, high = xy.min(axis=0), xy.max(axis=0)
            padding = np.maximum(high - low, 1) * .04
            ax.set(xlim=(low[0]-padding[0], high[0]+padding[0]),
                   ylim=(low[1]-padding[1], high[1]+padding[1]), xticks=[], yticks=[], xlabel='UMAP 1',
                   ylabel='UMAP 2')
            ax.set_aspect('equal', adjustable='box')
            for spine in ax.spines.values():
                spine.set_color('#d9dde4')
        if across_epochs:
            for row_index, variant in enumerate(variants):
                position = axes[row_index, 0].get_position()
                fig.text(.025, position.y0 + position.height / 2,
                         TITLES[VARIANTS.index(variant)], ha='left', va='center',
                         fontsize=22, fontweight='bold', color='#253047')
        if colorway == 'firing_rate':
            bar_axis = fig.add_axes([.35, .915, .30, .012])
            low, high = rate_scale['vmin_hz'], rate_scale['vmax_hz']
            ticks = [low, *[v for v in (.1, .2, .5, 1, 2, 5, 10, 20, 50) if low*1.15 < v < high/1.15], high]
            bar = fig.colorbar(ScalarMappable(norm=norm, cmap='viridis'), cax=bar_axis,
                               orientation='horizontal', extend='both', ticks=ticks)
            bar.ax.set_xticklabels([f'{v:.2g}' for v in ticks])
            bar.ax.minorticks_off()
            bar.ax.set_title('Firing rate (Hz) · log scale · 5th–95th percentile', fontsize=12, pad=8)
        else:
            field = 'dataset_id' if colorway == 'dataset' else 'cell_type'
            counts = Counter(r[field] for r in rows)
            palette = DATASET_COLORS if colorway == 'dataset' else CELL_COLORS
            names = DATASET_LABELS if colorway == 'dataset' else {
                'Sst': 'SST', 'Vip': 'VIP', 'Pvalb': 'PVALB', 'Unlabeled': 'Unlabeled / unavailable'}
            handles = [Line2D([], [], marker='o', linestyle='none', markersize=8, color=color,
                              label=f'{names[key]} ({counts[key]:,})') for key, color in palette.items()]
            fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .94),
                       ncols=len(handles), frameon=False, fontsize=12)
        path = output / f'umap_by_{colorway}.png'
        fig.savefig(path, dpi=220, facecolor='white')
        plt.close(fig)
        print(f'Saved {path}', flush=True)
        paths.append(str(path.resolve()))
    return paths
