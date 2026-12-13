"""Descriptive PCA and UMAP of cross-encoder regression residuals."""

import csv
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

from .encoder_residual_probes import ridge_path, select_mapping_penalty
from .encoder_similarity import DATASET_LABELS, matched_embeddings
from .store import ArtifactStore, implementation_stamp, write_json


def plot_residual_groups(output):
    """Recolor saved projections without refitting the mapping, PCA, or UMAP."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap

    output = Path(output)
    keys = []
    for dataset in ('vb', 'ibl'):
        with (output / f'{dataset}_coordinates.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        fig, axes = plt.subplots(2, 2, figsize=(13, 11), layout='constrained')
        order = np.random.default_rng(42).permutation(len(rows))
        for column, group in enumerate(('animal', 'session')):
            categories = sorted({r[group] for r in rows})
            index = {label: i for i, label in enumerate(categories)}
            codes = np.array([index[r[group]] for r in rows])
            colors = plt.get_cmap('hsv')(np.linspace(0, 1, len(categories), endpoint=False))
            colors = colors[np.random.default_rng(42).permutation(len(categories))]
            cmap = ListedColormap(colors)
            norm = BoundaryNorm(np.arange(len(categories) + 1) - .5, len(categories))
            keys.extend(dict(dataset=dataset.upper(), group=group, category=i + 1, identifier=label,
                             neurons=int(np.sum(codes == i))) for i, label in enumerate(categories))
            for row_index, (method, fields) in enumerate((('PCA', ('pc1', 'pc2')), ('UMAP', ('umap1', 'umap2')))):
                ax = axes[row_index, column]
                xy = np.array([[float(r[field]) for field in fields] for r in rows])
                artist = ax.scatter(*xy[order].T, c=codes[order], cmap=cmap, norm=norm,
                                    s=4, alpha=.75, linewidths=0)
                ax.set(title=f'{method} · {len(categories)} {group}s',
                       xlabel='PC1' if method == 'PCA' else 'UMAP 1',
                       ylabel='PC2' if method == 'PCA' else 'UMAP 2')
                ticks = np.unique(np.linspace(0, len(categories) - 1, 8).astype(int))
                bar = fig.colorbar(artist, ax=ax, ticks=ticks, shrink=.8,
                                   label=f'{group.capitalize()} category')
                bar.ax.set_yticklabels(ticks + 1)
                ax.spines[['top', 'right']].set_visible(False)
        fig.suptitle(f'{dataset.upper()} visual cortex · Scaled residual · Animal and session', fontsize=17)
        fig.savefig(output / f'{dataset}_residual_animal_session.png', dpi=180, facecolor='white')
        plt.close(fig)
    with (output / 'animal_session_color_key.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(keys[0]))
        writer.writeheader()
        writer.writerows(keys)


def plot_residual_coordinates(path, name, rows, coordinates, explained):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.lines import Line2D

    areas = np.array([r['area'] for r in rows])
    rates = np.array([r['firing_rate_hz'] for r in rows])
    cells = np.array([r.get('cell_type', '') for r in rows])
    columns = ['Brain region', 'Firing rate'] + (['Cell type'] if name == 'VB' else [])
    fig, axes = plt.subplots(2, len(columns), figsize=(5.5 * len(columns), 10), layout='constrained')
    order = np.random.default_rng(42).permutation(len(rows))
    palette = dict(zip(np.unique(areas), plt.get_cmap('tab20').colors))
    for row_axes, (method, xy) in zip(axes, coordinates.items()):
        for ax, colorway in zip(row_axes, columns):
            if colorway == 'Brain region':
                ax.scatter(*xy[order].T, c=[palette[a] for a in areas[order]], s=3, alpha=.65, linewidths=0)
                handles = [Line2D([], [], marker='o', linestyle='', color=color, label=area)
                           for area, color in palette.items()]
                ax.legend(handles=handles, fontsize=8, ncol=3, loc='upper right')
            elif colorway == 'Firing rate':
                artist = ax.scatter(*xy[order].T, c=rates[order], cmap='viridis',
                    norm=LogNorm(vmin=float(rates.min()), vmax=float(rates.max())),
                    s=3, alpha=.7, linewidths=0)
                fig.colorbar(artist, ax=ax, label='Firing rate (Hz, log scale)', shrink=.8)
            else:
                ax.scatter(*xy.T, color='#cccccc', s=2, alpha=.2, linewidths=0)
                for label, color in [('Sst', '#e66101'), ('Vip', '#5e3c99')]:
                    chosen = cells == label
                    ax.scatter(*xy[chosen].T, color=color, s=12, alpha=.85, linewidths=0,
                               label=f'{label} (n={chosen.sum()})')
                ax.legend(fontsize=9)
            labels = ([f'PC{i + 1} ({100 * explained[i]:.1f}%)' for i in range(2)]
                      if method == 'PCA' else ['UMAP 1', 'UMAP 2'])
            ax.set(title=f'{method} · {colorway}', xlabel=labels[0], ylabel=labels[1])
            ax.spines[['top', 'right']].set_visible(False)
        for ax in row_axes[1:]:
            ax.set_xlim(row_axes[0].get_xlim())
            ax.set_ylim(row_axes[0].get_ylim())
    fig.suptitle(f'{name} visual cortex · 10M scaled E10 residual after predicting from VB-only E10', fontsize=16)
    fig.savefig(path, dpi=180, facecolor='white')
    plt.close(fig)


def visualize_encoder_residuals(config, output, neighbors=30, min_dist=.1, seed=42):
    from umap import UMAP

    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    store = ArtifactStore(config['store'])
    summaries, spectrum = [], []
    for dataset in config['datasets']:
        name = DATASET_LABELS[dataset]
        print(f'{name}: loading matched visual-cortex neurons', flush=True)
        (x, y), rows, identity = matched_embeddings(store, config['collections'], dataset_id=dataset)
        groups = np.array([r['subject_uid'] for r in rows])
        penalty = select_mapping_penalty(x, y, groups, config['penalties'])
        residual = y - ridge_path(x, y, x, [penalty])[0]
        pca = PCA(svd_solver='full').fit(residual)
        pc = pca.transform(residual)[:, :2]
        print(f'{name}: UMAP on {len(rows):,} full-dimensional residuals', flush=True)
        umap = UMAP(n_neighbors=neighbors, min_dist=min_dist, n_components=2,
                    metric='euclidean', random_state=seed, n_jobs=1).fit_transform(residual)
        if not np.isfinite(pc).all() or not np.isfinite(umap).all():
            raise ValueError('Nonfinite projection coordinates')
        cumulative = np.cumsum(pca.explained_variance_ratio_)
        summaries.append(dict(dataset=name, neurons=len(rows), animals=len(np.unique(groups)), identity=identity,
            penalty=penalty, residual_variance_fraction=float(np.var(residual, axis=0).sum() / np.var(y, axis=0).sum()),
            pc1_fraction=float(pca.explained_variance_ratio_[0]), pc2_fraction=float(pca.explained_variance_ratio_[1]),
            pcs_for_90_percent=int(np.searchsorted(cumulative, .9) + 1)))
        spectrum.extend(dict(dataset=name, component=i + 1, fraction=float(v), cumulative_fraction=float(cumulative[i]))
                        for i, v in enumerate(pca.explained_variance_ratio_))
        with (output / f'{name.lower()}_coordinates.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['unit_uid', 'animal', 'session', 'area', 'cell_type',
                                                        'firing_rate_hz', 'pc1', 'pc2', 'umap1', 'umap2'])
            writer.writeheader()
            for i, r in enumerate(rows):
                writer.writerow(dict(unit_uid=r['unit_uid'], animal=r['subject_uid'], session=r['session_uid'],
                    area=r['area'], cell_type=r.get('cell_type', ''), firing_rate_hz=r['firing_rate_hz'],
                    pc1=pc[i, 0], pc2=pc[i, 1], umap1=umap[i, 0], umap2=umap[i, 1]))
        plot_residual_coordinates(output / f'{name.lower()}_residual_pca_umap.png', name, rows,
                                  {'PCA': pc, 'UMAP': umap}, pca.explained_variance_ratio_)
        print(summaries[-1], flush=True)
    with (output / 'pca_spectrum.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(spectrum[0]))
        writer.writeheader()
        writer.writerows(spectrum)
    write_json(output / 'summary.json', dict(source_config=config, populations=summaries,
        implementation=implementation_stamp(), umap=dict(n_neighbors=neighbors, min_dist=min_dist,
            metric='euclidean', random_state=seed, n_jobs=1),
        method='Separate affine ridge mapping per dataset, penalty selected by 3-fold animal CV then refitted on all neurons. Residual = scaled - predicted scaled. PCA centers residuals; UMAP uses all 256 residual features without normalization, whitening or PCA preprocessing.',
        interpretation='Descriptive full-cohort fits, not held-out residuals or validation. Coordinates shared across colorings within each dataset; coordinates across datasets are independently fitted. No labels enter either projection.'))
