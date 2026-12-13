"""Figures for directional geometry and calibrated readout transport."""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


METHODS = [('frozen', 'E5 fully frozen', '#ce7721', '-'),
           ('recalibrated', 'E5 weights, retuned thresholds', '#368451', '--'),
           ('refitted', 'Fully refitted + tuned', '#2868b2', '-')]
AXES = [('fixed', 'E5 tuned decoder', '#ce7721'),
        ('refitted', 'Current tuned decoder', '#2868b2'),
        ('centroid', 'Current pretrain centroid difference', '#9255a0')]
LABELS = {'Sst': 'SST', 'Vip': 'VIP', 'Pvalb': 'PV'}
CLASS_COLORS = {'Sst': '#ba4e51', 'Vip': '#9855ad', 'Pvalb': '#398f8b'}


def save(fig, output, name):
    fig.savefig(output / name, dpi=180, facecolor='white')
    plt.close(fig)


def epoch_axis(ax):
    ax.set_xlabel('Pretraining epoch')
    ax.grid(axis='y', alpha=.16)


def pair_label(pair):
    return '–'.join(LABELS[c] for c in pair.split('–'))


def readouts(folder, output):
    metrics = pd.read_csv(folder / 'metrics.csv')
    per_class = pd.read_csv(folder / 'per_class.csv')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), layout='constrained')
    for ax, dataset in zip(axes, ['VB', 'VC']):
        for method, label, color, style in METHODS:
            rows = metrics.query('dataset == @dataset and method == @method').sort_values('epoch')
            ax.plot(rows.epoch, 100 * rows.balanced_accuracy, label=label, color=color,
                    ls=style, lw=2, marker='o', markersize=3)
        ax.axhline(50 if dataset == 'VB' else 100 / 3, color='.55', ls=':', lw=1)
        ax.set(title=f'{dataset} · held-out animals', ylabel='Balanced accuracy (%)', ylim=(20, 102))
        epoch_axis(ax)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside upper center', ncol=3, frameon=False)
    save(fig, output, '01_readout_transport.png')

    fig, axes = plt.subplots(3, 2, figsize=(12, 10), layout='constrained')
    for column, dataset in enumerate(['VB', 'VC']):
        for row, cell in enumerate(['Sst', 'Vip', 'Pvalb']):
            ax = axes[row, column]
            if dataset == 'VB' and cell == 'Pvalb':
                ax.set_visible(False)
                continue
            for method, label, color, style in METHODS:
                values = per_class.query('dataset == @dataset and cell_type == @cell and method == @method').sort_values('epoch')
                ax.plot(values.epoch, 100 * values.f1, label=label, color=color, ls=style,
                        lw=1.8, marker='o', markersize=2.5)
            ax.set(title=f'{dataset} · {LABELS[cell]}', ylabel='Held-out per-class F1 (%)', ylim=(0, 102))
            epoch_axis(ax)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='outside upper center', ncol=3, frameon=False)
    save(fig, output, '02_readout_transport_per_class.png')


def directional_geometry(folder, output):
    geometry = pd.read_csv(folder / 'directional_geometry.csv')
    columns = [('gap', 'Signed centroid gap'), ('pooled_sd', 'Pooled within-class SD'),
               ('standardized_gap', 'Gap / pooled SD')]
    for (dataset, split), group in geometry.groupby(['dataset', 'split']):
        pairs = list(group.pair.unique())
        fig, axes = plt.subplots(len(pairs), 3, figsize=(14, 3.5 * len(pairs) + .6),
                                 squeeze=False, layout='constrained')
        for row, pair in enumerate(pairs):
            for col, (metric, label) in enumerate(columns):
                ax = axes[row, col]
                for name, display, color in AXES:
                    values = group.query('pair == @pair and axis == @name').sort_values('epoch')
                    ax.plot(values.epoch, values[metric], label=display, color=color, lw=1.8)
                ax.set(title=pair_label(pair), ylabel=label)
                if metric != 'pooled_sd':
                    ax.axhline(0, color='.6', lw=.7)
                epoch_axis(ax)
        title = 'held-out animals' if split == 'eval' else 'pretrain animals'
        fig.suptitle(f'{dataset} · {title}', fontsize=14)
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='outside upper center',
                   ncol=3, frameon=False, bbox_to_anchor=(.5, 1.065))
        save(fig, output, f'03_directional_geometry_{dataset}_{split}.png')


def variance(folder, output):
    frame = pd.read_csv(folder / 'variance.csv').query('pair == "all"')
    columns = [('parallel_variance', 'Variance in decoder span'),
               ('perpendicular_variance', 'Variance perpendicular to span'),
               ('parallel_fraction', 'Within-class variance in span (%)')]
    for (dataset, split), group in frame.groupby(['dataset', 'split']):
        cells = [c for c in ['Sst', 'Vip', 'Pvalb'] if c in set(group.cell_type)]
        fig, axes = plt.subplots(len(cells), 3, figsize=(14, 3 * len(cells) + .7),
                                 squeeze=False, layout='constrained')
        for row, cell in enumerate(cells):
            for col, (metric, label) in enumerate(columns):
                ax = axes[row, col]
                for name, display, color in AXES[:2]:
                    values = group.query('cell_type == @cell and axis == @name').sort_values('epoch')
                    multiplier = 100 if metric == 'parallel_fraction' else 1
                    ax.plot(values.epoch, multiplier * values[metric], label=display, color=color, lw=1.8)
                ax.set(title=LABELS[cell], ylabel=label)
                if metric == 'parallel_fraction':
                    ax.set_ylim(bottom=0)
                else:
                    ax.set_yscale('log')
                epoch_axis(ax)
        title = 'held-out animals' if split == 'eval' else 'pretrain animals'
        rank = int(group['rank'].max())
        fig.suptitle(f'{dataset} · {title} · {rank}D decoder contrast span', fontsize=14)
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='outside upper center',
                   ncol=2, frameon=False, bbox_to_anchor=(.5, 1.05))
        save(fig, output, f'04_variance_decomposition_{dataset}_{split}.png')


def distributions(folder, output):
    points = pd.read_csv(folder / 'projection_samples.csv')
    thresholds = pd.read_csv(folder / 'projection_thresholds.csv')
    for (dataset, split, epoch), group in points.groupby(['dataset', 'split', 'epoch']):
        pairs = list(group.pair.unique())
        animal_counts = [group.query('pair == @pair').animal.nunique() for pair in pairs]
        heights = [max(3, n * .28 + 1.15) for n in animal_counts]
        fig, axes = plt.subplots(len(pairs), 2, figsize=(14, sum(heights) + .8), squeeze=False,
                                 gridspec_kw={'height_ratios': heights}, layout='constrained')
        for row, pair in enumerate(pairs):
            subset = group.query('pair == @pair')
            animals = subset[['cell_type', 'animal']].drop_duplicates().sort_values(['cell_type', 'animal'])
            ticks, ticklabels = [], []
            bounds = thresholds.query('dataset == @dataset and split == @split and epoch == @epoch and pair == @pair')
            all_x = np.r_[subset.projection, bounds.threshold, bounds.recalibrated_threshold.dropna()]
            padding = max(float(np.ptp(all_x)) * .05, .01)
            limits = (all_x.min() - padding, all_x.max() + padding)
            for col, name in enumerate(['fixed', 'refitted']):
                ax = axes[row, col]
                rng = np.random.default_rng(42)
                for lane, animal in enumerate(animals.itertuples(index=False)):
                    values = subset.query('axis == @name and animal == @animal.animal')
                    ax.scatter(values.projection, lane + rng.uniform(-.13, .13, len(values)),
                               c=CLASS_COLORS[animal.cell_type], s=22, alpha=.7, linewidths=.3, edgecolors='white')
                    if col == 0:
                        ticks.append(lane)
                        ticklabels.append(f'{LABELS[animal.cell_type]} · {animal.animal.split("/")[-1]} ({len(values)})')
                    ax.axhline(lane, color='.85', lw=.5, zorder=0)
                boundary = bounds.query('axis == @name').iloc[0]
                ax.axvline(boundary.threshold, color='#ce7721' if name == 'fixed' else '#2868b2', ls='--', lw=1.6)
                if name == 'fixed':
                    ax.axvline(boundary.recalibrated_threshold, color='#368451', ls=':', lw=2)
                ax.set(xlim=limits, ylim=(len(animals) - .35, -.65),
                       xlabel='Projection onto unit direction (fixed E5 origin)',
                       title=f'{pair_label(pair)} · ' + ('E5 direction' if name == 'fixed' else f'E{epoch} direction'))
                ax.set_yticks(ticks)
                ax.set_yticklabels(ticklabels if col == 0 else [], fontsize=8.5)
                if col == 0:
                    ax.set_ylabel('Class · animal ID (neurons)')
        title = 'held-out animals' if split == 'eval' else 'pretrain animals'
        fig.suptitle(f'{dataset} · {title} · E{epoch}', fontsize=14)
        handles = [Line2D([0], [0], color=c, ls=ls, label=label) for c, ls, label in [
            ('#ce7721', '--', 'E5 threshold'), ('#368451', ':', 'Retuned threshold'),
            ('#2868b2', '--', 'Current threshold')]]
        fig.legend(handles=handles, loc='outside upper center', ncol=3, frameon=False,
                   bbox_to_anchor=(.5, 1 + .45 / fig.get_figheight()))
        save(fig, output, f'05_projections_{dataset}_{split}_E{epoch}.png')


def render(folder):
    folder = Path(folder)
    output = folder / 'figures'
    output.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size': 10, 'axes.titlesize': 12, 'axes.spines.top': False,
                         'axes.spines.right': False, 'savefig.bbox': 'tight'})
    readouts(folder, output)
    directional_geometry(folder, output)
    variance(folder, output)
    distributions(folder, output)


def publish_log_summary(store_path, source_id):
    """Publish the compact directional comparison used in the research log."""
    import shutil
    from .store import ArtifactStore, file_digest, write_json

    store = ArtifactStore(store_path)
    store.read('analyses', source_id, verify=True)
    source = store.path('analyses', source_id)
    geometry = pd.read_csv(source / 'directional_geometry.csv')
    selected = geometry[geometry.axis.isin(['fixed', 'refitted'])].copy()
    panels = [('VB', 'Sst–Vip'), ('VC', 'Pvalb–Sst'), ('VC', 'Pvalb–Vip'), ('VC', 'Sst–Vip')]
    for dataset, pair in panels:
        rows = selected.query('dataset == @dataset and pair == @pair')
        counts = rows.groupby(['split', 'axis']).size()
        expected = 23 if dataset == 'VB' else 43
        if len(counts) != 4 or not (counts == expected).all():
            raise ValueError('Incomplete directional comparison')
    paths = [Path(__file__), Path('scripts/plot_allen_vis_directional_summary.py')]
    recipe = dict(operation='allen_vis_directional_log_summary_v1', source=source_id,
                  metric='Signed centroid gap divided by equal-class pooled projected population SD',
                  panels=panels, axes=['fixed', 'refitted'], splits=['pretrain', 'eval'],
                  source_hashes={str(p): file_digest(p) for p in paths})
    with store.build('analyses', recipe, 'Directional separation for the research log',
                     [dict(kind='analyses', id=source_id)]) as (folder, identity):
        if folder is not None:
            write_json(folder / 'recipe.json', recipe)
            selected.sort_values(['dataset', 'pair', 'split', 'axis', 'epoch']).to_csv(
                folder / 'directional_separation.csv', index=False)
            output = folder / 'figures'
            output.mkdir()
            plt.rcParams.update({'font.size': 13, 'axes.titlesize': 14,
                                 'axes.spines.top': False, 'axes.spines.right': False,
                                 'savefig.bbox': 'tight'})
            fig, axes = plt.subplots(4, 2, figsize=(11, 9.5), layout='constrained', sharex='row', sharey='row')
            for row, (dataset, pair) in enumerate(panels):
                row_maximum = selected.query('dataset == @dataset and pair == @pair').standardized_gap.max()
                for col, (split, title) in enumerate([('pretrain', 'Pretrain'), ('eval', 'Held-out')]):
                    ax = axes[row, col]
                    for name, display, color in AXES[:2]:
                        values = selected.query('dataset == @dataset and pair == @pair and split == @split and axis == @name').sort_values('epoch')
                        ax.plot(values.epoch, values.standardized_gap, label=display, color=color, lw=2.2)
                    ax.set(title=f'{dataset} {pair_label(pair)} | {title}', ylim=(0, row_maximum * 1.1))
                    if col == 0:
                        ax.set_ylabel('Gap / pooled SD')
                    epoch_axis(ax)
                    ax.tick_params(axis='x', labelbottom=True)
            fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='outside upper center',
                       ncol=2, frameon=False)
            save(fig, output, 'directional_separation_pretrain_eval.png')
            for path in paths:
                relative = path.relative_to(Path.cwd()) if path.is_absolute() else path
                target = folder / 'sources' / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
    store.read('analyses', identity, verify=True)
    output = store.path('analyses', identity)
    work = store.root / '.working' / 'allen-vis-directional-log-summary'
    work.mkdir(exist_ok=True)
    write_json(work / 'latest.json', dict(artifact_id=identity, path=str(output)))
    return output
