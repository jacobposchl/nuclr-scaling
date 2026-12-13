"""The six requested PNG figures from saved replication tables."""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


BLUE, RED, GREEN = '#2468b4', '#d43c39', '#27854a'
CLASS_COLORS = {'Sst': '#2878b5', 'Vip': '#8064a2', 'Pvalb': '#d88828'}
DISPLAY = {'Sst': 'SST', 'Vip': 'VIP', 'Pvalb': 'PV'}
METHODS = [('default', 'Default logistic', RED), ('tuned', 'Tuned logistic', BLUE),
           ('lda', 'Shrinkage LDA', GREEN)]


def epochs_axis(ax):
    ax.set_xlabel('Pretraining epoch')
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    ax.grid(axis='y', alpha=.15)


def curve(ax, rows, metric, color, label, interval=False, **kwargs):
    rows = rows.sort_values('epoch')
    ax.plot(rows.epoch, 100 * rows[metric], color=color, label=label, lw=1.8,
            marker='o', markersize=2.5, **kwargs)
    if interval:
        ax.fill_between(rows.epoch, 100 * rows.ci_low, 100 * rows.ci_high, color=color, alpha=.12)


def save(fig, output, name):
    fig.savefig(output / name, dpi=190, facecolor='white')
    plt.close(fig)


def readout_comparison(per_class, output):
    """Compare the four logistic tuning procedures with the existing LDA probe."""
    methods = [
        ('default', 'Default logistic (C=1)', RED, '-'),
        ('threshold_only', 'Threshold tuning (C=1)', '#d88a16', '--'),
        ('regularization_only', 'Regularization tuning', '#8064a2', '-.'),
        ('joint', 'Regularization + threshold tuning', BLUE, '-'),
        ('lda', 'Shrinkage LDA', GREEN, ':'),
    ]
    plt.rcParams.update({'font.size': 10, 'axes.titlesize': 12,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), layout='constrained')
    for col, short in enumerate(['VB', 'VC']):
        for row, cell in enumerate(['Sst', 'Vip', 'Pvalb']):
            ax = axes[row, col]
            if short == 'VB' and cell == 'Pvalb':
                ax.set_axis_off()
                continue
            for method, label, color, style in methods:
                values = per_class.query('dataset == @short and cell_type == @cell and method == @method')
                curve(ax, values, 'f1', color, label, linestyle=style)
            ax.set(title=f'{short} · {DISPLAY[cell]}', ylabel='Per-class F1 (%)', ylim=(0, 102))
            epochs_axis(ax)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    axes[2, 0].legend(handles, labels, loc='upper left', bbox_to_anchor=(.07, .92),
                      frameon=False, fontsize=12, handlelength=3, labelspacing=1.0)
    fig.suptitle('Cell-type decoding: readout comparison', fontsize=15)
    save(fig, output, 'cell_type_readout_comparison.png')


def render(folder):
    folder = Path(folder)
    output = folder / 'figures'
    output.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size': 10, 'axes.titlesize': 12,
                         'axes.spines.top': False, 'axes.spines.right': False})
    metrics = pd.read_csv(folder / 'metrics.csv')
    per_class = pd.read_csv(folder / 'per_class.csv')
    coverage = pd.read_csv(folder / 'coverage.csv')
    similarity = pd.read_csv(folder / 'direction_similarity.csv')
    removal = pd.read_csv(folder / 'direction_removal.csv')
    within = pd.read_csv(folder / 'geometry.csv')
    matched = pd.read_csv(folder / 'geometry_matched.csv')
    between = pd.read_csv(folder / 'geometry_separation.csv')

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), layout='constrained')
    for col, short in enumerate(['VB', 'VC']):
        for row, task in enumerate(['cell_type', 'visual_region']):
            ax = axes[row, col]
            line = metrics.query('dataset == @short and task == @task and method == "default"')
            classes = coverage.query('dataset == @short and task == @task and split == "eval"')
            curve(ax, line, 'balanced_accuracy', BLUE, 'Refitted logistic', interval=True)
            ax.axhline(100 / len(classes), ls=':', color='.55', label='Chance')
            ax.set(title=f'{short} · {"Cell type" if row == 0 else "Region"}',
                   ylabel='Balanced accuracy (%)', ylim=(0, 102))
            epochs_axis(ax)
    axes[0, 0].legend(frameon=False)
    fig.suptitle('Decoding in six shared visual regions', fontsize=15)
    save(fig, output, '01_decoding_across_epochs.png')

    fig, axes = plt.subplots(3, 2, figsize=(12, 10), layout='constrained')
    for col, short in enumerate(['VB', 'VC']):
        for row, cell in enumerate(['Sst', 'Vip', 'Pvalb']):
            ax = axes[row, col]
            if short == 'VB' and cell == 'Pvalb':
                ax.set_visible(False)
                continue
            for method, label, color in METHODS:
                line = per_class.query('dataset == @short and cell_type == @cell and task == "cell_type" and method == @method')
                curve(ax, line, 'f1', color, label)
            ax.set(title=f'{short} · {DISPLAY[cell]}', ylabel='Per-class F1 (%)', ylim=(0, 102))
            epochs_axis(ax)
    axes[0, 0].legend(frameon=False, fontsize=9)
    fig.suptitle('Cell-type decoding: readout comparison', fontsize=15)
    save(fig, output, '02_per_class_f1_readouts.png')

    fig, axes = plt.subplots(2, 2, figsize=(12, 10), layout='constrained',
                              gridspec_kw={'height_ratios': [1, 1.25]})
    for col, short in enumerate(['VB', 'VC']):
        ax = axes[0, col]
        for name, label, color in [('default', 'Refitted', RED), ('E5_fixed', 'E5 fixed', BLUE)]:
            line = metrics.query('dataset == @short and task == "cell_type" and method == @name')
            curve(ax, line, 'balanced_accuracy', color, label, interval=True)
        ax.axhline(50 if short == 'VB' else 100 / 3, ls=':', color='.55')
        ax.set(title=short, ylabel='Balanced accuracy (%)', ylim=(0, 102))
        ax.legend(frameon=False)
        epochs_axis(ax)
        matrix = similarity.query('dataset == @short').pivot(index='epoch_a', columns='epoch_b', values='cosine')
        ax = axes[1, col]
        im = ax.imshow(matrix, cmap='coolwarm', vmin=-1, vmax=1, origin='lower')
        ticks = np.linspace(0, len(matrix) - 1, min(7, len(matrix)), dtype=int)
        ax.set(xticks=ticks, yticks=ticks, xticklabels=matrix.index[ticks], yticklabels=matrix.index[ticks],
               xlabel='Decoder fitting epoch', ylabel='Decoder fitting epoch', title='Refitted decoder direction similarity')
    fig.colorbar(im, ax=axes[1, :], label='Mean signed cosine across class pairs', shrink=.8)
    fig.suptitle('Cell-type information retention and readout directions', fontsize=15)
    save(fig, output, '03_fixed_vs_refitted_readouts.png')

    for short in ['VB', 'VC']:
        fig, axes = plt.subplots(2, 3, figsize=(16, 8))
        fig.subplots_adjust(left=.065, right=.985, bottom=.085, top=.86, wspace=.34, hspace=.44)
        for row, split in enumerate(['pretrain', 'eval']):
            frame = within.query('dataset == @short and split == @split')
            for cell, group in frame.groupby('cell_type', sort=False):
                group = group.sort_values('epoch')
                color = CLASS_COLORS[cell]
                axes[row, 0].plot(group.epoch, group.total_variance / group.total_variance.iloc[0],
                                  color=color, label=DISPLAY[cell], lw=1.8)
                axes[row, 1].plot(group.epoch, group.participation_ratio, color=color,
                                  label=f'{DISPLAY[cell]} · all neurons', lw=1.8)
                samples = matched.query('dataset == @short and split == @split and cell_type == @cell')
                if len(samples):
                    stats = samples.groupby('epoch').participation_ratio.quantile([.025, .5, .975]).unstack()
                    axes[row, 1].plot(stats.index, stats[.5], '--', color=color, label=f'{DISPLAY[cell]} · matched count')
                    axes[row, 1].fill_between(stats.index, stats[.025], stats[.975], color=color, alpha=.12)
            for pair, group in between.query('dataset == @short and split == @split').groupby('pair', sort=False):
                group = group.sort_values('epoch')
                label = pair
                for a, b in DISPLAY.items():
                    label = label.replace(a, b)
                axes[row, 2].plot(group.epoch, group.normalized_centroid_distance, label=label, lw=1.8)
            prefix = 'Pretraining animals' if split == 'pretrain' else 'Held-out animals'
            for col, (title, ylabel) in enumerate([
                    ('Within-class spread', 'Total variance / E5 variance'),
                    ('Within-class dimensionality', 'Participation ratio'),
                    ('Between-class separation', 'Centroid distance / pooled within-class RMS')]):
                axes[row, col].set(title=f'{prefix}\n{title}', ylabel=ylabel)
                axes[row, col].legend(frameon=False, fontsize=8)
                epochs_axis(axes[row, col])
        fig.suptitle(f'{short}-only encoder · cell-type cloud geometry', fontsize=15)
        save(fig, output, f'04_geometry_{short}.png')

    removal_epochs = {short: sorted(removal.loc[removal.dataset == short, 'epoch'].unique())
                      for short in ['VB', 'VC']}
    nrows = len(removal_epochs['VB'])
    fig, axes = plt.subplots(nrows, 2, figsize=(12, 3.8 * nrows), squeeze=False,
                             layout='constrained', sharex=True)
    for col, short in enumerate(['VB', 'VC']):
        for row, epoch in enumerate(removal_epochs[short]):
            frame = removal.query('dataset == @short and epoch == @epoch').sort_values('directions_removed')
            ax = axes[row, col]
            ax.plot(frame.directions_removed, 100 * frame.balanced_accuracy, '-o', color=BLUE,
                    markersize=3, label='Balanced accuracy')
            ax.axhline(50 if short == 'VB' else 100 / 3, ls=':', color='.55', label='Chance')
            right = ax.twinx()
            right.spines['right'].set_visible(True)
            for split, color, label in [('pretrain', RED, 'Pretrain variance'), ('eval', GREEN, 'Eval variance')]:
                right.plot(frame.directions_removed, 100 * frame[split + '_variance_retained'],
                           ':', lw=2.3, color=color, label=label)
            right.set(ylabel='Variance retained (%)' if col == 1 else '', ylim=(0, 102))
            suffix = ' (final)' if epoch == metrics.loc[metrics.dataset == short, 'epoch'].max() else ''
            ax.set(title=f'{short} · E{epoch}{suffix}',
                   xlabel='Decoder directions removed' if row == nrows - 1 else '',
                   ylabel='Balanced accuracy (%)' if col == 0 else '', ylim=(0, 102))
            ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
            ax.grid(axis='y', alpha=.15)
            handles, labels = ax.get_legend_handles_labels()
            h2, l2 = right.get_legend_handles_labels()
            ax.legend(handles + h2, labels + l2, frameon=False, fontsize=8, loc='lower left')
    fig.suptitle('Sequential direction removal · tuned cell-type probes', fontsize=15)
    save(fig, output, '05_sequential_direction_removal.png')
