"""Render the 3 x 3 population-coupling comparison from transfer.csv."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


COLORS = {'VC': '#ca7364', 'VB': '#4281ac', 'IBL': '#9474c3'}
INK, EDGE, GRID = '#223648', '#46596a', '#d6dfe5'


def render(folder, baselines=None, output=None):
    with (folder / 'transfer.csv').open(newline='') as stream:
        rows = {(r['target'], r['source']): r for r in csv.DictReader(stream)}
    plt.rcParams.update({'font.family': ['Segoe UI', 'DejaVu Sans'] if
                         any(f.name == 'Segoe UI' for f in matplotlib.font_manager.fontManager.ttflist)
                         else ['DejaVu Sans'], 'font.size': 11, 'text.color': INK,
                         'axes.labelcolor': INK, 'axes.edgecolor': EDGE, 'axes.linewidth': .85,
                         'xtick.color': INK, 'ytick.color': INK, 'axes.spines.right': False,
                         'axes.spines.top': False, 'pdf.fonttype': 42})
    show_null = baselines is not None
    fig, axes = plt.subplots(1, 3, figsize=(9, 4.35 if show_null else 3.85), sharey=True)
    fig.subplots_adjust(left=.087, right=.992, top=.80 if show_null else .83,
                        bottom=.235 if show_null else .25, wspace=.29)
    if show_null:
        fig.legend(handles=[
            Line2D([], [], marker='D', linestyle='none', color=INK, markerfacecolor='white',
                   markersize=6.5, label='Mean shuffled')],
            frameon=False, loc='upper center', bbox_to_anchor=(.54, 1.0),
            handlelength=1.3, handletextpad=.5, fontsize=11)
    low = min(0, min(float(r['low']) for r in rows.values()))
    high = max(0, max(float(r['high']) for r in rows.values()))
    if show_null:
        low = min(low, min(r['same_probe_mean'] for r in baselines.values()))
        high = max(high, max(r['same_probe_mean'] for r in baselines.values()))
    step = .2 if high - low > .7 else .1
    upper = np.ceil((high + .14 * (high - low)) / (step / 2)) * (step / 2)
    if upper > 1 and high < .90:
        upper = 1.
    for ax, target in zip(axes, COLORS):
        bars = [rows[target, source] for source in COLORS]
        y, lo, hi = [np.array([float(r[k]) for r in bars]) for k in ('rho', 'low', 'high')]
        ax.set_axisbelow(True)
        ax.grid(axis='y', color=GRID, linewidth=.7)
        ax.bar(range(3), y, color=list(COLORS.values()), width=.72)
        ax.errorbar(range(3), y, yerr=[y - lo, hi - y], fmt='none', color=INK,
                    capsize=4, capthick=1.1, elinewidth=1.1)
        for i, value in enumerate(y):
            ax.annotate(f'{value:.3f}', (i, hi[i]), xytext=(0, 4), textcoords='offset points',
                        ha='center', va='bottom', fontsize=10,
                        bbox=dict(facecolor='white', edgecolor='none', pad=.6))
        ax.set_title(f"Held-out {target} ({bars[0]['mice']} mice)", pad=10, fontsize=12)
        ax.set_xticks(range(3), list(COLORS))
        ax.set_xlim(-.59, 2.59)
        ax.set_yticks(np.arange(np.floor(low / step) * step, upper + .001, step))
        ax.set_ylim(np.floor(low / step) * step, upper)
        ax.tick_params(direction='out', length=3, width=.8, color=EDGE)
        if show_null:
            # Keep diamonds near zero fully visible over the axis.
            ax.tick_params(axis='x', pad=6)
            shuffled = np.array([baselines[target, s]['same_probe_mean'] for s in COLORS])
            # Shift the diamond sideways within its bar if it would hide a CI cap.
            x = np.arange(3) + .22 * (shuffled + .04 * np.ptp(ax.get_ylim()) > lo)
            ax.scatter(x, shuffled,
                       marker='D', s=42, facecolor='white', edgecolor=INK, linewidth=1.2,
                       zorder=4, clip_on=False)
        if low < 0:
            ax.axhline(0, color=EDGE, lw=.85)
    axes[0].set_ylabel('Within-mouse Spearman ρ', labelpad=7)
    fig.text(.54, .087 if show_null else .101, 'Probe training dataset', ha='center', fontsize=11.5)
    caption = 'Mean and 95% bootstrap CI across held-out mice'
    if show_null:
        caption = 'Bars show the mean and 95% bootstrap CI across held-out mice'
        if (folder / 'areas.csv').is_file():
            with (folder / 'areas.csv').open(newline='') as stream:
                ibl = {r['area'] for r in csv.DictReader(stream) if r['dataset'] == 'IBL'}
            cohort = '6 visual areas in VC and VB, 10 broad regions in IBL' if 'Isocortex' in ibl else 'Visual-area neurons'
            caption = cohort + '   ·   Mean and 95% bootstrap CI across held-out mice'
    fig.text(.54, .026, caption,
             ha='center', color=EDGE, fontsize=10)
    stem = 'population-coupling-baselines' if show_null else 'population-coupling-transfer'
    for ext in ('png', 'pdf'):
        fig.savefig((output or folder) / f'{stem}.{ext}', dpi=240, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    render(p.parse_args().folder)
