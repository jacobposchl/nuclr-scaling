"""Render the 3 x 3 population-coupling comparison from transfer.csv."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


COLORS = {'VC': '#ca7364', 'VB': '#4281ac', 'IBL': '#9474c3'}
INK, EDGE, GRID = '#223648', '#46596a', '#d6dfe5'


def render(folder):
    with (folder / 'transfer.csv').open(newline='') as stream:
        rows = {(r['target'], r['source']): r for r in csv.DictReader(stream)}
    plt.rcParams.update({'font.family': ['Segoe UI', 'DejaVu Sans'] if
                         any(f.name == 'Segoe UI' for f in matplotlib.font_manager.fontManager.ttflist)
                         else ['DejaVu Sans'], 'font.size': 11, 'text.color': INK,
                         'axes.labelcolor': INK, 'axes.edgecolor': EDGE, 'axes.linewidth': .85,
                         'xtick.color': INK, 'ytick.color': INK, 'axes.spines.right': False,
                         'axes.spines.top': False, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.85), sharey=True)
    fig.subplots_adjust(left=.087, right=.992, top=.83, bottom=.25, wspace=.29)
    low = min(0, min(float(r['low']) for r in rows.values()))
    high = max(0, max(float(r['high']) for r in rows.values()))
    step = .2 if high - low > .7 else .1
    upper = np.ceil((high + .14 * (high - low)) / (step / 2)) * (step / 2)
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
        if low < 0:
            ax.axhline(0, color=EDGE, lw=.85)
    axes[0].set_ylabel('Within-mouse Spearman ρ', labelpad=7)
    fig.text(.54, .101, 'Probe training dataset', ha='center', fontsize=11.5)
    fig.text(.54, .026, 'Mean and 95% bootstrap CI across held-out mice',
             ha='center', color=EDGE, fontsize=10)
    for ext in ('png', 'pdf'):
        fig.savefig(folder / f'population-coupling-transfer.{ext}', dpi=240, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    render(p.parse_args().folder)
