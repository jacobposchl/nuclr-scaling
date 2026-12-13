"""Create separate slide figures for retaining early tuned cell-type decoders."""

import argparse
from pathlib import Path

import pandas as pd

from src.artifacts.tuned_cell_retention import render_retention_slides


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metrics', type=Path,
                        default=Path('results/vb_pretrain_10m_tuned_cell_retention/metrics.csv'))
    parser.add_argument('--output', type=Path, default=Path('results/plots'))
    args = parser.parse_args()
    render_retention_slides(pd.read_csv(args.metrics), args.output)
    for variant in ('tuned_threshold', 'tuned_default'):
        print((args.output / f'vb_cell_retention_{variant}.png').resolve())


if __name__ == '__main__':
    main()
