"""Create the slide figure comparing refitted cell-type decoders."""

import argparse
from pathlib import Path

import pandas as pd

from src.artifacts.cell_logistic_tuning import render_refit_slide


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metrics', type=Path,
                        default=Path('results/vb_pretrain_10m_cell_logistic_tuning/metrics.csv'))
    parser.add_argument('--output', type=Path,
                        default=Path('results/plots/vb_cell_decoder_comparison.png'))
    args = parser.parse_args()
    render_refit_slide(pd.read_csv(args.metrics), args.output)
    print(args.output.resolve())


if __name__ == '__main__':
    main()
