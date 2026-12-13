"""Plot covariance magnitude and spectral concentration across pretraining."""

import argparse
from pathlib import Path

from src.artifacts.full_cell_covariance import render_geometry_slide


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path,
                        default=Path('results/vb_pretrain_10m_full_covariance'))
    parser.add_argument('--output', type=Path,
                        default=Path('results/plots/vb_cell_geometry_epochs.png'))
    args = parser.parse_args()
    render_geometry_slide(args.reference, args.output)
    print(args.output.resolve())


if __name__ == '__main__':
    main()
