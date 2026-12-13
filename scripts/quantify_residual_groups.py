"""Quantify animal/session mean offsets in the plotted scaled residuals."""
import argparse
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('results/vb_scaled_residuals_e10/visualizations'))
    parser.add_argument('--output', type=Path, default=Path('results/vb_scaled_residuals_e10/group_variance'))
    args = parser.parse_args()
    for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[name] = '1'
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.artifacts.residual_group_variance import analyze_group_variance
    analyze_group_variance(args.source, args.output)


if __name__ == '__main__':
    main()
