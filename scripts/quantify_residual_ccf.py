"""Measure linear and smooth nonlinear CCF-associated residual variance."""
import argparse
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('results/vb_scaled_residuals_e10/visualizations'))
    parser.add_argument('--output', type=Path, default=Path('results/vb_scaled_residuals_e10/ccf_variance'))
    args = parser.parse_args()
    for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[name] = '1'
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.artifacts.residual_ccf_variance import quantify_ccf_variance
    quantify_ccf_variance(args.source, args.output)


if __name__ == '__main__':
    main()
