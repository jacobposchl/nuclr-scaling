"""Analyze class separation, within-class variability, and epoch readout transport."""

import argparse
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/analyses/wide42m_cell_geometry.json'))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['MPLBACKEND'] = 'Agg'
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.artifacts.epoch_cell_diagnostics import analyze_cell_diagnostics

    config = json.loads(args.config.read_text())
    if args.output is not None:
        config['output'] = str(args.output)
    analyze_cell_diagnostics(config)


if __name__ == '__main__':
    main()
