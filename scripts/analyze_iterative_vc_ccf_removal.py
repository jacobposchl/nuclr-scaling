"""Measure repeated CCF-probe removal until a target fraction of variance is removed."""

import argparse
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/analyses/vc_iterative_ccf_removal.json'))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['MPLBACKEND'] = 'Agg'
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.artifacts.iterative_ccf_removal import analyze_iterative_ccf_removal

    config = json.loads(args.config.read_text())
    if args.output is not None:
        config['output'] = str(args.output)
    analyze_iterative_ccf_removal(config)


if __name__ == '__main__':
    main()
