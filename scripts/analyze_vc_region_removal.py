"""Evaluate saved VC-only embeddings after removing the brain-region probe subspace.

Run only in an authorized compute environment, never on a login node.
"""

import argparse
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/analyses/vc_region_removal.json'))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['MPLBACKEND'] = 'Agg'
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.artifacts.region_removed_probes import analyze_region_removal

    config = json.loads(args.config.read_text())
    if args.output is not None:
        config['output'] = str(args.output)
    analyze_region_removal(config)


if __name__ == '__main__':
    main()
