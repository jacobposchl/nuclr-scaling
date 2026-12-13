"""Compare saved VB-only and VC-only embeddings without running either encoder."""

import argparse
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/analyses/ibl_vb_vc_similarity.json'))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--cohort', choices=('all', 'visual', 'nonvisual_cortex', 'other_cortex', 'subcortical'))
    args = parser.parse_args()
    for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['MPLBACKEND'] = 'Agg'
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.artifacts.encoder_similarity import compare_encoders

    config = json.loads(args.config.read_text())
    if args.output is not None:
        config['output'] = str(args.output)
    if args.cohort is not None:
        config['cohort'] = args.cohort
    compare_encoders(config)


if __name__ == '__main__':
    main()
