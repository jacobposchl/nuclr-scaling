"""Separate regularization and threshold tuning on the existing VIS cohorts."""

import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='14a6a53eb5156d34f4388663a1745a67b20f22aca3fe6bc3244816655a8b9309',
                        help='Verified Allen VIS replication analysis ID')
    parser.add_argument('--store', type=Path, default=Path('artifacts'))
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.workers <= len(os.sched_getaffinity(0)):
        parser.error('Workers must fit within available CPUs')
    for variable in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
        os.environ[variable] = '1'
    os.environ['WANDB_MODE'] = 'offline'
    from src.artifacts.allen_vis_tuning_ablation import run
    print('VERIFIED RESULT', run(args.store, args.source, args.workers), flush=True)


if __name__ == '__main__':
    main()
