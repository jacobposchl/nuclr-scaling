"""Run the five VIS-only VB/VC research-log analyses on this workstation."""

import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/analyses/allen_vis_replication.json'))
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--reuse-epochs-from', help='Verified analysis artifact ID whose checkpoint results can be reused')
    args = parser.parse_args()
    if not 1 <= args.workers <= len(os.sched_getaffinity(0)):
        parser.error('Workers must fit within available CPUs')
    for variable in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
        os.environ[variable] = '1'
    # Results stay local; remote synchronization is a separate explicit action.
    os.environ['WANDB_MODE'] = 'offline'
    from src.artifacts.allen_vis_replication import run
    run(json.loads(args.config.read_text()), args.config, args.workers, args.reuse_epochs_from)


if __name__ == '__main__':
    main()
