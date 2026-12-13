"""Combine the verified tuning ablation and LDA results in one readout figure."""

import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='77b1ab23ed2ef5424a099c1942a50ac644859209fbec999b363100d7af2b30a9',
                        help='Verified regularization/threshold ablation analysis ID')
    parser.add_argument('--store', type=Path, default=Path('artifacts'))
    args = parser.parse_args()
    os.environ['WANDB_MODE'] = 'offline'
    from src.artifacts.allen_vis_tuning_ablation import publish_readout_comparison
    print('VERIFIED FIGURE', publish_readout_comparison(args.store, args.source), flush=True)


if __name__ == '__main__':
    main()
