"""Create a compact directional-separation figure for the research log."""

import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='da166e9d7680f86019b49a25988182a0a810be8482807e73382abdaa732b3762')
    parser.add_argument('--store', type=Path, default=Path('artifacts'))
    args = parser.parse_args()
    os.environ['WANDB_MODE'] = 'offline'
    from src.artifacts.allen_vis_directional_figures import publish_log_summary
    print('VERIFIED FIGURE', publish_log_summary(args.store, args.source), flush=True)


if __name__ == '__main__':
    main()
