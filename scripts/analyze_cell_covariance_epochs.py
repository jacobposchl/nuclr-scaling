"""Measure held-out SST/VIP covariance along readouts and in shared subspaces."""
import argparse
import json
from pathlib import Path
from src.artifacts.cell_covariance_epochs import analyze


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True,type=Path)
    args=parser.parse_args()
    analyze(json.loads(args.config.read_text()))


if __name__=='__main__':
    main()
