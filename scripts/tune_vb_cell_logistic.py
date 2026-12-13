"""Tune cell-type logistic readouts using pretraining-animal validation only."""

import argparse
import json
from pathlib import Path

from src.artifacts.cell_logistic_tuning import analyze


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    args = parser.parse_args()
    analyze(json.loads(args.config.read_text()))


if __name__ == '__main__':
    main()
