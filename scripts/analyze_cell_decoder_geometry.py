"""Relate refitted cell-type directions to cell and region geometry."""

import argparse
from pathlib import Path

from src.artifacts.cell_decoder_geometry import analyze


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--region-reference', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    analyze(args.reference, args.region_reference, args.output)


if __name__ == '__main__':
    main()
