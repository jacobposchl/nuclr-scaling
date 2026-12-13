"""Apply frozen, previously tuned cell-type decoders to later checkpoints."""

import argparse
from pathlib import Path

from src.artifacts.tuned_cell_retention import analyze


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--anchors', nargs='+', type=int, default=[5, 10, 20, 30, 40, 50])
    args = parser.parse_args()
    if args.anchors != sorted(set(args.anchors)):
        parser.error('Anchor epochs must be unique and increasing')
    analyze(args.reference, args.output, args.anchors)


if __name__ == '__main__':
    main()
