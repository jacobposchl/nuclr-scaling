"""Evaluate frozen E5/E10 cell-type decoders on the VB epoch series."""

import argparse
from src.artifacts.frozen_cell_readouts import analyze


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collections', required=True)
    parser.add_argument('--baseline', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--store', default='artifacts')
    args = parser.parse_args()
    analyze(args.collections, args.baseline, args.output, args.store)


if __name__ == '__main__':
    main()
