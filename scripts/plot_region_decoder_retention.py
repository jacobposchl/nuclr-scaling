"""Fit retained region decoders and produce the standalone epoch plot."""

import argparse

from src.artifacts.region_decoder_retention import analyze


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collections', required=True)
    parser.add_argument('--reference', required=True)
    parser.add_argument('--previous', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    analyze(args.collections, args.reference, args.previous, args.output, [5, 10, 20, 30, 40, 50])


if __name__ == '__main__':
    main()
