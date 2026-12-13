"""Plot cosine similarity of refitted cell-type decoder directions."""

import argparse
from pathlib import Path

from src.artifacts.tuned_decoder_directions import analyze


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    analyze(args.reference, args.output)


if __name__ == '__main__':
    main()
