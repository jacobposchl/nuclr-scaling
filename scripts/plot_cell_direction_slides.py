"""Create separate cosine-similarity heatmaps of refitted decoder directions."""

import argparse
from pathlib import Path

from src.artifacts.tuned_decoder_directions import render_slides


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path,
                        default=Path('results/vb_pretrain_10m_tuned_decoder_directions'))
    parser.add_argument('--output', type=Path, default=Path('results/plots'))
    args = parser.parse_args()
    render_slides(args.reference, args.output)
    for variant in ('tuned_threshold', 'tuned_default'):
        print((args.output / f'vb_cell_direction_similarity_{variant}.png').resolve())


if __name__ == '__main__':
    main()
