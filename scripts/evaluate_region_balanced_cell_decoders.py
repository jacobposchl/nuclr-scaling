"""Compare region-balanced cell probes with matched-cohort controls."""

import argparse

from src.artifacts.region_balanced_cell_decoders import analyze


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', default='results/vb_pretrain_10m_cell_logistic_tuning')
    parser.add_argument('--geometry', default='results/vb_pretrain_10m_cell_decoder_geometry')
    parser.add_argument('--output', default='results/vb_pretrain_10m_region_balanced_cell_decoders')
    args = parser.parse_args()
    analyze(args.reference, args.geometry, args.output)


if __name__ == '__main__':
    main()
