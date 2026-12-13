"""Plot PCA and UMAP of scaled embeddings after regression on VB-only embeddings."""
import argparse
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/analyses/vb_scaled_residuals.json'))
    parser.add_argument('--output', type=Path, default=Path('results/vb_scaled_residuals_e10/visualizations'))
    parser.add_argument('--neighbors', type=int, default=30)
    parser.add_argument('--min-dist', type=float, default=.1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--groups-only', action='store_true', help='Recolor saved coordinates by animal and session')
    parser.add_argument('--ccf-only', action='store_true', help='Recolor saved coordinates by DV, ML and AP')
    parser.add_argument('--registry', type=Path, default=Path('configs/registries/allen_full_non_opto_ibl.json'))
    args = parser.parse_args()
    if args.groups_only and args.ccf_only:
        parser.error('Choose one recoloring mode')
    for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['MPLBACKEND'] = 'Agg'
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    if args.ccf_only:
        from src.artifacts.residual_ccf_visualization import plot_residual_ccf
        plot_residual_ccf(args.output, args.registry)
        return
    from src.artifacts.encoder_residual_visualization import visualize_encoder_residuals, plot_residual_groups
    if args.groups_only:
        plot_residual_groups(args.output)
        return
    visualize_encoder_residuals(json.loads(args.config.read_text()), args.output,
                                args.neighbors, args.min_dist, args.seed)


if __name__ == '__main__':
    main()
