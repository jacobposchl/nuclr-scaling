"""Summarize cloud shape, cross-dataset PCA directions, and biological readouts."""

import argparse
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-analysis', help='Redraw panels A–E from an existing analysis without refitting')
    parser.add_argument('--source-spectrum')
    parser.add_argument('--source-region-transfer')
    parser.add_argument('--source-cell-transfer')
    parser.add_argument('--store', default='artifacts')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    inputs = [args.source_spectrum, args.source_region_transfer, args.source_cell_transfer]
    if args.source_analysis:
        if any(inputs):
            parser.error('--source-analysis cannot be combined with fresh analysis inputs')
    elif not all(inputs):
        parser.error('Supply --source-analysis or all three source inputs for a fresh analysis')
    for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS']:
        os.environ[name] = '1'
    os.environ['MPLBACKEND'] = 'Agg'
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.artifacts.pca_alignment import analyze_pca_alignment, render_pca_alignment
    from src.artifacts.store import ArtifactStore, write_json

    store = ArtifactStore(args.store)
    if args.source_analysis:
        aid = render_pca_alignment(store, args.source_analysis)
    else:
        aid = analyze_pca_alignment(store, args.source_spectrum, args.source_region_transfer, args.source_cell_transfer)
    folder = store.path('analyses', aid)
    args.output.mkdir(parents=True, exist_ok=True)
    pointer = 'pca_alignment_figures.json' if args.source_analysis else 'pca_alignment.json'
    write_json(args.output / pointer, dict(analysis_id=aid, directory=str(folder)))
    print(f'PCA and biological summary saved to {folder}', flush=True)


if __name__ == '__main__':
    main()
