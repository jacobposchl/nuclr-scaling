"""Render separate dataset and brain-region centroid comparisons for local/transferred models."""

import argparse
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-analysis', required=True)
    parser.add_argument('--store', default='artifacts')
    parser.add_argument('--atlas-directory', default='artifacts/.working/cache/ibl_atlas_regions')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS']:
        os.environ[name] = '1'
    os.environ['MPLBACKEND'] = 'Agg'
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.artifacts.rd_similarity_figures import analyze_similarity_figures
    from src.artifacts.store import ArtifactStore, write_json

    store = ArtifactStore(args.store)
    aid = analyze_similarity_figures(store, args.source_analysis, args.atlas_directory)
    folder = store.path('analyses', aid)
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / 'similarity_figures.json', dict(analysis_id=aid, directory=str(folder)))
    print(f'Figures saved to {folder}', flush=True)


if __name__ == '__main__':
    main()
