"""Compare cross-dataset same-region alignment in the saved NuCLR/RD visual cohort."""

import argparse
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-analysis', required=True)
    parser.add_argument('--store', default='artifacts')
    parser.add_argument('--bootstrap-repeats', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS']:
        os.environ[name] = '1'
    os.environ['MPLBACKEND'] = 'Agg'
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.artifacts.region_alignment import analyze_region_alignment
    from src.artifacts.store import ArtifactStore, write_json

    store = ArtifactStore(args.store)
    aid = analyze_region_alignment(store, args.source_analysis, args.bootstrap_repeats, args.seed)
    folder = store.path('analyses', aid)
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / 'region_alignment.json', dict(analysis_id=aid, directory=str(folder)))
    print(f'Alignment results saved to {folder}', flush=True)


if __name__ == '__main__':
    main()
