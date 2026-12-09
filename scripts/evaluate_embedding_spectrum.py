"""Check scale and effective dimension in the saved four-model NuCLR/RD comparison."""

import argparse
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-analysis', required=True)
    parser.add_argument('--store', default='artifacts')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS']:
        os.environ[name] = '1'
    os.environ['MPLBACKEND'] = 'Agg'
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.artifacts.embedding_spectrum import analyze_embedding_spectrum
    from src.artifacts.store import ArtifactStore, write_json

    store = ArtifactStore(args.store)
    from src.artifacts.tracking import tracked_execution
    with tracked_execution(store, 'analysis', vars(args), name='embedding-spectrum'):
        aid = analyze_embedding_spectrum(store, args.source_analysis)
    folder = store.path('analyses', aid)
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / 'embedding_spectrum.json', dict(analysis_id=aid, directory=str(folder)))
    print(f'Embedding spectrum results saved to {folder}', flush=True)


if __name__ == '__main__':
    main()
