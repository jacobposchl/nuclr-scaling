"""Compare shared-region decoder directions and transfer across VB, VC, and IBL."""

import argparse
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store', default='artifacts')
    parser.add_argument('--source-decoding', required=True)
    args = parser.parse_args()
    for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS']:
        os.environ[key] = '1'
    os.environ['MPLBACKEND'] = 'Agg'
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.artifacts.region_probe_directions import analyze_region_directions
    from src.artifacts.store import ArtifactStore
    from src.utils.run_resources import check_free_storage

    check_free_storage(args.store, 25.)
    store = ArtifactStore(args.store)
    from src.artifacts.tracking import tracked_execution
    with tracked_execution(store, 'analysis', vars(args), name='region-probe-directions'):
        result = analyze_region_directions(store, args.source_decoding)
    print(f"COMPLETED {store.path('analyses', result)}", flush=True)


if __name__ == '__main__':
    main()
