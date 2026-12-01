"""Compare VC-only and joint encoders on held-out-animal VC cell-type decoding."""

import argparse
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store', default='artifacts')
    parser.add_argument('--vc-collection', required=True)
    parser.add_argument('--joint-collection', required=True)
    parser.add_argument('--variant-content-collection', required=True)
    parser.add_argument('--labels', required=True)
    args = parser.parse_args()
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['MPLBACKEND'] = 'Agg'
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.artifacts.store import ArtifactStore
    from src.artifacts.vc_cell_type_decoding import analyze_cell_types

    store = ArtifactStore(args.store)
    aid = analyze_cell_types(store, {'VC only E10': args.vc_collection,
        'Three datasets original E10': args.joint_collection,
        'Three datasets variant E10': args.variant_content_collection}, args.labels)
    print(f"COMPLETED {store.path('analyses', aid)}", flush=True)


if __name__ == '__main__':
    main()
