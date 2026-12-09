"""Compare saved baseline and variant embeddings on region and cell-type decoding."""

import argparse
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store', default='artifacts')
    parser.add_argument('--baseline-collection', required=True)
    parser.add_argument('--variant-content-collection', required=True)
    parser.add_argument('--baseline-name', required=True)
    parser.add_argument('--variant-name', required=True)
    parser.add_argument('--labels', required=True)
    parser.add_argument('--atlas-directory', default='artifacts/.working/cache/ibl_atlas_regions')
    parser.add_argument('--visual-only', action='store_true',
                        help='Restrict decoding to neurons mapped to Beryl VIS regions')
    parser.add_argument('--shared-visual-regions', action='store_true',
                        help='Decode only visual areas meeting support thresholds in all three datasets')
    args = parser.parse_args()
    if args.baseline_name == args.variant_name:
        parser.error('Baseline and variant names must differ')
    for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS']:
        os.environ[key] = '1'
    os.environ['MPLBACKEND'] = 'Agg'
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.artifacts.checkpoint_decoding import evaluate_checkpoint_pair
    from src.artifacts.store import ArtifactStore
    from src.utils.run_resources import check_free_storage

    check_free_storage(args.store, 25.)
    store = ArtifactStore(args.store)
    result = evaluate_checkpoint_pair(store, {args.baseline_name: args.baseline_collection,
        args.variant_name: args.variant_content_collection}, args.labels, args.atlas_directory,
        visual_only=args.visual_only, shared_visual_regions=args.shared_visual_regions)
    print(f"COMPLETED {store.path('analyses', result)}", flush=True)


if __name__ == '__main__':
    main()
