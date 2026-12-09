"""Compare a visual-only epoch-10 run with the earlier matched visual embeddings."""

import argparse
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store', default='artifacts')
    parser.add_argument('--visual-content-collection', required=True)
    parser.add_argument('--vc-collection', required=True)
    parser.add_argument('--joint-collection', required=True)
    parser.add_argument('--variant-content-collection', required=True)
    parser.add_argument('--labels', required=True)
    parser.add_argument('--atlas-directory', default='artifacts/.working/cache/ibl_atlas_regions')
    args = parser.parse_args()
    for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS']:
        os.environ[key] = '1'
    os.environ['MPLBACKEND'] = 'Agg'
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.artifacts.store import ArtifactStore
    from src.artifacts.visual_pretraining_evaluation import evaluate_visual_pretraining, VISUAL, ORIGINAL, VARIANT, VC_ONLY

    store = ArtifactStore(args.store)
    result = evaluate_visual_pretraining(store, {VISUAL: args.visual_content_collection,
        VC_ONLY: args.vc_collection, ORIGINAL: args.joint_collection, VARIANT: args.variant_content_collection},
        args.labels, args.atlas_directory)
    print(f"COMPLETED {store.path('analyses', result)}", flush=True)


if __name__ == '__main__':
    main()
