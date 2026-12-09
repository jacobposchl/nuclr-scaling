"""Evaluate brain-region and cell-type transfer for the four NuCLR/RD checkpoints."""

import argparse
import os
from pathlib import Path
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local-baseline', required=True)
    parser.add_argument('--local-rd', required=True)
    parser.add_argument('--transferred-baseline', required=True)
    parser.add_argument('--transferred-rd', required=True)
    parser.add_argument('--labels', help='VC cell-type annotation CSV; unnecessary with --shared-visual-regions')
    parser.add_argument('--shared-visual-regions', action='store_true',
                        help='Decode only visual areas supported in all three datasets; omit cell-type evaluation')
    parser.add_argument('--atlas-directory', default='artifacts/.working/cache/ibl_atlas_regions')
    parser.add_argument('--store', default='artifacts')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not args.shared_visual_regions and args.labels is None:
        parser.error('--labels is required unless --shared-visual-regions is set')
    for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS']:
        os.environ[key] = '1'
    os.environ['MPLBACKEND'] = 'Agg'
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.artifacts.cross_dataset_decoding import analyze_cross_dataset_decoding
    from src.artifacts.store import ArtifactStore, write_json
    from src.utils.run_resources import check_free_storage

    check_free_storage(args.store, 25.)
    store = ArtifactStore(args.store)
    models = {'Local NuCLR E10': args.local_baseline, 'Local NuCLR-RD E10': args.local_rd,
              'Transferred NuCLR E30': args.transferred_baseline, 'Transferred NuCLR-RD E29': args.transferred_rd}
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    status = dict(state='running', models=models, shared_visual_regions=args.shared_visual_regions)
    write_json(args.output / 'status.json', status)
    try:
        aid = analyze_cross_dataset_decoding(store, models, args.labels, args.atlas_directory,
                                            shared_visual_regions=args.shared_visual_regions)
        status.update(state='complete', analysis_id=aid, directory=str(store.path('analyses', aid)))
        print(f"COMPLETED {status['directory']}", flush=True)
    except Exception as error:
        status.update(state='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        status['elapsed_seconds'] = round(time.monotonic() - started, 2)
        write_json(args.output / 'status.json', status)


if __name__ == '__main__':
    main()
