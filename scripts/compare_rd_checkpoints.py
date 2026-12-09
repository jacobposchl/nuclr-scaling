"""Compare separation first, then sequential firing-rate redundancy, in two model pairs."""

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
    parser.add_argument('--store', default='artifacts')
    parser.add_argument('--atlas-directory', default='artifacts/.working/cache/ibl_atlas_regions')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS']:
        os.environ[key] = '1'
    os.environ['MPLBACKEND'] = 'Agg'
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.artifacts.rd_comparison import analyze_separation, summarize_rate_redundancy
    from src.artifacts.sequential_rate_directions import analyze_sequential_directions
    from src.artifacts.store import ArtifactStore, write_json
    from src.utils.run_resources import check_free_storage

    check_free_storage(args.store, 25.)
    store = ArtifactStore(args.store)
    models = {'Local NuCLR E10': args.local_baseline, 'Local NuCLR-RD E10': args.local_rd,
              'Transferred NuCLR E30': args.transferred_baseline, 'Transferred NuCLR-RD E29': args.transferred_rd}
    args.output.mkdir(parents=True, exist_ok=True)
    status = dict(models=models, rate_analyses={})
    started = time.monotonic()

    def update(state, **values):
        status.update(state=state, elapsed_seconds=round(time.monotonic() - started, 2), **values)
        temporary = args.output / '.status.tmp'
        write_json(temporary, status)
        temporary.replace(args.output / 'status.json')
        print(f'STATUS {state} {values}', flush=True)

    try:
        update('dataset_separation')
        aid = analyze_separation(store, models, args.atlas_directory)
        update('dataset_separation_complete', separation_analysis_id=aid,
               separation_directory=str(store.path('analyses', aid)))
        for name, cid in models.items():
            update('sequential_rate_probes', current_model=name)
            status['rate_analyses'][name] = analyze_sequential_directions(store, collection_id=cid, positive_rate_only=True)
            update('rate_model_complete')
        aid = summarize_rate_redundancy(store, models, status['rate_analyses'])
        update('complete', rate_comparison_id=aid, rate_comparison_directory=str(store.path('analyses', aid)))
    except Exception as error:
        update('failed', error=f'{type(error).__name__}: {error}')
        raise


if __name__ == '__main__':
    main()
