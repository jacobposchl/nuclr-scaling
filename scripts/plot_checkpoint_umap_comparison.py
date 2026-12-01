"""Plot matched checkpoint UMAPs across variants and epochs with reusable coordinates."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, action='append', required=True)
    parser.add_argument('--coding-labels', type=Path, required=True)
    parser.add_argument('--store', type=Path, default=Path('artifacts'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--variants', nargs='+', help='Restrict the comparison to these variant names')
    parser.add_argument('--reuse-index', type=Path, action='append', default=[], help='Reuse verified saved UMAP coordinates')
    parser.add_argument('--workers', type=int, default=7)
    args = parser.parse_args()
    if args.workers < 1 or args.workers > len(os.sched_getaffinity(0)):
        parser.error('--workers must be positive and within the available CPU count')
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['MPLBACKEND'] = 'Agg'
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.artifacts.checkpoint_umap_comparison import VARIANTS, fit_checkpoint, prepare_metadata, render_comparison
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json

    start = time.monotonic()
    selected_variants = set(args.variants or VARIANTS)
    if selected_variants - set(VARIANTS):
        raise ValueError('Unknown requested variants')
    entries = {}
    for summary in args.summary:
        with summary.open() as stream:
            for row in csv.DictReader(stream):
                if row['variant'] not in selected_variants:
                    continue
                key = row['variant'], int(row['epoch'])
                if key in entries and entries[key]['collection_id'] != row['collection_id']:
                    raise ValueError('Same variant/epoch has different collections')
                entries[key] = row
    if not entries or any(epoch < 1 for _, epoch in entries):
        raise ValueError('No valid selected collections')
    entries = dict(sorted(entries.items(), key=lambda item: (VARIANTS.index(item[0][0]), item[0][1])))
    store = ArtifactStore(args.store)
    args.output.mkdir(parents=True, exist_ok=True)
    rows, metadata_identity, rate_scale = prepare_metadata(store, next(iter(entries.values())), args.coding_labels)
    options = dict(n_components=2, n_neighbors=15, min_dist=.1, metric='euclidean', n_epochs=200,
                   init='random', random_state=42, transform_seed=42, n_jobs=1)
    implementation = implementation_stamp()
    fields = ['unit_uid', 'dataset_id', 'session_uid', 'brain_region', 'firing_rate_hz', 'cell_type', 'cell_type_source']
    with (args.output / 'plot_metadata.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    panels = {}
    for path in args.reuse_index:
        previous = json.loads(path.read_text())
        if previous['metadata_identity'] != metadata_identity or previous['umap'] != options:
            raise ValueError('Saved UMAP cohort or fit settings differ')
        for panel in previous['panels']:
            key = panel['variant'], int(panel['epoch'])
            if key not in entries:
                continue
            manifest = store.read('analyses', panel['projection_id'])
            recipe = manifest['recipe']
            if (recipe['collection_id'] != entries[key]['collection_id'] or
                    recipe['metadata_identity'] != metadata_identity or recipe['umap'] != options):
                raise ValueError('Saved projection does not match the selected collection')
            for package in ('numpy', 'scikit-learn', 'umap-learn', 'numba', 'pynndescent'):
                if recipe['implementation']['packages'][package] != implementation['packages'][package]:
                    raise ValueError(f'Saved projection numerical package differs: {package}')
            panels[key] = dict(panel, path=str(store.path('analyses', panel['projection_id']) / 'coordinates.npy'))
    print(f'Using {len(rows):,} matched neurons; reusing {len(panels)} of {len(entries)} projections', flush=True)
    print(f'Rate limits: {rate_scale["vmin_hz"]:.3f}–{rate_scale["vmax_hz"]:.3f} Hz', flush=True)
    pending = [entry for key, entry in entries.items() if key not in panels]
    with ProcessPoolExecutor(max_workers=min(args.workers, max(1, len(pending))), mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(fit_checkpoint, str(args.store.resolve()), entry, metadata_identity, options, implementation)
                   for entry in pending]
        for future in as_completed(futures):
            panel = future.result()
            panels[(panel['variant'], panel['epoch'])] = panel
    panels = [panels[key] for key in entries]
    plots = render_comparison(args.output, panels, rows, rate_scale)
    write_json(args.output / 'index.json', dict(panels=panels, plots=plots, neurons=len(rows),
               metadata_identity=metadata_identity, umap=options, rate_scale=rate_scale,
               coding_annotations=dict(path=str(args.coding_labels.resolve()), sha256=file_digest(args.coding_labels)),
               cell_type_counts=dict(Counter(r['cell_type'] for r in rows)), elapsed_seconds=time.monotonic()-start))
    print(f'Complete in {(time.monotonic()-start)/60:.1f} minutes', flush=True)


if __name__ == '__main__':
    main()
