"""Run matched region and cell-type probes across available checkpoint epochs."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, required=True)
    parser.add_argument('--labels', type=Path, required=True)
    parser.add_argument('--atlas-directory', type=Path, default=Path('artifacts/.working/cache/ibl_atlas_regions'))
    parser.add_argument('--store', type=Path, default=Path('artifacts'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference-analysis', help='Reuse verified earlier-epoch predictions for the selected variants')
    parser.add_argument('--workers', type=int, default=7)
    args = parser.parse_args()
    if not 1 <= args.workers <= len(os.sched_getaffinity(0)):
        parser.error('--workers must be positive and within the available CPU count')
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['MPLBACKEND'] = 'Agg'
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import numpy as np
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json
    from src.artifacts.vc_region_decoding import verify_pooling
    from src.artifacts.variant_probe_decoding import (
        VARIANTS, VARIANT_NAMES, decode_features, fit_variant, prepare_cohorts, render_scores, save_results)
    from src.artifacts.probe_epoch_comparison import compare_epochs, load_reference_results, render_epoch_comparison

    started = time.monotonic()
    with args.summary.open() as stream:
        entries = list(csv.DictReader(stream))
    keys = [(r['variant'], int(r['epoch'])) for r in entries]
    if not keys or len(set(keys)) != len(keys):
        raise ValueError('Provide unique variant/epoch collections')
    if any(variant not in VARIANTS or epoch < 1 for variant, epoch in keys):
        raise ValueError('Unknown variant or invalid checkpoint epoch')
    entries.sort(key=lambda r: (VARIANTS.index(r['variant']), int(r['epoch'])))
    selected_variants = {e['variant'] for e in entries}
    args.labels = args.labels.resolve(strict=True)
    args.atlas_directory = args.atlas_directory.resolve(strict=True)
    store = ArtifactStore(args.store)
    source = store.read('analyses', args.reference_analysis) if args.reference_analysis else None
    source_models = [e for e in source['recipe']['models'] if e['variant'] in selected_variants] if source else []
    all_entries = {(e['variant'], int(e['epoch'])): e for e in entries}
    for entry in source_models:
        key = (entry['variant'], int(entry['epoch']))
        if key in all_entries and all_entries[key]['collection_id'] != entry['collection_id']:
            raise ValueError('Same variant/epoch points to different collections')
        all_entries.setdefault(key, entry)
    all_entries = [all_entries[k] for k in sorted(all_entries, key=lambda k: (VARIANTS.index(k[0]), k[1]))]
    model_names = [f"{VARIANT_NAMES[VARIANTS.index(e['variant'])]} E{int(e['epoch'])}" for e in all_entries]
    for entry in all_entries:
        verify_pooling(store, entries[0]['collection_id'], entry['collection_id'], dataset=None)
    rows, metadata_identity, tasks, region_coverage, cell_coverage = prepare_cohorts(
        store, entries[0]['collection_id'], args.labels, args.atlas_directory)
    recipe = dict(operation='transferred_variant_linear_probes_v3',
        models=[{k: e[k] for k in ('variant', 'epoch', 'dimension', 'collection_id')} for e in all_entries],
        metadata_identity=metadata_identity, annotations=dict(path=str(args.labels), sha256=file_digest(args.labels)),
        atlas_files={name: file_digest(args.atlas_directory / name) for name in ('allen_structure_tree.csv', 'beryl.npy')},
        selection='Positive-rate neurons; Beryl gray-matter regions with >=50 neurons and >=5 animals per dataset',
        cell_types='VB: SST/VIP; VC: PVALB/SST/VIP; pooled VB+VC: shared SST/VIP; unlabeled excluded',
        representation='Full unit-mean embeddings, no UMAP/PCA or preprocessing outside training folds',
        probe='LDA with automatic covariance shrinkage and equal class priors; no tuning',
        validation='Five StratifiedGroupKFold folds by animal, shuffle=True, seed42; identical folds across models',
        metric='Balanced accuracy over concatenated out-of-fold predictions; macro F1 and per-class recall also saved',
        controls='Raw firing rate; dataset identity and raw rate+dataset for pooled cell types',
        uncertainty='2000 paired animal bootstrap draws on fixed out-of-fold predictions: encoder vs rate only and all available epoch pairs within each variant',
        reference_analysis=args.reference_analysis,
        implementation=implementation_stamp(), runner_sha256=file_digest(__file__))
    if source:
        for field in ('metadata_identity', 'atlas_files', 'probe', 'validation', 'selection', 'cell_types', 'representation'):
            if recipe[field] != source['recipe'][field]:
                raise ValueError(f'Reference protocol differs: {field}')
        if recipe['annotations']['sha256'] != source['recipe']['annotations']['sha256']:
            raise ValueError('Reference cell-type annotations differ')
        for package in ('numpy', 'scikit-learn'):
            if recipe['implementation']['packages'][package] != source['recipe']['implementation']['packages'][package]:
                raise ValueError(f'Reference numerical package differs: {package}')
    parents = [dict(kind='collections', id=e['collection_id']) for e in all_entries]
    if source:
        parents.append(dict(kind='analyses', id=args.reference_analysis))
    with store.build('analyses', recipe, 'Transferred variants: matched region and cell-type linear probes', parents) as (stage, aid):
        if stage is not None:
            fitted = load_reference_results(store.path('analyses', args.reference_analysis), rows, tasks) if source else {}
            if source:
                print('Verified and reused prior predictions and controls for the selected variants', flush=True)
            else:
                for task in tasks:
                    selected = task['selected']
                    rate = np.array([[rows[i]['firing_rate_hz']] for i in selected])
                    fitted.setdefault('Firing rate only', {})[task['key']] = decode_features(rate, task, 'Firing rate only')
                    if task['cohort'] == 'VB + VC':
                        dataset = np.array([[float(rows[i]['dataset_id'] == 'allen_visual_coding')] for i in selected])
                        fitted.setdefault('Dataset only', {})[task['key']] = decode_features(dataset, task, 'Dataset only')
                        fitted.setdefault('Rate + dataset', {})[task['key']] = decode_features(np.column_stack([rate, dataset]), task, 'Rate + dataset')
            pending = [e for e in entries if f"{VARIANT_NAMES[VARIANTS.index(e['variant'])]} E{int(e['epoch'])}" not in fitted]
            with ProcessPoolExecutor(max_workers=min(args.workers, max(1, len(pending))), mp_context=mp.get_context('spawn')) as pool:
                futures = {pool.submit(fit_variant, str(args.store.resolve()), entry, metadata_identity, tasks):
                           f"{VARIANT_NAMES[VARIANTS.index(entry['variant'])]} E{int(entry['epoch'])}" for entry in pending}
                for done, future in enumerate(as_completed(futures), 1):
                    fitted[futures[future]] = future.result()
                    print(f'Completed {done}/{len(pending)} new checkpoints', flush=True)
            if file_digest(args.labels) != recipe['annotations']['sha256']:
                raise ValueError('Cell-type annotations changed during evaluation')
            if any(file_digest(args.atlas_directory / name) != checksum for name, checksum in recipe['atlas_files'].items()):
                raise ValueError('Atlas changed during evaluation')
            results = [fitted[name] for name in [*model_names, 'Firing rate only', 'Dataset only', 'Rate + dataset']]
            metrics = save_results(stage, rows, tasks, results, region_coverage, cell_coverage, model_names)
            if source:
                compare_epochs(stage, tasks, results, all_entries)
                render_epoch_comparison(stage, metrics, all_entries)
                plots = ['brain_region_decoding_epochs.png', 'cell_type_decoding_epochs.png']
            else:
                render_scores(stage, metrics, model_names)
                plots = ['brain_region_decoding.png', 'cell_type_decoding.png']
            write_json(stage / 'index.json', dict(metrics='metrics.csv', predictions='predictions', plots=plots,
                comparison='epoch_comparison.csv' if source else None, matched_neurons=len(rows),
                fitted_collections=[e['collection_id'] for e in pending], reference_analysis=args.reference_analysis,
                elapsed_seconds=time.monotonic()-started,
                caveats=['Animal holdout applies to decoder fitting, not encoder pretraining.',
                    'Within-dataset brain-region probes use different class sets; compare encoders within each dataset.',
                    'VB optotagging and VC supplied LOLCAT labels have different provenance; IBL has no cell-type labels.',
                    'Pooled SST/VIP evaluation is animal-held-out, not held-out-dataset transfer.',
                    'Comparisons use only the epochs available for each variant.',
                    'Bootstrap intervals condition on these encoders and fixed out-of-fold predictions; unadjusted for multiple comparisons.']))
    args.output.mkdir(parents=True, exist_ok=True)
    destination = store.path('analyses', aid)
    link = args.output / 'analysis'
    if link.is_symlink():
        if link.resolve() != destination:
            raise ValueError('Output already links to a different analysis; choose a new output folder')
    elif link.exists():
        raise ValueError('Output analysis path already exists')
    else:
        link.symlink_to(destination, target_is_directory=True)
    print(f'COMPLETED {destination}', flush=True)
    print(f'Elapsed {(time.monotonic()-started)/60:.1f} minutes', flush=True)


if __name__ == '__main__':
    main()
