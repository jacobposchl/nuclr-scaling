"""Extract transferred checkpoints against local data and render matched UMAP panels."""

import argparse
import json
import os
from pathlib import Path
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, action='append', required=True)
    parser.add_argument('--registry', default='configs/registries/allen_full_non_opto_ibl.json')
    parser.add_argument('--coding-labels', type=Path, required=True)
    parser.add_argument('--store', default='artifacts')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    for name in ['OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMBA_NUM_THREADS']:
        os.environ[name] = '1'
    os.environ['MPLBACKEND'] = 'Agg'
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.artifacts.lifecycle import resolve_path
    import torch
    from omegaconf import OmegaConf
    from src.artifacts.collections import extract, derive_content_means, load_unit_means
    from src.artifacts.embedding_overview import analyze_embedding_overview
    from src.artifacts.rate_variant_comparison import matched_order, plot_matched_umaps
    from src.artifacts.store import ArtifactStore, write_json
    from src.artifacts.visualization import visualize
    from src.datasets.allen_sessions import AllenRegistry
    from src.utils.run_resources import check_free_storage, require_idle_gpu

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    paths = [resolve_path(path, root=args.store).resolve(strict=True) for path in args.checkpoint]
    if len(set(paths)) != len(paths):
        raise ValueError('Duplicate checkpoints')
    labels = args.coding_labels.resolve(strict=True)
    registry = AllenRegistry(args.registry)
    store = ArtifactStore(args.store)
    prepared = []
    shared_selection = None
    for path in paths:
        # These transferred checkpoints have been explicitly approved for loading.
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        cfg = OmegaConf.to_container(checkpoint['cfg'], resolve=True)
        provenance = cfg['data_provenance']
        selection = provenance['split_manifest']['partitions']['pretrain']
        canonical = sorted((entry['dataset_id'], tuple(sorted(entry['sessions']))) for entry in selection)
        if shared_selection is not None and canonical != shared_selection:
            raise ValueError('Checkpoints have different training session selections')
        shared_selection = canonical
        for entry in selection:
            dataset = entry['dataset_id']
            if not set(entry['sessions']) <= set(registry.sessions(dataset)):
                raise ValueError(f'Missing local sessions for {dataset}')
            local = registry.spec(dataset)
            source = next(s['spec'] for s in provenance['sources'] if s['dataset_id'] == dataset)
            for key in ['domain', 'probe_key', 'region_key', 'unit_regions', 'stimulus_types']:
                if source.get(key) != local.get(key):
                    raise ValueError(f'Local/checkpoint selection differs: {dataset}/{key}')
            # Notes and sidecar locations may differ; timing exclusions must agree.
            def timing(spec):
                return {k: v for k, v in spec.get('optotagging', {}).items() if k != 'source'}
            if timing(source) != timing(local):
                raise ValueError(f'Local/checkpoint optotagging selection differs: {dataset}')
        epoch = checkpoint['epoch'] + 1
        name = f"{'FR variant' if cfg['model'].get('rate_separation', False) else 'Baseline'} epoch {epoch}"
        prepared.append(dict(path=path, cfg=cfg, epoch=epoch, name=name, run_id=checkpoint['run_id']))
        del checkpoint
    check_free_storage(args.output, 25.)
    require_idle_gpu(os.environ.get('CUDA_VISIBLE_DEVICES', '0'))
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    status = dict(state='starting', models={})

    def update(state, **values):
        status.update(state=state, elapsed_seconds=round(time.monotonic() - started, 2), **values)
        temporary = args.output / '.status.tmp'
        write_json(temporary, status)
        temporary.replace(args.output / 'status.json')
        print(json.dumps(status), flush=True)

    try:
        for item in prepared:
            check_free_storage(args.store, 25.)
            cfg, name = item['cfg'], item['name']
            checkpoint = store.checkpoint_id_for_path(item['path']) or store.register_checkpoint(item['path'], dict(run_id=item['run_id'], epoch=item['epoch'],
                data_provenance=cfg['data_provenance']), name)
            config = dict(datasets=[dict(entry, split='pretrain') for entry in
                cfg['data_provenance']['split_manifest']['partitions']['pretrain']], device='cuda',
                fingerprint='stat', output='unit_mean', step_seconds=cfg['views']['duration'],
                max_windows_per_session=None)
            status['models'][name] = dict(checkpoint_id=checkpoint)
            update('extracting', current_model=name)
            collection = extract(store, checkpoint, registry, config, f'{name}: full non-opto local domains')
            status['models'][name]['full_collection_id'] = collection
            if cfg['model'].get('rate_separation', False):
                collection = derive_content_means(store, collection, f'{name}: content coordinates 1–255')
            status['models'][name]['collection_id'] = collection
            update('pooled')
        # Match all neuron identities and rate-pooling metadata before plotting.
        reference = None
        for name, record in status['models'].items():
            _, rows = load_unit_means(store, [record['collection_id']], max_rows=200000)
            if reference is None:
                reference = rows
            else:
                matched_order(reference, rows)
        overviews = []
        for name, record in status['models'].items():
            check_free_storage(args.store, 25.)
            config = dict(methods=['umap'], fit_selection={}, show_selection={}, standardize=False,
                seed=42, max_rows=len(reference), umap=dict(n_neighbors=15, min_dist=.1, metric='euclidean'),
                colors=[dict(field='dataset_id', type='categorical', palette='Set1')])
            update('fitting_umaps', current_model=name)
            joint = visualize(store, [record['collection_id']], config, f'{name}: full joint UMAP')
            record['joint_analysis_id'] = joint
            overview = analyze_embedding_overview(store, joint, labels_path=labels, positive_rate_only=True)
            record['overview_analysis_id'] = overview
            record['overview_directory'] = str(store.path('analyses', overview))
            overviews.append(overview)
            update('rendered')
        plot_matched_umaps(args.output / 'checkpoint_umap_comparison.png', list(status['models']), overviews, store)
        update('complete', comparison_plot=str((args.output / 'checkpoint_umap_comparison.png').resolve()),
               neurons=len(reference))
    except Exception as error:
        update('failed', error=f'{type(error).__name__}: {error}')
        raise


if __name__ == '__main__':
    main()
