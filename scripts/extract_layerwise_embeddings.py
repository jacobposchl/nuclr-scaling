"""Extract mean neuron representations at residual-block boundaries on an existing GPU."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import time


def forward_layers(model, bins, spax_seqlen):
    import torch
    from einops import rearrange
    units = int(spax_seqlen.sum())
    segments = spax_seqlen.repeat(model.num_latents)
    x = rearrange(bins, 'U (L B) -> U L B', L=model.num_latents, B=model.bins_per_latent)
    x = model.read_in(x.float())
    positions = torch.arange(model.num_latents, device=bins.device).repeat(units, 1).float()
    rotary = model.rotary_emb(positions)
    layers = {'input_projection': x.mean(1).float()}
    for i, (attention, ffn) in enumerate(model.t_blocks, 1):
        x = x + model.dp(attention(x, rotary=rotary))
        x = x + model.dp(ffn(x))
        layers[f'temporal_{i}'] = x.mean(1).float()
    for i, (spatial, spatial_ffn, temporal, temporal_ffn) in enumerate(model.st_blocks, 1):
        x = rearrange(x, 'U L D -> (L U) D', L=model.num_latents, U=units)
        x = x + model.dp(spatial(x, seqlen=segments))
        x = x + model.dp(spatial_ffn(x))
        x = rearrange(x, '(L U) D -> U L D', L=model.num_latents, U=units)
        layers[f'spatiotemporal_{i}_spatial'] = x.mean(1).float()
        x = x + model.dp(temporal(x, rotary=rotary))
        x = x + model.dp(temporal_ffn(x))
        layers[f'spatiotemporal_{i}_temporal'] = x.mean(1).float()
    y = x.mean(1)
    layers['output'] = (model.content_head(y) if model.rate_separation else y).float()
    return layers


def infer(model, tokens, count, units):
    import numpy as np
    import torch
    try:
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            result = forward_layers(model, **tokens)
            return {name: value.cpu().numpy().reshape(count, units, -1) for name, value in result.items()}
    except torch.cuda.OutOfMemoryError:
        if count == 1:
            raise
        torch.cuda.empty_cache()
        middle = count // 2
        segments = tokens['spax_seqlen'].numel() // count
        left = dict(bins=tokens['bins'][:middle*units], spax_seqlen=tokens['spax_seqlen'][:middle*segments])
        right = dict(bins=tokens['bins'][middle*units:], spax_seqlen=tokens['spax_seqlen'][middle*segments:])
        first, second = infer(model, left, middle, units), infer(model, right, count-middle, units)
        return {name: np.concatenate([first[name], second[name]]) for name in first}


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--registry', default='configs/registries/parcc_allen_full_non_opto_ibl.json')
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--batch-windows', type=int, default=32)
    parser.add_argument('--max-batch-units', type=int, default=45000)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        raise RuntimeError('Requires an existing GPU allocation')
    import h5py
    import numpy as np
    import torch
    from src.artifacts.multi_extract import atomic_json, bounded_batches, initialize_inputs
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json
    from src.datasets.allen_sessions import AllenRegistry
    from src.models.unit_encoders.nuclr import NuCLR
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('A bf16-capable allocated GPU is required')
    torch.set_num_threads(2)
    started = time.monotonic()
    store, registry = ArtifactStore('artifacts'), AllenRegistry(args.registry)
    args.work.mkdir(parents=True, exist_ok=True)
    original = json.loads((args.reference / 'plan.json').read_text())['collections']
    entries = [next(e for e in original if e['label'] == label) for label in ('NuCLR-E30', 'NuCLR-RD-E29')]
    manifests = {e['label']: store.read('collections', e['collection_id'], verify=False) for e in entries}
    implementation = implementation_stamp()
    models, plans, tokenizer = {}, [], None
    for entry in entries:
        model = NuCLR.from_pretrained(store.checkpoint_path(entry['checkpoint_id'])).eval().cuda()
        spec = {k: getattr(model, k) for k in ('ctx_duration', 'bin_size', 'num_latents', 'bins_per_latent')}
        if tokenizer is not None and tokenizer != spec:
            raise ValueError('Tokenization mismatch')
        tokenizer = spec
        sources = [registry.fingerprint(s['dataset_id'], [f['session_id'] for f in s['files']]) for s in entry['recipe']['sources']]
        if sources != entry['recipe']['sources']:
            raise ValueError('Source data changed since full extraction')
        recipe = dict(operation='layerwise_neuron_means_v1', checkpoint_id=entry['checkpoint_id'],
            reference_collection=entry['collection_id'], source_recipe=entry['recipe'],
            script_sha256=file_digest(__file__), implementation=implementation,
            layers='input_projection; each_temporal_block; each_spatial_and_temporal_residual_stage; output',
            pooling='mean_temporal_latents_per_window_then_mean_all_reference_windows_per_neuron',
            RD_output='content_head_only_excluding_dedicated_rate_coordinate', dtype='bf16_inference_float32_means',
            batch_windows=args.batch_windows, max_batch_units=args.max_batch_units)
        plans.append(dict(label=entry['label'], collection_id=store.identity('collections', recipe), recipe=recipe))
        models[entry['label']] = model
    plan = dict(collections=plans)
    if (args.work / 'plan.json').exists() and json.loads((args.work / 'plan.json').read_text()) != plan:
        raise ValueError('Existing layerwise plan differs')
    atomic_json(args.work / 'plan.json', plan)
    validated = set()
    selection = entries[0]['recipe']['selection']
    if any(e['recipe']['selection'] != selection for e in entries):
        raise ValueError('Different checkpoint cohorts')
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn'),
                             initializer=initialize_inputs, initargs=(args.registry, tokenizer)) as pool:
        for number, selected in enumerate(selection):
            shard = f'session-{number:05d}'
            dataset, session = selected['dataset_id'], selected['session_id']
            source = store.path('collections', entries[0]['collection_id']) / shard
            bounds = [(r['start'], r['end']) for r in json.loads((source / 'windows.json').read_text())]
            rows = json.loads((source / 'units.json').read_text())
            for entry in entries:
                origin = store.path('collections', entry['collection_id'])
                for name in ('units.json', 'windows.json'):
                    relative = f'{shard}/{name}'
                    if file_digest(origin / relative) != manifests[entry['label']]['files'][relative]:
                        raise ValueError('Reference metadata checksum mismatch')
                    if (origin / relative).read_bytes() != (source / name).read_bytes():
                        raise ValueError('Variants have different neurons or windows')
            desc = registry.describe(dataset, session)
            if [r['unit_uid'] for r in desc['rows']] != [r['unit_uid'] for r in rows]:
                raise ValueError('Changed unit population/order')
            units = len(rows)
            active = []
            for entry, target in zip(entries, plans):
                folder = args.work / target['collection_id'] / shard
                if (folder / 'complete.json').exists():
                    marker = json.loads((folder / 'complete.json').read_text())
                    if any(file_digest(folder / name) != checksum for name, checksum in marker['files'].items()):
                        raise ValueError('Corrupt completed layer shard')
                    continue
                active.append((entry, target, folder))
            if not active:
                continue
            totals = {entry['label']: {} for entry, _, _ in active}
            counts_total = np.zeros(units, dtype=np.int64)
            batch = min(args.batch_windows, max(1, args.max_batch_units // units))
            tasks = [(dataset, session, offset, bounds[offset:offset+batch]) for offset in range(0, len(bounds), batch)]
            for offset, arrays, counts in bounded_batches(pool, tasks, 2*args.workers):
                tokens = {k: torch.from_numpy(v).cuda() for k, v in arrays.items()}
                counts_total += counts.sum(axis=0)
                for entry, _, _ in active:
                    label = entry['label']
                    model = models[label]
                    output = infer(model, tokens, len(counts), units)
                    if label not in validated:
                        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                            reference = model(**tokens).float().cpu().numpy()
                        if model.rate_separation:
                            reference = reference[:, 1:]
                        np.testing.assert_allclose(output['output'].reshape(reference.shape), reference, atol=0, rtol=0)
                        validated.add(label)
                        print('FORWARD_PARITY_PASSED ' + label, flush=True)
                    for name, values in output.items():
                        if not np.isfinite(values).all():
                            raise ValueError('Nonfinite layer activations')
                        total = totals[label].setdefault(name, np.zeros(values.shape[1:], dtype=np.float64))
                        for window in values:
                            total += window
                if offset == 0 or offset // batch % 20 == 0:
                    atomic_json(args.work / 'progress.json', dict(session=number+1, sessions=len(selection),
                        dataset=dataset, session_id=session, window=offset+len(counts), windows=len(bounds),
                        elapsed_seconds=time.monotonic()-started))
            np.testing.assert_allclose(counts_total/(len(bounds)*tokenizer['ctx_duration']),
                                       [r['firing_rate_hz'] for r in rows], rtol=0, atol=0)
            for entry, target, folder in active:
                partial = folder.with_name(folder.name + '.partial')
                if partial.exists():
                    shutil.rmtree(partial)
                partial.mkdir(parents=True)
                arrays = {name: (values / len(bounds)).astype(np.float32) for name, values in totals[entry['label']].items()}
                origin = store.path('collections', entry['collection_id']) / shard
                with h5py.File(origin / 'embeddings.h5', 'r') as previous:
                    reference = previous['unit_mean'][:]
                if models[entry['label']].rate_separation:
                    reference = reference[:, 1:]
                np.testing.assert_allclose(arrays['output'], reference, atol=0, rtol=0)
                np.savez(partial / 'layer_means.npz', **arrays)
                write_json(partial / 'units.json', rows)
                write_json(partial / 'windows.json', [dict(start=a, end=b) for a, b in bounds])
                write_json(partial / 'complete.json', dict(dataset=dataset, session=session, units=units, windows=len(bounds),
                    layers={name: values.shape[1] for name, values in arrays.items()},
                    files={name: file_digest(partial/name) for name in ('layer_means.npz', 'units.json', 'windows.json')}))
                partial.rename(folder)
            print(f'SESSION {number+1}/{len(selection)} {dataset}/{session} elapsed_min={(time.monotonic()-started)/60:.1f}', flush=True)
    if implementation_stamp() != implementation:
        raise RuntimeError('Implementation changed during extraction')
    for entry in entries:
        after = [registry.fingerprint(s['dataset_id'], [f['session_id'] for f in s['files']]) for s in entry['recipe']['sources']]
        if after != entry['recipe']['sources']:
            raise RuntimeError('Source data changed during extraction')
        store.checkpoint_path(entry['checkpoint_id'])
    published = []
    for target in plans:
        with store.build('collections', target['recipe'], target['label'] + ' layerwise means',
                         [dict(kind='collections', id=target['recipe']['reference_collection'])]) as (stage, aid):
            if stage is not None:
                sessions = []
                for number, selected in enumerate(selection):
                    shard = f'session-{number:05d}'
                    source = args.work / target['collection_id'] / shard
                    marker = json.loads((source / 'complete.json').read_text())
                    (stage / shard).mkdir()
                    for name in marker['files']:
                        os.link(source / name, stage / shard / name)
                    sessions.append(dict(**selected, shard=shard, units=marker['units'], windows=marker['windows']))
                write_json(stage / 'index.json', dict(sessions=sessions, layers=marker['layers']))
        published.append(dict(label=target['label'], collection_id=aid))
    atomic_json(args.work / 'completed.json', dict(collections=published, elapsed_seconds=time.monotonic()-started))
    print('EXTRACTION_COMPLETE ' + json.dumps(published), flush=True)


if __name__ == '__main__':
    main()
