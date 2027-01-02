"""Resumable multi-checkpoint extraction with shared, parallel CPU input preparation."""

from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import ExitStack
import fcntl
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import time
from types import SimpleNamespace

import h5py
import numpy as np
import torch
from torch_brain.batching import collate

from src.artifacts.collections import expand_selection
from src.artifacts.inference import forward_windows, inference_policy, prepare_inference
from src.artifacts.lifecycle import working_path
from src.artifacts.store import ArtifactStore, digest, file_digest, implementation_stamp, write_json
from src.datasets.allen_sessions import AllenRegistry, windows
from src.models.unit_encoders.nuclr import NuCLR


def atomic_json(path, value):
    temporary = path.with_suffix('.tmp')
    write_json(temporary, value)
    temporary.replace(path)


_INPUT_REGISTRY = _TOKENIZER = None
_DESCRIPTIONS = {}


def initialize_inputs(registry_path, tokenizer):
    global _INPUT_REGISTRY, _TOKENIZER, _DESCRIPTIONS
    torch.set_num_threads(1)
    _INPUT_REGISTRY = AllenRegistry(registry_path)
    _TOKENIZER = SimpleNamespace(**tokenizer)
    _DESCRIPTIONS = {}


def prepare_batch(task):
    dataset, session, offset, bounds = task
    key = dataset, session
    if key not in _DESCRIPTIONS:
        # Bound worker metadata memory over hundreds of recordings.
        if len(_DESCRIPTIONS) >= 4:
            _DESCRIPTIONS.clear()
        _DESCRIPTIONS[key] = _INPUT_REGISTRY.describe(*key)
    desc = _DESCRIPTIONS[key]
    tokens, counts = [], []
    for start, end in bounds:
        data = _INPUT_REGISTRY.window(*key, start, end, desc)
        tokens.append(NuCLR.tokenize(_TOKENIZER, data))
        counts.append(np.bincount(data.spikes.unit_index, minlength=len(desc['rows'])))
    # NumPy transport avoids torch shared-memory file descriptor limits.
    return offset, {k: v.numpy() for k, v in collate(tokens).items()}, np.stack(counts)


def bounded_batches(pool, tasks, prefetch):
    pending, iterator = deque(), iter(tasks)
    for _ in range(prefetch):
        task = next(iterator, None)
        if task is None:
            break
        pending.append(pool.submit(prepare_batch, task))
    while pending:
        result = pending.popleft().result()
        task = next(iterator, None)
        if task is not None:
            pending.append(pool.submit(prepare_batch, task))
        yield result


def write_batch(handle, total, offset, embeddings, rates):
    if 'windows' in handle:
        handle['windows'][offset:offset+len(embeddings)] = embeddings
        handle['window_firing_rate_hz'][offset:offset+len(embeddings)] = rates
    # Preserve the reference extractor's chronological float64 reduction order.
    for values in embeddings:
        total += values


def validate_shard(folder):
    marker = json.loads((folder/'complete.json').read_text())
    for name, checksum in marker['files'].items():
        if file_digest(folder/name) != checksum:
            raise ValueError(f'Corrupt resumable shard: {folder/name}')
    return marker['summary']


def sampling_domains(config, registry, selection):
    """Validate an optional audited domain for every selected recording."""
    if not config.get('sampling_manifest'):
        return None, None
    path = Path(config['sampling_manifest'])
    record = json.loads(path.read_text())
    domains = {}
    for session in record['sessions']:
        key = session['dataset_id'], session['session_id']
        if key in domains:
            raise ValueError(f'Duplicate sampling domain: {key}')
        bounds = np.asarray(session['intervals'], dtype=float)
        if (bounds.ndim != 2 or bounds.shape[1] != 2 or not len(bounds)
                or not np.isfinite(bounds).all() or np.any(bounds[:, 1] <= bounds[:, 0])
                or np.any(bounds[1:, 0] < bounds[:-1, 1])):
            raise ValueError(f'Invalid sampling intervals: {key}')
        source = registry.describe(*key)['intervals']
        if any(not any(a <= start and end <= b for a, b in source) for start, end in bounds):
            raise ValueError(f'Sampling domain leaves source domain: {key}')
        domains[key] = bounds.tolist()
    expected = {(s['dataset_id'], s['session_id']) for s in selection}
    if set(domains) != expected:
        raise ValueError('Sampling manifest must cover exactly the selected sessions')
    return domains, {'sha256': file_digest(path), 'protocol': record}


def extract_many(config, *, device='cuda', workers=12, batch_windows=16, max_batch_units=12000,
                 extra_means=None, checkpoint_store=None):
    """Produce ordinary ArtifactStore collections; only complete sessions are reused."""
    if config.get('output', 'unit_mean') not in ('both', 'unit_mean'):
        raise ValueError("output must be both or unit_mean")
    if min(workers, batch_windows, max_batch_units) < 1:
        raise ValueError('Worker and batch limits must be positive')
    if device == 'cuda' and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise RuntimeError('An allocated bf16-capable GPU is required')
    torch.set_num_threads(2)
    store = ArtifactStore(config.get('store', 'artifacts'))
    root = working_path(config['work_directory'], root=store.root)
    root.mkdir(parents=True, exist_ok=True)
    with (root/'runner.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _extract_locked(config, store, root, device, workers, batch_windows, max_batch_units,
                               extra_means=extra_means, checkpoint_store=checkpoint_store)


def _extract_locked(config, store, root, device, workers, batch_windows, max_batch_units,
                    session_queue=None, worker_root=None, extra_means=None, checkpoint_store=None):
    started = time.monotonic()
    status_root = worker_root or root
    registry = AllenRegistry(config['registry'])
    selection = expand_selection(registry, config['datasets'])
    domains, sampling = sampling_domains(config, registry, selection)
    if extra_means is not None and (config.get('output', 'unit_mean') != 'unit_mean'
                                    or not config.get('extra_means_recipe')):
        raise ValueError('Additional means require a declared recipe and unit_mean mode')
    sources = [registry.fingerprint(dataset, [s['session_id'] for s in selection if s['dataset_id'] == dataset])
               for dataset in sorted({s['dataset_id'] for s in selection})]
    implementation = implementation_stamp()
    entries, tokenizer = [], None
    labels = [item['label'] for item in config['checkpoints']]
    if not labels or len(set(labels)) != len(labels):
        raise ValueError('Checkpoint labels must be nonempty and unique')
    for item in config['checkpoints']:
        # A transferred checkpoint is read directly from its immutable inbox. Never
        # register new artifacts there or deserialize a path before verifying its ID.
        inputs = checkpoint_store or store
        cid = item.get('checkpoint_id')
        if checkpoint_store is not None and not cid:
            raise ValueError('A read-only checkpoint store requires a published ID')
        path = inputs.resolve_path(item['path'])
        if cid is not None and inputs.checkpoint_path(cid) != path:
            raise ValueError(f"Checkpoint artifact does not match requested path: {item['label']}")
        raw = torch.load(path, map_location='cpu', weights_only=False)
        actual_epoch = int(raw['epoch']) + 1
        if actual_epoch != item['epoch']:
            raise ValueError(f"Wrong epoch for {item['label']}: {actual_epoch}")
        if checkpoint_store is not None and (
                raw['cfg']['seed'] != item['seed'] or raw['run_id'] != item['run_id']
                or raw['train_step'] != item['train_step']):
            raise ValueError('Transferred checkpoint payload has a different seed, run or step')
        del raw
        # Parallel GPU workers register the same immutable checkpoints. Serialize
        # registration so ArtifactStore's exclusive publication locks cannot race.
        with (root/'checkpoint-registration.lock').open('a') as registration_lock:
            fcntl.flock(registration_lock, fcntl.LOCK_EX)
            cid = cid or store.checkpoint_id_for_path(item['path'])
            if cid is None:
                cid = store.register_checkpoint(item['path'], {
                    'run_directory': str(Path(item['path']).resolve().parents[2]),
                    'completed_epochs': actual_epoch, 'family': item['family'],
                }, item['label'])
        model = NuCLR.from_pretrained(inputs.checkpoint_path(cid)).float().eval()
        if model.rate_separation != item['rate_separation']:
            raise ValueError(f"Wrong model variant for {item['label']}")
        spec = {k: getattr(model, k) for k in
                ('ctx_duration', 'bin_size', 'num_latents', 'bins_per_latent')}
        if tokenizer is not None and spec != tokenizer:
            raise ValueError('Shared input preparation requires identical tokenization')
        tokenizer = spec
        step = config.get('step_seconds', model.ctx_duration)
        list(windows([], model.ctx_duration, step, config.get('max_windows_per_session')))
        recipe = {'operation': 'extract_multi_v1', 'checkpoint_id': cid, 'sources': sources,
                  'selection': selection, 'window': {'duration_seconds': model.ctx_duration,
                  'step_seconds': step, 'max_windows_per_session': config.get('max_windows_per_session'),
                  'order': 'chronological'}, 'population': 'all_source_units_grouped_by_probe_no_dropout',
                  'representation': 'encoder', 'normalization': 'none', 'output': config.get('output', 'unit_mean'),
                  'device': device, 'dtype': 'bfloat16' if device == 'cuda' else config.get('cpu_dtype', 'float32'),
                  'batch_windows': batch_windows, 'max_batch_units': max_batch_units,
                  'inference': inference_policy(device, config.get('cpu_dtype', 'float32')), 'implementation': implementation}
        if sampling is not None:
            recipe['sampling'] = sampling
        if extra_means is not None:
            recipe['extra_means'] = config['extra_means_recipe']
        if config.get('cover_interval_end', False):
            recipe['window']['cover_interval_end'] = True
        if model.rate_separation:
            recipe['embedding_layout'] = {'rate_coordinate': 0, 'rate_target': 'window_firing_rate_hz',
                                          'content_coordinates': list(range(1, model.emb_dim))}
        aid = store.identity('collections', recipe)
        entry = dict(item, checkpoint_id=cid, collection_id=aid, recipe=recipe,
                     model=prepare_inference(model.to(device), device, config.get('cpu_dtype', 'float32')), dimension=model.emb_dim, summary=[])
        entries.append(entry)
    plan = {'collections': [{k: e[k] for k in ('label', 'checkpoint_id', 'collection_id', 'recipe')}
                            for e in entries]}
    if (status_root/'plan.json').exists() and json.loads((status_root/'plan.json').read_text()) != plan:
        raise ValueError('Extraction plan changed; use a new work directory')
    atomic_json(status_root/'plan.json', plan)
    resume = config.get('resume_paired')
    if resume is not None:
        from src.artifacts.ram_input import prefetch
        from src.artifacts.resume_ot_eval import adopt
        if (session_queue is not None or domains is not None or extra_means is None
                or config.get('max_windows_per_session') or config.get('cover_interval_end')):
            raise ValueError("Paired resume requires complete standard probe windows")
        summaries = adopt(resume['root'], root, plan, selection, resume['source'], resume['driver'])
        if any(s['dataset_id'] in config['extra_means_recipe']['datasets'] for s in selection[len(summaries):]):
            raise ValueError("All stimulus means must already be verified")
        for entry in entries:
            entry['summary'].extend(summaries)
        atomic_json(status_root/'adopted.json', dict(pairs=len(summaries), **resume))
        print(f"OT_RESUME verified_pairs={len(summaries)}", flush=True)
    print(f"START checkpoints={len(entries)} sessions={len(selection)} device={device} workers={workers}", flush=True)
    context = mp.get_context('spawn')
    completed_windows = 0
    with ProcessPoolExecutor(max_workers=workers, mp_context=context, initializer=initialize_inputs,
                             initargs=(config['registry'], tokenizer)) as pool, \
            ThreadPoolExecutor(max_workers=1) as writer:
        numbers = range(len(selection)) if session_queue is None else iter(session_queue.get, None)
        prepared = ((i, None, False) for i in numbers)
        if resume is not None:
            prepared = prefetch(pool, selection, len(summaries), workers, tokenizer['ctx_duration'],
                                step, batch_windows, max_batch_units)
        previous = time.monotonic()
        for number, ready, checked in prepared:
            waiting = time.monotonic() - previous
            forward = 0.
            selected = selection[number]
            dataset, session = selected['dataset_id'], selected['session_id']
            shard_name = f'session-{number:05d}'
            desc = registry.describe(dataset, session) if ready is None else ready[0]
            units = len(desc['rows'])
            intervals = domains[(dataset, session)] if domains is not None else desc['intervals']
            bounds = list(windows(intervals, tokenizer['ctx_duration'], step,
                                  config.get('max_windows_per_session'),
                                  cover_end=config.get('cover_interval_end', False)))
            if units < 2 or not bounds:
                raise ValueError(f'Empty session or too few units: {dataset}/{session}')
            summary = dict(selected, shard=shard_name, units=units, windows=len(bounds))
            active = []
            for entry in entries:
                folder = root/entry['collection_id']/shard_name
                if folder.exists():
                    if validate_shard(folder) != summary:
                        raise ValueError('Resumed shard metadata mismatch')
                else:
                    active.append(entry)
                entry['summary'].append(summary)
            if not active:
                print(f'RESUMED session={number+1}/{len(selection)} {dataset}/{session}', flush=True)
                continue
            groups = extra_means(registry, dataset, session, desc, bounds) if extra_means else None
            grid = groups.bounds if groups is not None else bounds
            if ready is not None:
                if grid != ready[1]:
                    raise ValueError("Prefetched grid mismatch")
                if checked:
                    print(f"OT_INPUT {dataset} " + ("disk" if ready[2] is None else "RAM parity passed"),
                          flush=True)
            size = min(batch_windows, max(1, max_batch_units//units))
            tasks = [(dataset, session, offset, grid[offset:offset+size])
                     for offset in range(0, len(grid), size)]
            pending_writes = deque()
            counts_total = np.zeros(units, dtype=np.int64)
            with ExitStack() as stack:
                outputs = []
                for entry in active:
                    folder = root/entry['collection_id']/shard_name
                    partial = folder.with_name(folder.name+'.partial')
                    if partial.exists():
                        shutil.rmtree(partial)
                    partial.mkdir(parents=True)
                    handle = stack.enter_context(h5py.File(partial/'embeddings.h5', 'w'))
                    if config.get('output', 'unit_mean') == 'both':
                        handle.create_dataset('windows', (len(bounds), units, entry['dimension']), dtype='float32',
                                              chunks=(1, min(units, 256), entry['dimension']), compression='lzf')
                        handle.create_dataset('window_firing_rate_hz', (len(bounds), units), dtype='float64')
                    outputs.append((entry, folder, partial, handle, np.zeros((units, entry['dimension']), np.float64)))
                try:
                    batches = (ready[2] if ready is not None and ready[2] is not None
                               else bounded_batches(pool, tasks, max(2, 2*workers)))
                    for offset, arrays, counts in batches:
                        inference_start = time.monotonic()
                        tokens = {k: torch.from_numpy(v).to(device) for k, v in arrays.items()}
                        keep = groups.keep[offset:offset+len(counts)] if groups is not None else slice(None)
                        counts_total += counts[keep].sum(axis=0)
                        rates = counts/tokenizer['ctx_duration']
                        for entry, folder, partial, handle, total in outputs:
                            z = forward_windows(entry['model'], tokens, len(counts), units, device)
                            if groups is not None:
                                pending_writes.append(writer.submit(groups.add, entry['label'], offset, z, total))
                            else:
                                pending_writes.append(writer.submit(write_batch, handle, total, offset, z, rates))
                            if len(pending_writes) >= 2:
                                pending_writes.popleft().result()
                        completed_windows += len(counts)*len(active)
                        forward += time.monotonic() - inference_start
                        if offset == 0 or offset//size % 20 == 0:
                            atomic_json(status_root/'progress.json', dict(session=number+1, sessions=len(selection),
                                dataset=dataset, session_id=session, window=offset+len(counts), windows=len(grid),
                                finished_sessions=len(entries[0]['summary'])-1,
                                checkpoint_window_evaluations=completed_windows,
                                elapsed_seconds=time.monotonic()-started))
                finally:
                    # Never close an HDF5 file while the writer still owns it.
                    for future in pending_writes:
                        future.result()
                for entry, folder, partial, handle, total in outputs:
                    if groups is not None:
                        groups.save(entry['label'], handle)
                    handle.create_dataset('unit_mean', data=(total/len(bounds)).astype(np.float32))
                    handle.create_dataset('observation_count', data=np.full(units, len(bounds), np.int64))
                    handle.flush()
                    os.fsync(handle.id.get_vfd_handle())
            for entry, folder, partial, handle, total in outputs:
                rows = [dict(row, split=selected['split'],
                             firing_rate_hz=float(count/(len(bounds)*tokenizer['ctx_duration'])))
                        for row, count in zip(desc['rows'], counts_total)]
                write_json(partial/'units.json', rows)
                write_json(partial/'windows.json', [dict(index=i, start=a, end=b) for i, (a, b) in enumerate(bounds)])
                write_json(partial/'complete.json', {'summary': summary,
                    'files': {name: file_digest(partial/name) for name in ('embeddings.h5', 'units.json', 'windows.json')}})
                partial.rename(folder)
            end = time.monotonic()
            timing = (f" input_wait={waiting:.3f} forward_and_copy={forward:.3f} "
                      f"other={end-previous-waiting-forward:.3f}" if ready is not None else "")
            previous = end
            print(f"SESSION {number+1}/{len(selection)} {dataset}/{session} units={units} windows={len(bounds)} "
                  f"checkpoints={len(active)} elapsed_minutes={(end-started)/60:.2f}" + timing, flush=True)
    after = [registry.fingerprint(s['dataset_id'], [f['session_id'] for f in s['files']]) for s in sources]
    if sampling is not None and file_digest(config['sampling_manifest']) != sampling['sha256']:
        raise RuntimeError('Sampling manifest changed during extraction')
    if after != sources or implementation_stamp() != implementation:
        raise RuntimeError('Sources or implementation changed during extraction; publication refused')
    if session_queue is not None:
        record = {'entries': [{k: entry[k] for k in
                  ('label', 'epoch', 'checkpoint_id', 'collection_id', 'recipe', 'dimension', 'summary')}
                  for entry in entries], 'elapsed_seconds': time.monotonic()-started}
        atomic_json(status_root/'completed.json', record)
        return record
    return publish_entries(store, root, entries, started, checkpoint_store=checkpoint_store)


def publish_entries(store, root, entries, started, *, checkpoint_store=None):
    """Publish complete session shards after the caller verifies their coverage."""
    published = []
    for entry in entries:
        (checkpoint_store or store).checkpoint_path(entry['checkpoint_id'])
        with store.build('collections', entry['recipe'], entry['label'],
                         [{'kind': 'checkpoints', 'id': entry['checkpoint_id']}]) as (stage, aid):
            if stage is not None:
                for summary in entry['summary']:
                    target = stage/summary['shard']
                    target.mkdir()
                    for name in ('embeddings.h5', 'units.json', 'windows.json'):
                        # Hard links publish without making a second full data copy.
                        os.link(root/aid/summary['shard']/name, target/name)
                write_json(stage/'index.json', {'sessions': entry['summary'], 'dimension': entry['dimension']})
        published.append(dict(label=entry['label'], epoch=entry['epoch'], collection_id=aid,
                              path=str(store.path('collections', aid).resolve())))
        atomic_json(root/'collections.json', published)
        print(f"PUBLISHED {entry['label']} {aid}", flush=True)
    atomic_json(root/'completed.json', {'collections': published, 'elapsed_seconds': time.monotonic()-started})
    return published
