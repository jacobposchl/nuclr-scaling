"""Dynamically distribute complete sessions across GPUs, sharing inputs per GPU."""

from contextlib import redirect_stderr, redirect_stdout
import fcntl
import json
import multiprocessing as mp
import os
from pathlib import Path
import time
import traceback

from src.artifacts.collections import expand_selection
from src.artifacts.multi_extract import (
    _extract_locked, atomic_json, publish_entries, validate_shard,
)
from src.artifacts.store import ArtifactStore, implementation_stamp
from src.artifacts.lifecycle import working_path
from src.datasets.allen_sessions import AllenRegistry


def _worker(rank, config, device, workers, batch_windows, max_batch_units, queue, inputs=None):
    import torch

    root = working_path(config['work_directory'], root=config.get('store', 'artifacts'))
    worker_root = root/'workers'/str(rank)
    worker_root.mkdir(parents=True, exist_ok=True)
    with (worker_root/'run.log').open('a', buffering=1) as log, \
            redirect_stdout(log), redirect_stderr(log):
        try:
            if device == 'cuda':
                torch.cuda.set_device(rank)
                if not torch.cuda.is_bf16_supported():
                    raise RuntimeError('Each extraction GPU must support BF16')
            torch.set_num_threads(2)
            _extract_locked(config, ArtifactStore(config.get('store', 'artifacts'), inputs=inputs), root,
                            device, workers, batch_windows, max_batch_units,
                            session_queue=queue, worker_root=worker_root)
        except BaseException:
            traceback.print_exc()
            raise


def merge_workers(config, worker_roots, started, *, inputs=None):
    """Require identical recipes and exactly-once, checksum-valid session coverage."""
    root = working_path(config['work_directory'], root=config.get('store', 'artifacts'))
    store = ArtifactStore(config.get('store', 'artifacts'), inputs=inputs)
    registry = AllenRegistry(config['registry'])
    selection = expand_selection(registry, config['datasets'])
    records = [json.loads((path/'completed.json').read_text()) for path in worker_roots]
    plans = [json.loads((path/'plan.json').read_text()) for path in worker_roots]
    if any(plan != plans[0] for plan in plans):
        raise ValueError('GPU workers produced different extraction recipes')
    expected = {f'session-{i:05d}': selected for i, selected in enumerate(selection)}
    entries = []
    for index, original in enumerate(records[0]['entries']):
        entry = dict(original, summary=[])
        seen = set()
        for record in records:
            other = record['entries'][index]
            if {k: v for k, v in other.items() if k != 'summary'} != {
                    k: v for k, v in original.items() if k != 'summary'}:
                raise ValueError('Worker checkpoint metadata disagree')
            for summary in other['summary']:
                shard = summary['shard']
                if shard in seen or shard not in expected:
                    raise ValueError(f'Duplicate or unexpected session: {shard}')
                if any(summary[k] != v for k, v in expected[shard].items()):
                    raise ValueError(f'Session identity or split mismatch: {shard}')
                if validate_shard(root/entry['collection_id']/shard) != summary:
                    raise ValueError(f'Session summary mismatch: {shard}')
                seen.add(shard)
                entry['summary'].append(summary)
        if seen != set(expected):
            raise ValueError('Missing sessions; refusing partial collection publication')
        entry['summary'].sort(key=lambda row: row['shard'])
        sources = entry['recipe']['sources']
        after = [registry.fingerprint(s['dataset_id'], [f['session_id'] for f in s['files']])
                 for s in sources]
        if after != sources or implementation_stamp() != entry['recipe']['implementation']:
            raise RuntimeError('Sources or implementation changed before publication')
        entries.append(entry)
    atomic_json(root/'plan.json', plans[0])
    return publish_entries(store, root, entries, started)


def extract_many_parallel(config, *, inputs=None, gpu_count=4, workers=12, batch_windows=64,
                          max_batch_units=48000, device='cuda'):
    import torch

    if min(gpu_count, workers, batch_windows, max_batch_units) < 1:
        raise ValueError('GPU, worker and batch limits must be positive')
    if config.get('output', 'unit_mean') not in ('both', 'unit_mean'):
        raise ValueError('Output must be both or unit_mean')
    if device == 'cuda' and torch.cuda.device_count() != gpu_count:
        raise RuntimeError(f'Expected exactly {gpu_count} allocated GPUs')
    root = working_path(config['work_directory'], root=config.get('store', 'artifacts'))
    root.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with (root/'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        settings = dict(config=config, gpu_count=gpu_count, workers=workers,
                        batch_windows=batch_windows, max_batch_units=max_batch_units,
                        device=device, implementation=implementation_stamp())
        if (root/'parallel_plan.json').exists():
            if json.loads((root/'parallel_plan.json').read_text()) != settings:
                raise ValueError('Parallel extraction plan changed; use a new work directory')
        atomic_json(root/'parallel_plan.json', settings)
        selection = expand_selection(AllenRegistry(config['registry']), config['datasets'])
        context = mp.get_context('spawn')
        queue = context.Queue()
        # Evaluation outputs are prepared first; all sessions use the same
        # canonical shard numbering regardless of worker assignment or resume.
        order = sorted(range(len(selection)), key=lambda i: selection[i]['split'] != 'eval')
        for number in order:
            queue.put(number)
        for _ in range(gpu_count):
            queue.put(None)
        processes = []
        try:
            for rank in range(gpu_count):
                process = context.Process(target=_worker, args=(
                    rank, config, device, workers, batch_windows, max_batch_units, queue, inputs))
                process.start()
                processes.append(process)
            while any(process.is_alive() for process in processes):
                failures = [p.exitcode for p in processes if p.exitcode not in (None, 0)]
                if failures:
                    raise RuntimeError(f'Extraction worker failed: {failures}; see workers/*/run.log')
                atomic_json(root/'status.json', dict(state='extracting', job_id=os.getenv('SLURM_JOB_ID'),
                    step_id=os.getenv('SLURM_STEP_ID'), gpus=gpu_count, checkpoints=len(config['checkpoints']),
                    sessions=len(selection), worker_pids=[p.pid for p in processes],
                    elapsed_seconds=time.monotonic()-started))
                time.sleep(2)
            for process in processes:
                process.join()
            if any(process.exitcode != 0 for process in processes):
                raise RuntimeError('Extraction worker failed; see workers/*/run.log')
            atomic_json(root/'status.json', dict(state='verifying_and_publishing',
                job_id=os.getenv('SLURM_JOB_ID'), step_id=os.getenv('SLURM_STEP_ID')))
            result = merge_workers(config, [root/'workers'/str(rank) for rank in range(gpu_count)], started, inputs=inputs)
            atomic_json(root/'status.json', dict(state='completed', collections=len(result),
                sessions=len(selection), elapsed_seconds=time.monotonic()-started))
            return result
        except BaseException as error:
            atomic_json(root/'status.json', dict(state='failed', error=str(error),
                elapsed_seconds=time.monotonic()-started))
            raise
        finally:
            for process in processes:
                if process.is_alive():
                    process.terminate()
            for process in processes:
                process.join(timeout=10)
            queue.close()
            queue.cancel_join_thread()
