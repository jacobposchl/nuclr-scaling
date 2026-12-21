"""Benchmark one-at-a-time versus shared multi-checkpoint ZEN VB reward extraction.

Both arms run the production CLI (``scripts/extract_zen_vb_reward.py``) end to end
with identical inputs, batch limits and loader workers. Each arm writes to its own
scratch artifact store, so neither can reuse the other's shards or collections.
Checkpoints enter the scratch stores as hard links of their verified payloads; the
source stores are only read.

After timing, every collection is verified (coverage, windows, guard, lineage) and
compared by unit ID: shared versus serial, and both versus any historical
reference collection supplied.
"""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

import h5py
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from scripts.run_zen_vb_ccf import stage_environment
from src.artifacts.lifecycle import atomic_json
from src.artifacts.store import ArtifactStore

REGISTRY = 'configs/registries/zen_vb_reward.json'
# Production queue settings (scripts/run_zen_vb_epoch_queue.py and run_zen_joint_vb.py).
EXTRACT_ARGS = ['--local', '--batch-windows', '8', '--max-batch-units', '6000', '--gpu-memory-fraction', '.9']
COLLECTION_BYTES = 160 * 2**20


def link_checkpoint(source, target, cid):
    """Expose one self-contained checkpoint in a scratch store without copying bytes."""
    source_store, target_store = ArtifactStore(source), ArtifactStore(target)
    origin = source_store.path('checkpoints', cid)
    if not json.loads((origin / 'reference.json').read_text()).get('relative'):
        raise ValueError(f'Expected a self-contained checkpoint: {cid}')
    source_store.checkpoint_path(cid)  # Verifies the manifest and payload hashes.
    destination = target_store.path('checkpoints', cid)
    for path in sorted(origin.rglob('*')):
        if path.is_symlink():
            raise ValueError(f'Unexpected symlink in checkpoint: {path}')
        relative = destination / path.relative_to(origin)
        if path.is_dir():
            relative.mkdir(parents=True, exist_ok=True)
        else:
            relative.parent.mkdir(parents=True, exist_ok=True)
            os.link(path, relative)
    target_store.checkpoint_path(cid)


def python_environment(inductor, python_include):
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               TORCHINDUCTOR_CACHE_DIR=str(inductor), PYTHONDONTWRITEBYTECODE='1')
    if python_include is not None:
        header = (python_include / 'patchlevel.h').read_text()
        for field, number in zip(('MAJOR', 'MINOR'), sys.version_info[:2]):
            if not re.search(rf'^#define\s+PY_{field}_VERSION\s+{number}\b', header, re.M):
                raise ValueError('Python development headers do not match the interpreter')
        if not (python_include / 'Python.h').is_file():
            raise ValueError('Missing Python.h')
        env['CPATH'] = os.pathsep.join(filter(None, (str(python_include), env.get('CPATH'))))
    return env


class GPUSampler:
    """Record GPU utilization once per second while a timed command runs."""

    def __init__(self, path):
        self.path = path

    def __enter__(self):
        self.handle = self.path.open('w')
        self.process = subprocess.Popen(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used',
                                         '--format=csv,noheader,nounits', '-l', '1'], stdout=self.handle)
        return self

    def __exit__(self, *error):
        self.process.terminate()
        self.process.wait()
        self.handle.close()

    def summary(self):
        rows = [[float(v) for v in line.split(',')] for line in self.path.read_text().splitlines() if line.strip()]
        if not rows:
            return {}
        values = np.asarray(rows)
        return dict(samples=len(rows), mean_utilization_percent=float(values[:, 0].mean()),
                    max_memory_mib=float(values[:, 1].max()))


def run_timed(label, command, env, log, gpu_log):
    print(f'{label}: {" ".join(command)}', flush=True)
    with stage_environment() as base, GPUSampler(gpu_log) as sampler, log.open('x') as stream:
        # Keep the short socket directory chosen for deep Eden job folders.
        merged = dict(env, **({'TMPDIR': base['TMPDIR']} if base.get('TMPDIR') else {}))
        started = time.perf_counter()
        result = subprocess.run(command, cwd=PROJECT, env=merged, stdout=stream, stderr=subprocess.STDOUT)
        elapsed = time.perf_counter() - started
    if result.returncode:
        raise RuntimeError(f'{label} exited {result.returncode}; see {log}')
    loop = [float(m) for m in re.findall(r'elapsed_minutes=([0-9.]+)', log.read_text())]
    record = dict(label=label, wall_seconds=elapsed, extraction_loop_seconds=60 * loop[-1] if loop else None,
                  gpu=sampler.summary(), log=str(log))
    print(json.dumps(record), flush=True)
    return record


def extraction_config(store, work, checkpoints):
    config = dict(registry=REGISTRY, store=str(store), work_directory=str(work), reward_protocol='change_aligned',
                  encoder_cohort='vb_only')
    if len(checkpoints) == 1:
        [item] = checkpoints
        config.update(checkpoint_id=item['checkpoint_id'], epoch=item['epoch'], label=item['label'])
    else:
        config['checkpoints'] = [{k: item[k] for k in ('checkpoint_id', 'epoch', 'label')} for item in checkpoints]
    return config


def produced(work):
    return {entry['label']: entry['collection_id'] for entry in json.loads((work / 'collections.json').read_text())}


def read_collection(store, cid):
    root = ArtifactStore(store).path('collections', cid)
    index = json.loads((root / 'index.json').read_text())
    sessions = {}
    for session in index['sessions']:
        shard = root / session['shard']
        rows = json.loads((shard / 'units.json').read_text())
        with h5py.File(shard / 'embeddings.h5', 'r') as handle:
            means, counts = handle['unit_mean'][:], handle['observation_count'][:]
        sessions[session['session_id']] = dict(
            rows={r['unit_uid']: r for r in rows}, order=[r['unit_uid'] for r in rows], means=means,
            counts=counts, windows=json.loads((shard / 'windows.json').read_text()))
    return sessions


def compare(actual, expected, compare_rows=True):
    """Compare unit means by unit ID; report bitwise identity and the largest deviations."""
    if set(actual) != set(expected):
        raise ValueError('Collections cover different recordings')
    units = identical = 0
    max_abs = max_rel = 0.
    min_cos = 1.
    problems = []
    for session in sorted(actual):
        a, b = actual[session], expected[session]
        if set(a['order']) != set(b['order']) or len(a['order']) != len(set(a['order'])):
            raise ValueError(f'Unit identities differ: {session}')
        if a['windows'] != b['windows']:
            problems.append(f'windows:{session}')
        index = {uid: i for i, uid in enumerate(b['order'])}
        order = [index[uid] for uid in a['order']]
        x, y = a['means'], b['means'][order]
        if not np.array_equal(a['counts'], b['counts'][order]):
            problems.append(f'observation_count:{session}')
        if compare_rows and any(a['rows'][uid] != b['rows'][uid] for uid in a['order']):
            problems.append(f'unit_rows:{session}')
        same = np.all(x.view(np.uint32) == y.view(np.uint32), axis=1)
        identical += int(same.sum())
        units += len(same)
        diff = np.abs(x.astype(np.float64) - y.astype(np.float64))
        max_abs = max(max_abs, float(diff.max()))
        scale = np.maximum(np.abs(y.astype(np.float64)), np.finfo(np.float32).tiny)
        max_rel = max(max_rel, float((diff / scale).max()))
        norms = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
        cos = (x.astype(np.float64) * y).sum(axis=1) / np.where(norms > 0, norms, 1.)
        min_cos = min(min_cos, float(cos.min()))
    return dict(units=units, bitwise_identical_units=identical, bitwise_identical=identical == units,
                max_abs_error=max_abs, max_relative_error=max_rel, min_unit_cosine=min_cos,
                metadata_mismatches=problems)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--checkpoint', nargs=4, action='append', required=True,
                        metavar=('SOURCE_STORE', 'CHECKPOINT_ID', 'EPOCH', 'LABEL'))
    parser.add_argument('--reference', nargs=2, action='append', default=[],
                        metavar=('CHECKPOINT_ID', 'COLLECTION_ID'), help='Historical serial collection')
    parser.add_argument('--reference-store', type=Path)
    parser.add_argument('--python-include', type=Path)
    parser.add_argument('--workers', type=int, default=4, help='Loader workers for both arms')
    parser.add_argument('--expect', nargs=4, type=int, metavar=('SESSIONS', 'UNITS', 'WINDOWS', 'OBSERVATIONS'))
    args = parser.parse_args()
    checkpoints = [dict(source=Path(s), checkpoint_id=c, epoch=int(e), label=l) for s, c, e, l in args.checkpoint]
    if len({c['checkpoint_id'] for c in checkpoints}) != len(checkpoints) or len(checkpoints) < 2:
        parser.error('Expected at least two distinct checkpoints')
    if args.reference and args.reference_store is None:
        parser.error('--reference requires --reference-store')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    status = dict(started=datetime.now(timezone.utc).isoformat(), workers=args.workers,
                  extract_args=EXTRACT_ARGS, checkpoints=[{k: str(v) for k, v in c.items()} for c in checkpoints])

    def save():
        atomic_json(output / 'benchmark.json', status)

    try:
        apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True)
        if apps.strip():
            raise RuntimeError(f'GPU is busy: {apps.strip()}')
        free = shutil.disk_usage(output).free
        needed = 2 * len(checkpoints) * COLLECTION_BYTES + 8 * 2**30
        status['free_bytes_before'] = free
        if free < needed:
            raise RuntimeError(f'Need {needed} free bytes, found {free}')
        env = python_environment(output / 'inductor', args.python_include)
        arms = {name: output / name / 'artifacts' for name in ('serial', 'shared')}
        for store in arms.values():
            for item in checkpoints:
                link_checkpoint(item['source'], store, item['checkpoint_id'])

        # Untimed cache control: read each recording and checkpoint once, then compile
        # the inference kernels in a separate scratch store shared by neither arm.
        from src.datasets.allen_sessions import AllenRegistry
        from src.decoding.vb_protocol import recording_splits
        registry = AllenRegistry(REGISTRY)
        splits, _ = recording_splits()
        paths = [registry.path('allen_visual_behavior', s) for ids in splits.values() for s in ids]
        paths += [ArtifactStore(arms['serial']).checkpoint_path(c['checkpoint_id'], verify=False) for c in checkpoints]
        started = time.perf_counter()
        for path in paths:
            with open(path, 'rb') as stream:
                while stream.read(16 * 2**20):
                    pass
        status['cache_warmup'] = dict(files=len(paths), seconds=time.perf_counter() - started)
        warm_store = output / 'warmup' / 'artifacts'
        link_checkpoint(checkpoints[0]['source'], warm_store, checkpoints[0]['checkpoint_id'])
        warm_config = output / 'warmup' / 'warmup.json'
        atomic_json(warm_config, dict(registry=REGISTRY, store=str(warm_store), output='unit_mean',
            work_directory=str(warm_store / '.working' / 'warmup'), step_seconds=10.,
            datasets=[dict(dataset_id='allen_visual_behavior', sessions=splits['test'][:2])],
            checkpoints=[dict(label='warmup', family='NuCLR', epoch=checkpoints[0]['epoch'], rate_separation=False,
                              checkpoint_id=checkpoints[0]['checkpoint_id'],
                              path=str(ArtifactStore(warm_store).checkpoint_path(checkpoints[0]['checkpoint_id'])))]))
        warm = [sys.executable, '-u', '-c',
                'import json,sys; sys.path.insert(0, "."); from src.artifacts.multi_extract import extract_many;'
                f'extract_many(json.load(open({str(warm_config)!r})), workers={args.workers}, batch_windows=8, '
                'max_batch_units=6000)']
        status['compile_warmup'] = run_timed('warmup', warm, env, output / 'warmup' / 'warmup.log',
                                             output / 'warmup' / 'gpu.csv')
        save()

        timings = status['serial'] = []
        for item in checkpoints:
            work = arms['serial'] / '.working' / f"e{item['epoch']}-{item['checkpoint_id'][:12]}"
            work.mkdir(parents=True)
            config = work.with_suffix('.json')
            atomic_json(config, extraction_config(arms['serial'], work, [item]))
            timings.append(run_timed(f"serial {item['label']}", [sys.executable, '-u', 'scripts/extract_zen_vb_reward.py',
                '--config', str(config), '--workers', str(args.workers), *EXTRACT_ARGS], env,
                work.with_suffix('.log'), work.with_suffix('.gpu.csv')))
            timings[-1]['collections'] = produced(work)
            save()
        work = arms['shared'] / '.working' / 'all'
        work.mkdir(parents=True)
        config = work.with_suffix('.json')
        atomic_json(config, extraction_config(arms['shared'], work, checkpoints))
        status['shared'] = run_timed('shared', [sys.executable, '-u', 'scripts/extract_zen_vb_reward.py',
            '--config', str(config), '--workers', str(args.workers), *EXTRACT_ARGS], env,
            work.with_suffix('.log'), work.with_suffix('.gpu.csv'))
        status['shared']['collections'] = produced(work)
        serial_seconds = sum(t['wall_seconds'] for t in timings)
        status['speed'] = dict(serial_wall_seconds=serial_seconds, shared_wall_seconds=status['shared']['wall_seconds'],
            speedup=serial_seconds / status['shared']['wall_seconds'],
            serial_seconds_per_checkpoint=serial_seconds / len(checkpoints),
            shared_seconds_per_checkpoint=status['shared']['wall_seconds'] / len(checkpoints))
        save()

        # Correctness: identical recipes, verified coverage/guards, and vectors by unit ID.
        serial_ids = {label: cid for t in timings for label, cid in t['collections'].items()}
        shared_ids = status['shared']['collections']
        references = dict(args.reference)
        results = status['comparisons'] = []
        for item in checkpoints:
            label = item['label']
            stores = {name: ArtifactStore(store) for name, store in arms.items()}
            recipes = {name: stores[name].read('collections', ids[label])['recipe']
                       for name, ids in (('serial', serial_ids), ('shared', shared_ids))}
            verified = {}
            for name, ids in (('serial', serial_ids), ('shared', shared_ids)):
                files = list(arms[name].glob(f'.working/**/{ids[label]}.json')) + [
                    p for p in arms[name].glob('.working/*/verification.json')
                    if json.loads(p.read_text())['collection_id'] == ids[label]]
                if len(files) != 1:
                    raise ValueError(f'Missing verification for {name} {label}')
                verified[name] = json.loads(files[0].read_text())
            serial = read_collection(arms['serial'], serial_ids[label])
            shared = read_collection(arms['shared'], shared_ids[label])
            result = dict(label=label, checkpoint_id=item['checkpoint_id'], serial_collection=serial_ids[label],
                          shared_collection=shared_ids[label], same_collection_id=serial_ids[label] == shared_ids[label],
                          same_recipe=recipes['serial'] == recipes['shared'], verification=verified['shared'],
                          shared_vs_serial=compare(shared, serial))
            for key in ('sessions', 'units', 'embedding_windows', 'neuron_window_observations', 'decoder_recordings',
                        'minimum_test_gap_seconds', 'encoder_train_step'):
                if verified['serial'][key] != verified['shared'][key]:
                    raise ValueError(f'Verification differs for {label}: {key}')
            if args.expect:
                observed = [verified['shared'][k] for k in ('sessions', 'units', 'embedding_windows',
                                                            'neuron_window_observations')]
                result['expected_totals'] = observed == args.expect
            if item['checkpoint_id'] in references:
                reference_store = ArtifactStore(args.reference_store)
                manifest = reference_store.read('collections', references[item['checkpoint_id']])
                if manifest['recipe']['checkpoint_id'] != item['checkpoint_id']:
                    raise ValueError(f'Reference collection has a different parent: {label}')
                historical = manifest['recipe']['sampling']['protocol']
                current = recipes['shared']['sampling']['protocol']
                result['reference_collection'] = references[item['checkpoint_id']]
                result['reference_protocol_identical'] = historical == current
                result['reference_sessions_identical'] = historical['sessions'] == current['sessions']
                result['shared_vs_reference'] = compare(shared, read_collection(args.reference_store,
                                                        references[item['checkpoint_id']]))
            results.append(result)
            save()
        status['passed'] = all(
            r['same_recipe'] and r['shared_vs_serial']['bitwise_identical']
            and not r['shared_vs_serial']['metadata_mismatches'] and r.get('expected_totals', True)
            and (('shared_vs_reference' not in r) or (r['reference_sessions_identical']
                 and not r['shared_vs_reference']['metadata_mismatches']))
            for r in results)
        status['finished'] = datetime.now(timezone.utc).isoformat()
        status['free_bytes_after'] = shutil.disk_usage(output).free
        save()
        print(json.dumps(dict(passed=status['passed'], speed=status['speed']), indent=2), flush=True)
        if not status['passed']:
            raise SystemExit('Shared extraction did not reproduce the serial outputs')
    except BaseException as error:
        status.update(failed=True, error=repr(error))
        save()
        raise


if __name__ == '__main__':
    main()
