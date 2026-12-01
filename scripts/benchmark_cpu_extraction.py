"""CPU-only, stratified extraction calibration. Run inside an existing Slurm step.

Diagnostic shards are not published embedding collections. Full-cohort times
are estimates from stratified samples, including loading, inference and writes.
"""
import argparse
from collections import Counter, defaultdict
import concurrent.futures
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import resource
import time


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def cpu_order():
    """Prefer distinct physical cores, strictly within the Slurm affinity mask."""
    first, siblings, seen = [], [], set()
    for cpu in sorted(os.sched_getaffinity(0)):
        topology = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
        key = ((topology/'physical_package_id').read_text().strip(),
               (topology/'core_id').read_text().strip())
        (siblings if key in seen else first).append(cpu)
        seen.add(key)
    return first + siblings, len(first)


def prepare(args):
    from src.datasets.allen_sessions import AllenRegistry, windows
    from src.models.unit_encoders.nuclr import NuCLR
    from src.artifacts.store import file_digest, implementation_stamp
    model = NuCLR.from_pretrained(args.checkpoint).float().eval()
    registry = AllenRegistry(args.registry)
    manifest = json.loads(Path(args.manifest).read_text())
    groups = defaultdict(list)
    for selection in manifest['partitions']['pretrain']:
        for session in selection['sessions']:
            desc = registry.describe(selection['dataset_id'], str(session))
            bounds = list(windows(desc['intervals'], model.ctx_duration, model.ctx_duration))
            if not bounds:
                raise ValueError(f'No windows for {session}')
            counts = Counter(row['probe_id'] for row in desc['rows'])
            groups[selection['dataset_id']].append(dict(
                dataset=selection['dataset_id'], session=str(session), units=len(desc['rows']),
                attention_cost=sum(n*n for n in counts.values()), bounds=bounds))
    rng = random.Random(args.seed)
    tasks, strata = [], {}
    for dataset, sessions in sorted(groups.items()):
        sessions.sort(key=lambda x: (x['attention_cost'], x['session']))
        for bin_index in range(4):
            group = sessions[len(sessions)*bin_index//4:len(sessions)*(bin_index+1)//4]
            key = f'{dataset}/{bin_index}'
            strata[key] = dict(dataset=dataset, sessions=len(group),
                               windows=sum(len(x['bounds']) for x in group))
            for _ in range(args.tasks_per_stratum):
                # PPS session sampling gives each eligible window equal marginal
                # probability within its stratum. Tasks can repeat across draws.
                session = rng.choices(group, weights=[len(x['bounds']) for x in group])[0]
                bounds = rng.sample(session['bounds'], min(args.windows_per_task, len(session['bounds'])))
                tasks.append(dict(id=len(tasks), stratum=key, dataset=dataset,
                                  session=session['session'], units=session['units'], bounds=bounds))
    rng.shuffle(tasks)
    result = dict(checkpoint=str(Path(args.checkpoint).resolve()), checkpoint_sha256=file_digest(args.checkpoint),
                  registry=str(Path(args.registry).resolve()), registry_sha256=file_digest(args.registry),
                  manifest=str(Path(args.manifest).resolve()), manifest_sha256=file_digest(args.manifest),
                  seed=args.seed, dtype='float32', model_dimension=model.emb_dim,
                  duration_seconds=model.ctx_duration, sessions=sum(map(len, groups.values())),
                  windows_per_checkpoint=sum(s['windows'] for s in strata.values()),
                  sampling='Four attention-cost strata per dataset; PPS sessions, uniformly sampled windows',
                  implementation=implementation_stamp(), tasks=tasks, strata=strata)
    save(Path(args.output)/'workload.json', result)
    print('PREPARED', result['sessions'], 'sessions;', len(tasks), 'sample tasks', flush=True)


_MODEL = _REGISTRY = _DESCRIPTIONS = _FOLDER = None


def initialize_worker(slots, ready, gate, workload, folder, warmup):
    global _MODEL, _REGISTRY, _DESCRIPTIONS, _FOLDER
    cpus = slots.get(timeout=30)
    os.sched_setaffinity(0, cpus)
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[key] = str(len(cpus))
    import torch
    from src.datasets.allen_sessions import AllenRegistry
    from src.models.unit_encoders.nuclr import NuCLR
    torch.set_num_threads(len(cpus))
    torch.set_num_interop_threads(1)
    _MODEL = NuCLR.from_pretrained(workload['checkpoint']).float().eval()
    _REGISTRY = AllenRegistry(workload['registry'])
    _DESCRIPTIONS, _FOLDER = {}, Path(folder)
    execute_task(dict(warmup, id=f'warmup-{os.getpid()}', bounds=warmup['bounds'][:1]))
    ready.put(dict(pid=os.getpid(), cpus=cpus))
    if not gate.wait(timeout=900):
        raise RuntimeError('Warmup barrier timed out')


def execute_task(task):
    import h5py
    import numpy as np
    import torch
    from torch_brain.batching import collate
    started = time.perf_counter()
    key = task['dataset'], task['session']
    if key not in _DESCRIPTIONS:
        _DESCRIPTIONS[key] = _REGISTRY.describe(*key)
    desc = _DESCRIPTIONS[key]
    final = _FOLDER/f"task-{task['id']}.h5"
    temporary = final.with_suffix('.partial')
    timings = Counter()
    with h5py.File(temporary, 'w') as out:
        shape = len(task['bounds']), len(desc['rows']), _MODEL.emb_dim
        embeddings = out.create_dataset('windows', shape=shape, dtype='float32',
            chunks=(1, min(shape[1], 256), shape[2]), compression='lzf')
        rates = out.create_dataset('window_firing_rate_hz', shape=shape[:2], dtype='float64')
        total = np.zeros(shape[1:], dtype=np.float64)
        for index, (start, end) in enumerate(task['bounds']):
            now = time.perf_counter()
            data = _REGISTRY.window(*key, start, end, desc)
            counts = np.bincount(data.spikes.unit_index, minlength=shape[1])
            tokens = collate([_MODEL.tokenize(data)])
            timings['read_tokenize_seconds'] += time.perf_counter()-now
            now = time.perf_counter()
            with torch.inference_mode():
                z = _MODEL(**tokens).float().numpy()
            if z.shape != shape[1:] or not np.isfinite(z).all():
                raise ValueError('Invalid embedding shape or nonfinite output')
            timings['inference_seconds'] += time.perf_counter()-now
            now = time.perf_counter()
            embeddings[index], rates[index] = z, counts/(end-start)
            total += z
            timings['write_seconds'] += time.perf_counter()-now
        out.create_dataset('unit_mean', data=(total/shape[0]).astype(np.float32))
        out.create_dataset('bounds', data=task['bounds'])
        out.attrs['dataset'], out.attrs['session'] = key
        out.flush()
        os.fsync(out.id.get_vfd_handle())
    temporary.replace(final)
    return dict(id=task['id'], stratum=task['stratum'], windows=len(task['bounds']),
                seconds=time.perf_counter()-started, stages=dict(timings), pid=os.getpid(),
                worker_peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
                bytes=final.stat().st_size)


def run_pass(args):
    workload = json.loads((Path(args.output)/'workload.json').read_text())
    from src.artifacts.store import file_digest
    for key in ('checkpoint', 'registry', 'manifest'):
        if file_digest(workload[key]) != workload[key+'_sha256']:
            raise RuntimeError(f'{key} changed since preparation')
    cpus, physical = cpu_order()
    if args.cpus > int(os.environ['SLURM_CPUS_PER_TASK']) or args.cpus > len(cpus):
        raise ValueError('Requested CPU budget exceeds this step')
    if args.cpus % args.threads:
        raise ValueError('Threads must divide CPU budget')
    workers = args.cpus//args.threads
    folder = Path(args.output)/f'cpu{args.cpus}-threads{args.threads}-repeat{args.repeat}'
    folder.mkdir(exist_ok=False)
    context = mp.get_context('spawn')
    slots, ready, gate = context.Queue(), context.Queue(), context.Event()
    for index in range(workers):
        slots.put(cpus[index*args.threads:(index+1)*args.threads])
    started = time.perf_counter()
    warmup = sorted(workload['tasks'], key=lambda x:x['units'])[len(workload['tasks'])//2]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=context,
            initializer=initialize_worker,
            initargs=(slots, ready, gate, workload, str(folder), warmup)) as pool:
        futures = [pool.submit(execute_task, task) for task in workload['tasks']]
        try:
            identities = [ready.get(timeout=900) for _ in range(workers)]
        finally:
            gate.set()
        startup_seconds = time.perf_counter()-started
        timed = time.perf_counter()
        rows = []
        for future in concurrent.futures.as_completed(futures):
            rows.append(future.result())
        wall_seconds = time.perf_counter()-timed
    if {r['id'] for r in rows} != {t['id'] for t in workload['tasks']}:
        raise RuntimeError('Incomplete extraction pass')
    busy = sum(r['seconds'] for r in rows)
    effective_parallelism = busy/wall_seconds
    by_dataset = Counter()
    for key, stratum in workload['strata'].items():
        selected = [r for r in rows if r['stratum'] == key]
        seconds_per_window = sum(r['seconds'] for r in selected)/sum(r['windows'] for r in selected)
        by_dataset[stratum['dataset']] += seconds_per_window*stratum['windows']/effective_parallelism
    memory = {}
    for row in rows:
        memory[row['pid']] = max(memory.get(row['pid'], 0), row['worker_peak_rss_gib'])
    report = dict(cpus=args.cpus, threads=args.threads, workers=workers, repeat=args.repeat,
        node=os.uname().nodename, job_id=os.environ['SLURM_JOB_ID'], physical_cores_in_mask=physical,
        cpu_model=next((line.split(':', 1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                        if line.startswith('model name')), 'unknown'),
        worker_affinities=identities, startup_seconds=startup_seconds, measured_seconds=wall_seconds,
        windows=sum(r['windows'] for r in rows),
        windows_per_second=sum(r['windows'] for r in rows)/wall_seconds,
        estimated_full_checkpoint_hours=sum(by_dataset.values())/3600,
        estimated_dataset_hours={key:value/3600 for key,value in by_dataset.items()},
        sum_worker_peak_rss_gib=sum(memory.values()), rows=rows,
        caveat='Stratified estimate, not a full extraction; warm filesystem cache possible; no cross-checkpoint input reuse.')
    save(folder/'result.json', report)
    print('PASS_COMPLETE', json.dumps({k:v for k,v in report.items() if k not in ('rows','worker_affinities')}), flush=True)


def summarize(args):
    import statistics
    import h5py
    import numpy as np
    root = Path(args.output)
    reports = [json.loads(path.read_text()) for path in sorted(root.glob('cpu*/result.json'))]
    expected = {(cpus, threads, repeat) for cpus in args.cpu_budgets
                for threads in (2, 4) for repeat in (1, 2)}
    actual = [(r['cpus'], r['threads'], r['repeat']) for r in reports]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError(f'Expected passes {sorted(expected)}, found {sorted(actual)}')
    # Compare the same low-, medium- and high-population inputs across all layouts.
    tasks = sorted(json.loads((root/'workload.json').read_text())['tasks'], key=lambda t:t['units'])
    checked = [tasks[i]['id'] for i in (0, len(tasks)//2, len(tasks)-1)]
    folders = sorted(root.glob('cpu*/result.json'))
    for task in checked:
        with h5py.File(folders[0].parent/f'task-{task}.h5') as handle:
            expected = handle['windows'][:]
        for path in folders[1:]:
            with h5py.File(path.parent/f'task-{task}.h5') as handle:
                np.testing.assert_allclose(handle['windows'][:], expected, rtol=1e-4, atol=1e-5)
    settings = []
    for cpus in args.cpu_budgets:
        for threads in (2, 4):
            selected = [r for r in reports if r['cpus'] == cpus and r['threads'] == threads]
            settings.append(dict(cpus=cpus, threads=threads, workers=cpus//threads,
                median_windows_per_second=statistics.median(r['windows_per_second'] for r in selected),
                estimated_hours_per_checkpoint=statistics.median(r['estimated_full_checkpoint_hours'] for r in selected),
                estimated_hours_for_ten_without_input_reuse=10*statistics.median(r['estimated_full_checkpoint_hours'] for r in selected),
                estimates_by_repeat=[r['estimated_full_checkpoint_hours'] for r in selected]))
    save(root/'summary.json', dict(settings=settings, parity_tasks=checked,
                                  checkpoint_count=1, actual_full_cohort_extraction=False))
    print(json.dumps(settings, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare', 'pass', 'summarize'))
    parser.add_argument('--output', required=True)
    parser.add_argument('--checkpoint')
    parser.add_argument('--registry', default='configs/registries/parcc_allen_full_non_opto_ibl.json')
    parser.add_argument('--manifest', default='configs/splits/allen_full_non_opto_ibl_all.json')
    parser.add_argument('--tasks-per-stratum', type=int, default=8)
    parser.add_argument('--windows-per-task', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--cpus', type=int)
    parser.add_argument('--cpu-budgets', type=int, nargs='+', choices=(16, 32, 64), default=[32, 64],
                        help='CPU budgets required for a complete summary')
    parser.add_argument('--threads', type=int)
    parser.add_argument('--repeat', type=int)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        raise RuntimeError('Requires a step in an existing allocation; never run on a login node')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    if args.tasks_per_stratum < 1 or args.windows_per_task < 1:
        parser.error('Sample sizes must be positive')
    if args.mode == 'prepare':
        if not args.checkpoint:
            parser.error('prepare requires --checkpoint')
        Path(args.output).mkdir(parents=True, exist_ok=False)
        prepare(args)
    elif args.mode == 'pass':
        if args.cpus not in (16, 32, 64) or args.threads not in (2, 4) or args.repeat not in (1, 2):
            parser.error('pass requires CPU budget 16/32/64, threads 2/4 and repeat 1/2')
        run_pass(args)
    else:
        summarize(args)


if __name__ == '__main__':
    main()
