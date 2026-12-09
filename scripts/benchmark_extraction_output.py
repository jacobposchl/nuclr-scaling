"""Compare exhaustive window export against streaming means in an allocation."""
import argparse
from collections import Counter
import gc
import json
import os
from pathlib import Path
import statistics
import time

import h5py
import numpy as np
import torch

import src.artifacts.multi_extract as extraction
import src.artifacts.store as storage


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--reference-index', type=Path, required=True)
    parser.add_argument('--previous', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--expected-job-id', required=True, help='Existing user-authorized allocation')
    args = parser.parse_args()
    assert os.environ.get('SLURM_JOB_ID') == args.expected_job_id and os.environ.get('SLURM_STEP_ID')
    assert int(os.environ['SLURM_CPUS_PER_TASK']) == 6
    config = json.loads(args.config.read_text())
    cohort = json.loads(args.reference_index.read_text())['sessions']
    old_plan = json.loads((args.previous/'plan.json').read_text())
    selected = []
    workload, remaining = Counter(), Counter()
    remaining_sessions = Counter()
    for row in cohort:
        workload[row['dataset_id']] += row['units'] * row['windows']
        complete = all((args.previous/c['collection_id']/row['shard']/'complete.json').is_file()
                       for c in old_plan['collections'])
        if not complete:
            remaining[row['dataset_id']] += row['units'] * row['windows']
            remaining_sessions[row['dataset_id']] += 1
    for dataset in sorted(workload):
        rows = sorted((r for r in cohort if r['dataset_id'] == dataset), key=lambda r: r['units'])
        selected.append(rows[len(rows)//2])
    args.output.mkdir(parents=True, exist_ok=False)
    trials, baseline = [], None
    for trial_number, mode in enumerate(('both', 'unit_mean', 'unit_mean', 'both'), 1):
        trial_root = args.output/f'trial-{trial_number}-{mode}'
        recipe = dict(config, output=mode, max_windows_per_session=128,
                      work_directory=str(trial_root), store=str(trial_root/'store'),
                      datasets=[dict(dataset_id=r['dataset_id'], sessions=[r['session_id']]) for r in selected])
        gc.collect()
        torch.cuda.empty_cache()
        events, commits, publication_hashes = {}, Counter(), []
        original_atomic, original_write, original_digest = extraction.atomic_json, extraction.write_json, storage.file_digest
        def atomic(path, value):
            if Path(path).name == 'progress.json':
                key = value['dataset'], value['session_id']
                events.setdefault(key, {}).setdefault('first', dict(value, time=time.monotonic()))
            return original_atomic(path, value)
        def write(path, value):
            if Path(path).name == 'complete.json' and 'summary' in value:
                row = value['summary']
                key = row['dataset_id'], row['session_id']
                commits[key] += 1
                if commits[key] == len(config['checkpoints']):
                    events[key].update(done=time.monotonic(), summary=row)
            return original_write(path, value)
        def checksum(path):
            start = time.monotonic()
            value = original_digest(path)
            if Path(path).suffix == '.h5' and len(events) == 3 and all('done' in e for e in events.values()):
                publication_hashes.append(time.monotonic()-start)
            return value
        extraction.atomic_json, extraction.write_json, storage.file_digest = atomic, write, checksum
        started = time.monotonic()
        print(f'BENCHMARK_START trial={trial_number} output={mode}', flush=True)
        try:
            collections = extraction.extract_many(recipe, workers=4, batch_windows=32, max_batch_units=24000)
        finally:
            extraction.atomic_json, extraction.write_json, storage.file_digest = original_atomic, original_write, original_digest
        elapsed = time.monotonic()-started
        samples = []
        previous_done = None
        overheads = []
        for key, event in sorted(events.items()):
            row, first = event['summary'], event['first']
            tail_units = (row['windows']-first['window']) * row['units']
            rate = (event['done']-first['time']) / tail_units
            assert rate > 0
            samples.append(dict(dataset_id=row['dataset_id'], units=row['units'], windows=row['windows'],
                                seconds_per_neuron_window=rate, tail_seconds=event['done']-first['time']))
            if previous_done is not None:
                overheads.append(max(0., first['time']-previous_done-first['window']*row['units']*rate))
            previous_done = event['done']
        per_session = statistics.median(overheads)
        sample_units = sum(r['units']*r['windows'] for r in samples)
        hash_rate = sum(publication_hashes)/sample_units
        estimate = sum(remaining[r['dataset_id']]*r['seconds_per_neuron_window'] for r in samples)
        estimate += per_session*sum(remaining_sessions.values()) + hash_rate*sum(workload.values())
        trial = dict(trial=trial_number, output=mode, elapsed_seconds=elapsed, samples=samples,
                     per_session_overhead_seconds=per_session,
                     publication_hash_seconds=sum(publication_hashes),
                     projected_remaining_hours=estimate/3600, collections=collections)
        if baseline is None:
            baseline = collections
        else:
            for source, actual in zip(baseline, collections):
                for session in ('session-00000', 'session-00001', 'session-00002'):
                    with h5py.File(Path(source['path'])/session/'embeddings.h5') as expected, \
                            h5py.File(Path(actual['path'])/session/'embeddings.h5') as measured:
                        for name in ('unit_mean', 'observation_count'):
                            np.testing.assert_array_equal(measured[name][:], expected[name][:])
                        if mode == 'unit_mean':
                            assert set(measured) == {'unit_mean', 'observation_count'}
        trials.append(trial)
        storage.write_json(args.output/'trials.json', trials)
        print('BENCHMARK_RESULT '+json.dumps({k:v for k,v in trial.items() if k != 'collections'}), flush=True)
    summary = dict(selected=selected, neuron_windows=dict(workload),
                   remaining_neuron_windows=dict(remaining), remaining_sessions=dict(remaining_sessions),
                   exact_means_verified=True,
                   caveat='Two trials per mode on one median-size recording per dataset; projection weights remaining neuron-window work by dataset and adds measured session/publication overhead. Excludes time to validate and reuse old shards.',
                   modes={mode:dict(median_trial_seconds=statistics.median(t['elapsed_seconds'] for t in trials if t['output']==mode),
                                    projected_remaining_hours=statistics.median(t['projected_remaining_hours'] for t in trials if t['output']==mode))
                          for mode in ('both','unit_mean')})
    a, b = summary['modes']['both'], summary['modes']['unit_mean']
    summary['projected_time_saved_minutes'] = 60*(a['projected_remaining_hours']-b['projected_remaining_hours'])
    summary['projected_speedup'] = a['projected_remaining_hours']/b['projected_remaining_hours']
    storage.write_json(args.output/'summary.json', summary)
    print('BENCHMARK_COMPLETE '+json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
