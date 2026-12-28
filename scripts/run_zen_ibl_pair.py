"""Run IBL seeds 43 and 44 serially within one time-limited GPU allocation.

Only the newly requested points are trained. Each seed gets its own output
directory. A budget stop leaves individual verified scores and an explicit
list of remaining fits, without marking the scientific comparison complete.
"""
import argparse
import json
import os
from pathlib import Path
import re
import time

from scripts import run_zen_progress as grid
from src.artifacts.lifecycle import atomic_json

SEEDS = (43, 44)


def cli(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('output-dir', 'artifact-root', 'data-root', 'package'):
        p.add_argument('--' + key, required=True, type=Path)
    p.add_argument('--ibl-ccf', required=True)
    p.add_argument('--checkpoint', action='append', nargs=3, required=True,
                   metavar=('SEED-LABEL', 'CHECKPOINT_ID', 'SHA256'))
    args = p.parse_args(argv)
    expected = {f'{s}-{k}' for s in SEEDS for k in grid.required(grid.selections(s))[1]}
    if (len(args.checkpoint) != len(expected) or {k for k, _, _ in args.checkpoint} != expected
            or len({cid for _, cid, _ in args.checkpoint}) != len(expected)
            or not all(re.fullmatch('[0-9a-f]{64}', h) for _, cid, sha in args.checkpoint for h in (cid, sha))):
        p.error('Expected one pinned checkpoint per requested seed and epoch')
    return args


def seed_args(args, seed):
    root = args.package / 'artifacts' / 'checkpoints'
    cmd = ['--seed', str(seed), '--output-dir', str(args.output_dir / f'seed-{seed}'),
           '--artifact-root', str(args.artifact_root), '--data-root', str(args.data_root),
           '--ibl-ccf', args.ibl_ccf]
    for key, cid, sha in args.checkpoint:
        prefix, label = key.split('-', 1)
        if prefix == str(seed):
            cmd.extend(['--checkpoint', label, cid, str(root / cid / 'checkpoint.pt'), sha])
    return grid.cli(cmd)


def run(args, finish_by_unix):
    pending = [[s, label, task, ccf] for s in SEEDS for label in grid.selections(s)['ibl']
               for task in grid.TASKS['ibl'] for ccf in (False, True)]
    status = dict(state='running', current=None, total=len(pending), remaining=pending,
                  finish_by_unix=finish_by_unix)
    report = args.output_dir / 'ibl-progress.json'
    if report.exists() or any((args.output_dir / f'seed-{s}').exists() for s in SEEDS):
        raise FileExistsError('A fresh job output directory is required')

    def update(**changes):
        status.update(updated_unix=int(time.time()), verified_fits=status['total'] - len(pending), **changes)
        atomic_json(report, status)
        print(f"{status['state']} | seed {status['current']} | {len(pending)} fits remaining", flush=True)

    update()
    try:
        for seed in SEEDS:
            if finish_by_unix - time.time() < 90 * 60:
                update(state='time_budget_reached', current=None)
                return
            job = seed_args(args, seed)
            update(current=seed)
            try:
                grid.run(job, finish_by_unix=finish_by_unix)
            finally:
                # A later failure must not hide fits already verified by the sweep.
                queue = job.output_dir / 'progress' / 'ibl' / 'sweep' / 'queue-status.json'
                if queue.exists():
                    for row in json.loads(queue.read_text())['completed']:
                        pending.remove([seed, row['label'], row['task'], row['ccf']])
            state = json.loads((job.output_dir / 'progress' / 'status.json').read_text())['state']
            if state == 'time_budget_reached':
                update(state=state, current=None)
                return
            if state != 'completed' or any(s == seed for s, *_ in pending):
                raise ValueError(f'Incomplete IBL grid for seed {seed}')
            update(current=None)
        update(state='completed')
    except Exception as exc:
        update(state='failed', error=str(exc))
        raise


if __name__ == '__main__':
    # Limit to this 48 h allocation even if Slurm omits the end timestamp.
    now = int(time.time())
    end = int(os.getenv('SLURM_JOB_END_TIME', '0')) or now + 48 * 3600
    run(cli(), min(end, now + 48 * 3600) - 15 * 60)
