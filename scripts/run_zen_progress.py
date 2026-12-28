"""Run the remaining ZEN progress points in a fresh directory on one GPU.

Pass a pinned input for each selected trained checkpoint and the final models
used to reconstruct the common zero-step control. No interpolation or fitting
at an existing point. The per-dataset runners retain every recording score.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from src.artifacts.lifecycle import atomic_json
from src.artifacts.store import ArtifactStore, file_digest
from src.utils.run_resources import check_free_storage

ROOT = Path(__file__).resolve().parents[1]
FINAL = {'vb': 112, 'ibl': 50, 'joint': 41}
TASKS = {'vb': ('reward', 'running_speed'), 'ibl': ('whisker', 'wheel_speed', 'reward')}
UPDATES = {'vb': 448, 'ibl': 1110, 'joint': 3658}


def selections(seed):
    """The first seed has prior single-IBL 20/50/80% and joint E20 scores."""
    init = f'init-s{seed}'
    if seed == 42:
        return {'vb': [init, 'vb-e55', 'vb-e85', 'joint-e10', 'joint-e20', 'joint-e31'],
                'ibl': [init, 'joint-e10', 'joint-e31']}
    if seed in (43, 44):
        return {'ibl': [init, 'ibl-e10', 'ibl-e25', 'ibl-e40', 'joint-e10', 'joint-e20', 'joint-e31']}
    raise ValueError('Unexpected pretraining seed')


def required(plan):
    parents = [f'{m}-e{FINAL[m]}' for m in [*plan, 'joint']]
    trained = {k for labels in plan.values() for k in labels if not k.startswith('init-')}
    return parents, trained | set(parents)


def verify_input(label, cid, path, sha, seed):
    model, epoch = label.split('-e')
    path = Path(path).resolve(strict=True)
    root = next(p for p in path.parents if p.name == 'checkpoints')
    store = ArtifactStore(root.parent)
    recipe = store.read('checkpoints', cid, verify=False)['recipe']
    meta = recipe['training']
    # The historical IBL E50 manifest lacks the resolved training config.
    if (meta['completed_epochs'] != int(epoch) or meta['family'] != 'NuCLR'
            or meta.get('config', {}).get('seed', seed) != seed
            or meta.get('train_step', int(epoch) * UPDATES[model]) != int(epoch) * UPDATES[model]
            or recipe['checkpoint_sha256'] != sha or file_digest(path) != sha):
        raise ValueError(f'Checkpoint does not match {label} at seed {seed}')
    return cid, path, sha


def cli(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, choices=(42, 43, 44), required=True)
    for name in ('output-dir', 'artifact-root', 'data-root'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--ibl-ccf', required=True)
    p.add_argument('--vb-ccf')
    p.add_argument('--checkpoint', action='append', nargs=4, required=True,
                   metavar=('LABEL', 'ID', 'PATH', 'SHA256'))
    a = p.parse_args(argv)
    plan = selections(a.seed)
    keys = [r[0] for r in a.checkpoint]
    if len(set(keys)) != len(keys) or set(keys) != required(plan)[1]:
        p.error('Provide exactly the planned checkpoint inputs once each')
    if ('vb' in plan) != bool(a.vb_ccf):
        p.error('Supply VB CCF only for the VB comparisons')
    return a


def run(a, *, finish_by_unix=None):
    import torch
    from scripts.zen_initial_control import make_control

    if torch.cuda.device_count() != 1:
        raise RuntimeError('Expose one GPU for serial ZEN training')
    out = a.output_dir.resolve() / 'progress'
    out.mkdir(parents=True, exist_ok=False)
    plan = selections(a.seed)
    control = f'init-s{a.seed}'
    store = ArtifactStore(a.artifact_root.resolve())
    state = dict(seed=a.seed, decoder_seed=42, plan=plan, finished=[], failed=[],
                 state='checking inputs', total=sum(len(v)*2*len(TASKS[k]) for k, v in plan.items()))

    def update(**changes):
        state.update(changes)
        atomic_json(out / 'status.json', state)

    update()
    try:
        check_free_storage(out, 3)
        for dataset in plan:
            store.read('analyses', getattr(a, dataset + '_ccf'), verify=True)
        entries = {row[0]: verify_input(*row, seed=a.seed) for row in a.checkpoint}
        parents, _ = required(plan)
        update(state='reconstructing initialization')
        entries[control] = make_control(out / 'control', a.seed, [entries[p] for p in parents])
        sources = {k: dict(checkpoint_id=cid, path=str(path), sha256=sha)
                   for k, (cid, path, sha) in entries.items()}
        atomic_json(out / 'sources.json', sources)

        for dataset, labels in plan.items():
            check_free_storage(out, 2)
            target = out / dataset
            command = [sys.executable, '-u', '-m', 'scripts.' + (
                'run_zen_vb_progress' if dataset == 'vb' else 'run_zen_ibl_sweep'),
                '--artifact-root', str(store.root), '--data-root', str(a.data_root.resolve(strict=True)),
                '--output-dir', str(target), '--ccf-artifact', getattr(a, dataset + '_ccf')]
            if dataset == 'ibl':
                command.append('--metrics-only')
                if finish_by_unix is not None:
                    command.extend(['--finish-by-unix', str(finish_by_unix)])
            for label in labels:
                cid, path, sha = entries[label]
                command.extend(['--checkpoint', label, cid, str(path), sha])
            update(state='running', current=dataset)
            print(f'Starting {dataset} comparisons', flush=True)
            # A failed dataset does not invalidate the other independent task family.
            try:
                subprocess.run(command, cwd=ROOT, check=True)
                status = json.loads((target / 'sweep' / 'queue-status.json').read_text())
                expected = {(k, t, flag) for k in labels for t in TASKS[dataset] for flag in (False, True)}
                actual = [(r['label'], r['task'], r['ccf']) for r in status['completed']]
                if status['state'] == 'time_budget_reached' and finish_by_unix is not None:
                    if len(actual) != len(set(actual)) or not set(actual) < expected:
                        raise ValueError('Invalid partial result grid')
                    update(state='time_budget_reached', current=None, verified_fits=len(actual))
                    return
                if status['state'] != 'completed' or len(actual) != len(expected) or set(actual) != expected:
                    raise ValueError(f'Incomplete {dataset} result grid')
            except (subprocess.CalledProcessError, ValueError, KeyError) as error:
                state['failed'].append(dict(dataset=dataset, error=str(error)))
                update(current=None)
                continue
            state['finished'].append(dataset)
            update(current=None)
        if state['failed']:
            raise RuntimeError(f"Check failed comparisons: {state['failed']}")
        update(state='completed')
    except Exception as error:
        update(state='failed', error=str(error))
        raise


if __name__ == '__main__':
    run(cli())
