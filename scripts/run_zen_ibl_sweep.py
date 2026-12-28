"""Run the ZEN IBL comparisons serially on one GPU in a fresh output directory.

Each --cache gets CCF only. After those fits finish, extract every --checkpoint
once, then run each new cache without and with CCF. No retries or resumption.
With --metrics-only, process newly extracted caches one at a time and retain
the extraction audit and decoder scores without keeping cache or decoder weights.
"""
import argparse
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from time import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from scripts.run_zen_ibl_queue import TASKS, now, path_override
from src.artifacts.lifecycle import atomic_json
from src.artifacts.store import ArtifactStore, file_digest
from src.utils.run_resources import check_free_storage


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('output-dir', 'artifact-root', 'data-root'):
        p.add_argument('--' + name, required=True, type=Path)
    p.add_argument('--ccf-artifact', required=True)
    p.add_argument('--metrics-only', action='store_true',
                   help='Keep metrics and extraction audits only for new fits and caches')
    p.add_argument('--finish-by-unix', type=int,
                   help='UTC Unix deadline in seconds. Reserve 90 minutes before extracting and '
                        '75 before fitting. Running children are never interrupted.')
    p.add_argument('--tasks', choices=TASKS, nargs='+', default=TASKS)
    p.add_argument('--cache', action='append', nargs=4, default=[],
                   metavar=('LABEL', 'PATH', 'CACHE_SHA256', 'CHECKPOINT_SHA256'))
    p.add_argument('--checkpoint', action='append', nargs=4, default=[],
                   metavar=('LABEL', 'CHECKPOINT_ID', 'PATH', 'CHECKPOINT_SHA256'))
    args = p.parse_args(argv)
    labels = [item[0] for item in args.cache + args.checkpoint]
    if not labels or len(set(labels)) != len(labels) or any(
            not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', s) for s in labels):
        p.error('Provide at least one input with unique, path-safe labels')
    if len(set(args.tasks)) != len(args.tasks):
        p.error('Duplicate tasks')
    return args


def read(path):
    return json.loads(path.read_text())


def checkpoint_path(cid, path, sha):
    path = Path(path).resolve(strict=True)
    root = next(p for p in path.parents if p.name == 'checkpoints')
    if not re.fullmatch('[0-9a-f]{64}', cid):
        raise ValueError('Expected a checkpoint artifact ID')
    manifest = read(root / cid / 'manifest.json')
    if (manifest['id'] != cid or manifest['recipe']['checkpoint_sha256'] != sha
            or file_digest(path) != sha):
        raise ValueError(f'Checkpoint identity mismatch: {path}')
    return path


def verify_cache(path, checkpoint_sha, expected_sha=None):
    audit = read(path.with_suffix('.pt.json'))
    sha = file_digest(path)
    if (sha != audit['cache_sha256'] or (expected_sha is not None and sha != expected_sha)
            or audit['checkpoint_sha256'] != checkpoint_sha):
        raise ValueError(f'Cache provenance mismatch: {path}')
    meta = audit['meta']
    regimes = audit['regimes']
    if (audit['schema'] != 'bwb_v0.1.0' or audit['precision'] != 'bf16'
            or (meta['domains'], meta['window_length'], meta['step']) != ('train+val', 20, 10)
            or len(regimes['pretrain']['sessions']) != 391 or len(regimes['eval']['sessions']) != 29
            or regimes['eval']['missing_units'] != 0):
        raise ValueError(f'Unexpected IBL extraction protocol or coverage: {path}')
    return dict(path=str(path), sha256=sha, checkpoint_sha256=checkpoint_sha)


def train_command(args, cache, task, ccf, folder):
    config = 'train_zen_ibl_ccf' if ccf else 'train_zen_ibl'
    cmd = ['train.py', '--config-name', config, f'task={task}', 'unit_encoder=zen_ibl_cache',
           path_override('unit_encoder.embs_path', Path(cache['path'])),
           'zen_reference_behavior=true', 'dataset.schema=bwb_v0.1.0',
           path_override('data_root', args.data_root), path_override('artifact_root', args.artifact_root),
           path_override('output_dir', folder), 'seed=42', 'batch_size=512', 'num_workers=25',
           'num_epochs=30', 'early_stopping.patience=10', 'ckpt.every_n_epochs=null',
           '+ckpt.publish_best=false', 'ckpt.save_last=false', 'disable_pbar=true',
           'wandb.mode=offline', f'wandb.name=zen-ibl-{folder.name}-seed42']
    if args.metrics_only:
        cmd.append('+ckpt.metrics_only=true')
    if ccf:
        cmd.append(f'ccf.artifact_id={args.ccf_artifact}')
    return cmd


def verify_result(store, folder, cache, task, ccf_id, *, metrics_only=False):
    published = read(folder / 'published_results.json')
    rid, aid = published['run_id'], published['id']
    result = store.path('analyses', aid)
    recipe = store.read('analyses', aid, verify=True)['recipe']
    if (recipe['task'] != task or recipe['run_id'] != rid
            or recipe['embedding']['sha256'] != cache['sha256']):
        raise ValueError('Published decoder inputs differ from requested fit')
    anatomy = result / 'ccf.json'
    if anatomy.exists() != bool(ccf_id) or (ccf_id and (
            read(anatomy)['artifact_id'] != ccf_id or
            read(anatomy)['wavelengths_um'] != [32000, 16000, 8000, 4000, 2000, 1000, 500])):
        raise ValueError('Unexpected CCF settings')
    best = read(result / 'best.json')
    epoch = best['best_epoch_1based']
    completed = recipe['completed_epochs']
    weights = folder / 'checkpoints' / rid / 'best.pt'
    if not (1 <= epoch <= completed == min(30, epoch + 10)) or (
            not metrics_only and not weights.stat().st_size):
        raise ValueError('Missing best checkpoint or incomplete training')
    if metrics_only and any(weights.parent.glob('*.pt')):
        raise ValueError('Unexpected decoder weights in metrics-only mode')
    metric = 'binary_bacc' if task == 'reward' else 'r2'
    for split, n in [('val', 40), ('test', 29)]:
        scores = read(result / f'{split}_epoch_{epoch:03d}.json')['per_recording'][metric]
        if len(scores) != n or not math.isclose(sum(scores.values()) / n, best[f'best_{split}_metric'],
                                                rel_tol=0., abs_tol=1e-10):
            raise ValueError(f'Invalid selected {split} scores')
    return dict(run_id=rid, analysis_id=aid, completed_epochs=completed, best=best,
                best_checkpoint=None if metrics_only else str(weights))


def run(args):
    root = args.output_dir.resolve() / 'sweep'
    root.mkdir(parents=True, exist_ok=False)
    store = ArtifactStore(args.artifact_root)
    args.data_root = args.data_root.resolve(strict=True)
    args.artifact_root = store.root
    state = dict(state='running', started=now(), caches={}, completed=[],
                 total=len(args.tasks) * (len(args.cache) + 2 * len(args.checkpoint)))
    if args.metrics_only:
        state['metrics_only'] = True
    if args.finish_by_unix is not None:
        state['finish_by_unix'] = args.finish_by_unix

    class TimeBudgetReached(Exception):
        """Unwind any temporary cache before publishing a clean budget stop."""

    def check_budget(name, minutes):
        if args.finish_by_unix is not None:
            remaining = max(0, math.floor(args.finish_by_unix - time()))
            if remaining < minutes * 60:
                raise TimeBudgetReached(name, remaining, minutes * 60)

    def update(**changes):
        state.update(updated=now(), **changes)
        atomic_json(root / 'queue-status.json', state)

    def execute(name, command):
        update(current=name, command=command)
        print(f"{name}: {len(state['completed'])}/{state['total']} fits complete", flush=True)
        check_free_storage(root, 2)
        with (root / f'{name}.log').open('x') as log:
            subprocess.run([sys.executable, '-u', *command], cwd=PROJECT, check=True,
                           stdout=log, stderr=subprocess.STDOUT)

    def fit(label, ccf):
        cache = state['caches'][label]
        for task in args.tasks:
            name = f"{label}-{'ccf7' if ccf else 'plain'}-{task}"
            check_budget(name, 75)
            folder = root / 'fits' / name
            folder.mkdir(parents=True, exist_ok=False)
            execute(name, train_command(args, cache, task, ccf, folder))
            result = verify_result(store, folder, cache, task, args.ccf_artifact if ccf else None,
                                   metrics_only=args.metrics_only)
            state['completed'].append(dict(label=label, task=task, ccf=ccf, **result))
            update(current=None, command=None)

    def extract(label, cid, path, sha, folder):
        check_budget(f'extract-{label}', 90)
        out = folder / f'{label}.pt'
        execute(f'extract-{label}', ['scripts/extract_zen_ibl.py', str(path), '--out', str(out),
                '--data-root', str(args.data_root), '--schema', 'bwb_v0.1.0', '--step-frac', '0.5',
                '--precision', 'bf16', '--batch-size', '32', '--num-workers', '8'])
        if args.metrics_only:
            # Keep the original audit alongside the sweep even if a later fit fails.
            audit = root / 'caches' / f'{label}.pt.json'
            shutil.copyfile(out.with_suffix('.pt.json'), audit)
        cache = dict(checkpoint_id=cid, **verify_cache(out, sha))
        if args.metrics_only:
            cache.update(temporary=True, audit_path=str(audit), audit_sha256=file_digest(audit))
        state['caches'][label] = cache
        update(current=None, command=None)

    try:
        update(current='checking inputs')
        store.read('analyses', args.ccf_artifact, verify=True)
        for label, path, sha, ckpt_sha in args.cache:
            state['caches'][label] = verify_cache(Path(path).resolve(strict=True), ckpt_sha, sha)
        checkpoints = [(label, cid, checkpoint_path(cid, path, sha), sha)
                       for label, cid, path, sha in args.checkpoint]
        for label, *_ in args.cache:
            fit(label, True)
        caches = root / 'caches'
        if args.metrics_only:
            caches.mkdir()
            for label, cid, path, sha in checkpoints:
                with tempfile.TemporaryDirectory(dir=caches, prefix='temporary-') as tmp:
                    extract(label, cid, path, sha, Path(tmp))
                    fit(label, False)
                    fit(label, True)
        else:
            for label, cid, path, sha in checkpoints:
                extract(label, cid, path, sha, caches)
            for label, *_ in checkpoints:
                fit(label, False)
                fit(label, True)
        update(state='completed', current=None, command=None)
        print(f"Verified all {len(state['completed'])} fits", flush=True)
    except TimeBudgetReached as stop:
        name, remaining, required = stop.args
        reason = f'Stopped before {name}. Only {remaining} seconds remain and {required} are required.'
        update(state='time_budget_reached', current=None, command=None, next_operation=name,
               remaining_seconds=remaining, required_seconds=required, reason=reason)
        print(reason, flush=True)
    except BaseException as exc:
        update(state='failed', error=f'{type(exc).__name__}: {exc}')
        raise


if __name__ == '__main__':
    args = parse_args()
    import torch
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Expose exactly one GPU for the IBL sweep')
    run(args)
