"""Extract and decode VB reward for VB-only NuCLR pretraining seeds on the workstation.

``extract`` verifies the selected checkpoints in a received package, imports only
those weights (preserving their artifact IDs), and extracts one ZEN reward
collection per checkpoint in a single shared pass. ``fits`` then trains, for each
collection, one reference no-CCF decoder and one paired CCF decoder on the same
collection. Decoder seed, splits, batch, workers and schedule are the reference
settings; only the encoder checkpoint differs between pairs.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime, timezone

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from scripts.benchmark_zen_vb_extraction import python_environment
from scripts.run_zen_joint_vb import import_checkpoint
from scripts.run_zen_vb_ccf import run_pair, stage_environment, verify_source
from scripts.run_zen_vb_epoch_queue import publish_selected_checkpoint
from src.artifacts.lifecycle import atomic_json, working_path
from src.artifacts.store import ArtifactStore
from src.artifacts.zen_vb_extraction import check_encoder_split
from src.decoding.vb_protocol import recording_splits

REGISTRY = 'configs/registries/zen_vb_reward.json'
EXPECTED = dict(sessions=103, units=72370, embedding_windows=35063, neuron_window_observations=24462330,
                decoder_recordings={'train': 73, 'val': 15, 'test': 15})
DECODER_SEED = 42


def read(path):
    return json.loads(Path(path).read_text())


def label(seed, epoch):
    return f'NuCLR-VB10M-s{seed}-E{epoch}-ZEN-VB-reward-0.8s-pretest'


def check_package(package, checkpoints, steps_per_epoch):
    """Verify weights, run identity, schedule position and encoder split before any copy."""
    splits, _ = recording_splits()
    for item in checkpoints:
        package.checkpoint_path(item['checkpoint_id'])
        training = package.read('checkpoints', item['checkpoint_id'])['recipe']['training']
        if (training['run_id'] != item['run_id'] or training['completed_epochs'] != item['epoch']
                or training['train_step'] != item['epoch'] * steps_per_epoch):
            raise ValueError(f"Unexpected checkpoint for {item['label']}: {item['checkpoint_id']}")
        check_encoder_split(training['config']['data_provenance']['split_manifest']['partitions'], splits)
        item['train_step'] = training['train_step']
        print(f"Verified {item['label']} at step {training['train_step']}", flush=True)


def extract(args):
    store = ArtifactStore(args.artifact_root)
    package = ArtifactStore(args.package / 'artifacts')
    checkpoints = [dict(seed=int(s), run_id=r, epoch=int(e), checkpoint_id=c, label=label(s, e))
                   for s, r, e, c in args.checkpoint]
    keys = [(c['seed'], c['epoch']) for c in checkpoints]
    if len(set(keys)) != len(keys) or len({c['checkpoint_id'] for c in checkpoints}) != len(keys):
        raise ValueError('Expected distinct seed/epoch pairs and checkpoint IDs')
    if len({(c['seed'], c['run_id']) for c in checkpoints}) != len({c['seed'] for c in checkpoints}):
        raise ValueError('Each NuCLR seed must map to one training run')
    root = working_path(args.root, root=store.root)
    root.mkdir(parents=True, exist_ok=False)
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=PROJECT, text=True).strip()
    verify_source(commit)
    local_seeds = set(getattr(args, 'stored_seed', ()))
    if not local_seeds.issubset({c['seed'] for c in checkpoints}):
        raise ValueError('Each stored seed must have a requested checkpoint')
    local = [c for c in checkpoints if c['seed'] in local_seeds]
    received = [c for c in checkpoints if c['seed'] not in local_seeds]
    status = dict(stage='preflight', commit=commit, package=str(package.root),
                  stored_seeds=sorted(local_seeds), checkpoints=checkpoints)

    def update(**changes):
        status.update(changes, updated_at=datetime.now(timezone.utc).isoformat())
        atomic_json(root / 'status.json', status)

    update()
    try:
        if local:
            check_package(store, local, args.steps_per_epoch)
        check_package(package, received, args.steps_per_epoch)
        if shutil.disk_usage(store.root).free < 6 * 2**30:
            raise RuntimeError('Less than 6 GiB free before import and extraction')
        update(stage='import')
        with store.defer_checkpoint_catalog():
            for item in received:
                import_checkpoint(package, store, item['checkpoint_id'])
        for item in checkpoints:
            store.checkpoint_path(item['checkpoint_id'])
        work = root / 'extraction'
        config = root / 'extraction_request.json'
        atomic_json(config, dict(registry=REGISTRY, store=str(store.root), work_directory=str(work),
            reward_protocol='change_aligned', encoder_cohort='vb_only',
            checkpoints=[{k: c[k] for k in ('checkpoint_id', 'epoch', 'label', 'run_id', 'train_step')}
                         for c in checkpoints]))
        update(stage='extraction')
        env = python_environment(root / 'inductor', args.python_include)
        with stage_environment() as base, (root / 'extract.log').open('x') as log:
            env.update({'TMPDIR': base['TMPDIR']} if base.get('TMPDIR') else {})
            result = subprocess.run([sys.executable, '-u', 'scripts/extract_zen_vb_reward.py', '--config', str(config),
                '--local', '--workers', str(args.workers), '--batch-windows', '8', '--max-batch-units', '6000',
                '--gpu-memory-fraction', '.9'], cwd=PROJECT, env=env, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'Extraction exited {result.returncode}; see {root / "extract.log"}')
        produced = {entry['label']: entry['collection_id'] for entry in read(work / 'collections.json')}
        for item in checkpoints:
            collection = produced[item['label']]
            audit = read(work / 'verification' / f'{collection}.json')
            recipe = store.read('collections', collection)['recipe']
            if (recipe['checkpoint_id'] != item['checkpoint_id'] or audit['checkpoint_id'] != item['checkpoint_id']
                    or audit['encoder_train_step'] != item['train_step']
                    or any(audit[k] != v for k, v in EXPECTED.items()) or audit['missing_units']
                    or not audit['all_finite'] or not audit['verified_payload_hashes']
                    or audit['held_out_sessions'] != 15 or not audit['minimum_test_gap_seconds'] >= 20 - 1e-7):
                raise ValueError(f"Extraction audit failed for {item['label']}")
            item.update(collection_id=collection, minimum_test_gap_seconds=audit['minimum_test_gap_seconds'])
        atomic_json(root / 'collections.json', checkpoints)
        verify_source(commit)
        update(stage='complete', checkpoints=checkpoints)
        print(json.dumps(checkpoints, indent=2), flush=True)
    except BaseException as error:
        update(failed=True, error=repr(error))
        raise


def baseline(folder, store, data_root, item, *, link_selected=False):
    """Validate and train the reference no-CCF decoder on one collection."""
    def stage(name, command):
        with stage_environment() as env, (folder / f'{name}.log').open('x') as log:
            result = subprocess.run([sys.executable, '-u', *command], cwd=PROJECT, env=env,
                                    stdout=log, stderr=subprocess.STDOUT)
        (folder / f'{name}_exit_code').write_text(f'{result.returncode}\n')
        if result.returncode:
            raise RuntimeError(f'{name} exited {result.returncode}; see {log.name}')

    collection = item['collection_id']
    stage('validate', ['scripts/validate_zen_decoder.py', '--dataset', 'vb', '--task', 'reward', '--local',
                       '--collection-id', collection, '--data-root', data_root, '--artifact-root', str(store.root),
                       '--batch-size', '128', '--num-workers', '25', '--output', str(folder / 'validation')])
    audit = read(folder / 'validation/validation.json')
    expected = dict(status='passed', zen_reference_behavior=True, reward_protocol='change_aligned',
                    context_window=.8, batch_size=128, num_workers=25, persistent_workers=True,
                    split_counts=EXPECTED['decoder_recordings'])
    if (any(audit.get(k) != v for k, v in expected.items())
            or audit['embedding_source']['collection_id'] != collection
            or any(c['missing_units'] for c in audit['embedding_source']['coverage'].values())):
        raise ValueError(f"Invalid no-CCF validation for {item['label']}")
    stage('train', ['train.py', '--config-name', 'train_zen_vb', 'unit_encoder=zen_vb_collection',
                    f'unit_encoder.collection_id={collection}', f'data_root={data_root}',
                    f'artifact_root={store.root}', f'output_dir={folder}', f'seed={DECODER_SEED}', 'batch_size=128',
                    'micro_batch_size=null', 'num_workers=25', 'persistent_workers=true', 'disable_pbar=true',
                    'zen_reference_behavior=true', 'dataset.reward_protocol=change_aligned',
                    'dataset.context_window=0.8', 'progress_every_n_batches=10',
                    f"wandb.name=zen-vb-reward-nuclr-s{item['seed']}-e{item['epoch']}-zen-s{DECODER_SEED}-noccf",
                    'ckpt.every_n_epochs=null', 'ckpt.publish_best=false'])
    result = publish_selected_checkpoint(folder, str(store.root),
        f"ZEN VB reward NuCLR-VB10M s{item['seed']} E{item['epoch']} ZEN-s{DECODER_SEED} no-CCF selected decoder",
        link_selected=link_selected)
    (folder / 'exit_code').write_text('0\n')
    return result


def reused_baseline(store, seed, run_id, epoch, folder):
    """Describe a completed reference no-CCF fit whose CCF partner is still missing."""
    folder = Path(folder)
    if (folder / 'exit_code').read_text().strip() != '0':
        raise ValueError(f'Reused baseline did not complete: {folder}')
    published = read(folder / 'published_results.json')
    results = Path(published['path'])
    if published['id'] != results.name or results != store.path('analyses', published['id']):
        raise ValueError(f'Unexpected baseline analysis location: {folder}')
    store.read('analyses', published['id'])
    from omegaconf import OmegaConf
    config = OmegaConf.to_container(OmegaConf.load(results / 'config.yaml'), resolve=True)
    embedding = read(results / 'embeddings.json')
    collection = config['unit_encoder']['collection_id']
    training = store.read('checkpoints', embedding['recipe']['checkpoint_id'])['recipe']['training']
    protocol = store.read('collections', collection)['recipe']['sampling']['protocol']
    settings = dict(seed=DECODER_SEED, batch_size=128, num_workers=25, persistent_workers=True,
                    zen_reference_behavior=True, task='reward', ccf=None)
    if (any(config.get(k) != v for k, v in settings.items())
            or config['dataset'].get('reward_protocol') != 'change_aligned'
            or float(config['dataset'].get('context_window')) != .8
            or training.get('run_id') != run_id or training['completed_epochs'] != epoch
            or protocol['checkpoint_id'] != embedding['recipe']['checkpoint_id']
            or protocol['guard_seconds'] != 20.
            or read(results / 'protocol.json')['recording_counts'] != EXPECTED['decoder_recordings']):
        raise ValueError(f'Reused baseline does not match the reference settings: {folder}')
    best = read(results / 'best.json')
    return dict(seed=seed, run_id=run_id, epoch=epoch, checkpoint_id=embedding['recipe']['checkpoint_id'],
                train_step=training['train_step'], collection_id=collection, baseline=str(folder),
                reused_no_ccf=dict(run_id=published['run_id'], results=str(results),
                                   selected_decoder_epoch=best['best_epoch_1based'],
                                   validation_balanced_accuracy=best['best_val_metric'],
                                   test_balanced_accuracy=best['best_test_metric']))


def fits(args):
    # Local metrics only, as in the earlier reference and CCF decoders.
    os.environ['WANDB_MODE'] = 'disabled'
    if args.require_optimized:
        os.environ['ZEN_RUNTIME'] = 'optimized'
    store = ArtifactStore(args.artifact_root)
    entries = [dict(e, baseline=None) for e in read(args.collections)]
    entries += [reused_baseline(store, int(s), r, int(e), b) for s, r, e, b in args.ccf_only]
    keys = [(e['seed'], e['epoch']) for e in entries]
    if len(set(keys)) != len(keys) or len({e['collection_id'] for e in entries}) != len(entries):
        raise ValueError('Expected one distinct collection per seed and epoch')
    data_root = read(PROJECT / REGISTRY)['root']
    grid = [float(w) for w in args.ccf_wavelengths]
    tag = f'ccf{len(grid)}'
    store.read('analyses', args.ccf_artifact)
    root = working_path(args.root, root=store.root)
    root.mkdir(parents=True, exist_ok=True)
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=PROJECT, text=True).strip()
    verify_source(commit)
    for entry in entries:
        manifest = store.read('collections', entry['collection_id'])
        if (manifest['recipe']['checkpoint_id'] != entry['checkpoint_id']
                or manifest['recipe']['sampling']['protocol']['encoder_train_step'] != entry['train_step']):
            raise ValueError(f"Collection does not match its checkpoint: {entry['label']}")
    queue = root / 'queue.json'
    request = dict(commit=commit, collections=entries, ccf_artifact=args.ccf_artifact, ccf_wavelengths_um=grid,
                   decoder_seed=DECODER_SEED)
    if args.require_optimized:
        request['zen_runtime'] = 'optimized'
    if args.link_selected:
        request['link_selected'] = True
    if queue.exists() and {k: v for k, v in read(queue).items() if k != 'commit'} != \
            {k: v for k, v in request.items() if k != 'commit'}:
        raise ValueError('Queue request changed; choose a new root')
    atomic_json(queue, request)
    args.ccf_wavelengths = grid
    completed = read(root / 'completed.json') if (root / 'completed.json').exists() else []
    done = {(c['seed'], c['epoch']) for c in completed}
    for entry in entries:
        key = (entry['seed'], entry['epoch'])
        if key in done:
            print(f"Skipping completed pair s{key[0]} E{key[1]}", flush=True)
            continue
        verify_source(commit)
        if shutil.disk_usage(store.root).free < 4 * 2**30:
            raise RuntimeError('Less than 4 GiB free before the next pair')
        if entry['baseline'] is None:
            folder = root / f"s{entry['seed']}-e{entry['epoch']}"
            folder.mkdir()  # An incomplete earlier attempt must be inspected, never overwritten.
            print(f"s{entry['seed']} E{entry['epoch']}: no-CCF baseline", flush=True)
            plain = baseline(folder, store, data_root, entry, link_selected=args.link_selected)
        else:
            # Reuse the completed reference fit; only its CCF partner is new.
            folder = Path(entry['baseline'])
            plain = dict(entry['reused_no_ccf'], reused=True)
        analysis = read(folder / 'published_results.json')['id']
        print(f"s{entry['seed']} E{entry['epoch']}: CCF {len(grid)} bands", flush=True)
        pair = run_pair(args, root / f"pair-s{entry['seed']}-e{entry['epoch']}", folder, commit, entry['epoch'],
                        analysis, wandb_name=f"zen-vb-reward-nuclr-s{entry['seed']}-e{entry['epoch']}"
                        f"-zen-s{DECODER_SEED}-{tag}",
                        label=f"ZEN VB reward NuCLR-VB10M s{entry['seed']} E{entry['epoch']} "
                              f"ZEN-s{DECODER_SEED} CCF{len(grid)} selected decoder")
        if pair['collection_id'] != entry['collection_id'] or pair['ccf_wavelengths_um'] != grid:
            raise ValueError('CCF fit differs from the baseline collection or requested grid')
        keep = ('run_id', 'results', 'selected_checkpoint', 'selected_decoder_epoch',
                'validation_balanced_accuracy', 'test_balanced_accuracy')
        completed.append(dict(seed=entry['seed'], run_id_nuclr=entry['run_id'], epoch=entry['epoch'],
                              checkpoint_id=entry['checkpoint_id'], collection_id=entry['collection_id'],
                              no_ccf=dict({k: plain.get(k) for k in keep}, reused=bool(plain.get('reused'))),
                              ccf={k: pair[k] for k in keep}, ccf_wavelengths_um=grid))
        atomic_json(root / 'completed.json', completed)
        print(f"s{entry['seed']} E{entry['epoch']}: test BAcc no-CCF {plain['test_balanced_accuracy']:.4f}, "
              f"CCF {pair['test_balanced_accuracy']:.4f}", flush=True)
    verify_source(commit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    first = commands.add_parser('extract')
    first.add_argument('--package', type=Path, required=True)
    first.add_argument('--stored-seed', type=int, action='append', default=[],
                       help='Verify these checkpoints in the destination store instead of importing them')
    first.add_argument('--steps-per-epoch', type=int, required=True)
    first.add_argument('--checkpoint', nargs=4, action='append', required=True,
                       metavar=('SEED', 'RUN_ID', 'EPOCH', 'CHECKPOINT_ID'))
    first.add_argument('--python-include', type=Path)
    first.add_argument('--workers', type=int, default=4)
    second = commands.add_parser('fits')
    second.add_argument('--require-optimized', action='store_true',
                        help='Fail if either new fit cannot use the workstation ZEN runtime')
    second.add_argument('--link-selected', action='store_true',
                        help='Share finalized best.pt bytes with the artifact store, keeping both paths')
    second.add_argument('--collections', type=Path, required=True, help='collections.json written by extract')
    second.add_argument('--ccf-artifact', required=True)
    second.add_argument('--ccf-wavelengths', nargs='+', type=float, required=True)
    second.add_argument('--ccf-only', nargs=4, action='append', default=[],
                        metavar=('SEED', 'RUN_ID', 'EPOCH', 'BASELINE_DIR'),
                        help='Train only the CCF partner of this completed reference no-CCF fit')
    for command in (first, second):
        command.add_argument('--local', action='store_true', required=True, help='Authorized workstation GPU')
        command.add_argument('--root', type=Path, required=True)
        command.add_argument('--artifact-root', type=Path, required=True)
    args = parser.parse_args()
    extract(args) if args.command == 'extract' else fits(args)


if __name__ == '__main__':
    main()
