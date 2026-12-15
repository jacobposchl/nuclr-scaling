"""Run ZEN VB reward decoders for frozen joint checkpoints, optionally paired with CCF."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from scripts.run_zen_vb_ccf import run_pair, stage_environment, verify_source
from scripts.run_zen_vb_epoch_queue import publish_selected_checkpoint
from src.artifacts.lifecycle import atomic_json, working_path
from src.artifacts.store import ArtifactStore, file_digest
from src.artifacts.zen_vb_extraction import check_encoder_split
from src.decoding.vb_protocol import recording_splits

REGISTRY = 'configs/registries/zen_vb_reward.json'


def read(path):
    return json.loads(path.read_text())


def check_inputs(package, run_id, checkpoints):
    """Verify every selected weight and split before starting any extraction."""
    splits, _ = recording_splits()
    for epoch, cid in checkpoints.items():
        package.checkpoint_path(cid)
        training = package.read('checkpoints', cid, verify=False)['recipe']['training']
        if (training['run_id'] != run_id or training['completed_epochs'] != epoch
                or training['train_step'] != epoch * 3658 or not 1 <= epoch <= 41):
            raise ValueError(f'Unexpected joint checkpoint for E{epoch}')
        partitions = training['config']['data_provenance']['split_manifest']['partitions']
        check_encoder_split(partitions, splits, 'joint_inductive')
        print(f'Verified E{epoch} at step {training["train_step"]}: {cid}', flush=True)


def import_checkpoint(package, store, cid):
    """Copy just the selected owned payload, preserving its recipe, ID and provenance."""
    source = package.path('checkpoints', cid)
    manifest = package.read('checkpoints', cid)
    if package.checkpoint_path(cid) != source / 'checkpoint.pt':
        raise ValueError('Expected a self-contained joint checkpoint')
    with store.build('checkpoints', manifest['recipe'], manifest['label'], manifest['parents']) as (stage, aid):
        if aid != cid:
            raise ValueError('Checkpoint identity changed')
        if stage is not None:
            for name, checksum in manifest['files'].items():
                if Path(name).is_absolute() or '..' in Path(name).parts:
                    raise ValueError('Invalid checkpoint payload path')
                target = stage / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source / name, target)
                if file_digest(target) != checksum:
                    raise ValueError(f'Checkpoint changed while copying {name}')
    if store.read('checkpoints', cid)['files'] != manifest['files']:
        raise ValueError('Conflicting local checkpoint payload')


def run_stage(folder, stage, *command, python_include=None):
    print(f'{folder.name}: {stage}', flush=True)
    with stage_environment() as env, (folder / f'{stage}.log').open('x') as log:
        if stage == 'extract':
            # The short socket directory is temporary. Reuse compiled kernels within this job.
            env['TORCHINDUCTOR_CACHE_DIR'] = str(folder.parent / 'inductor')
            if python_include is not None:
                header = (python_include / 'patchlevel.h').read_text()
                for field, number in zip(('MAJOR', 'MINOR'), sys.version_info[:2]):
                    if not re.search(rf'^#define\s+PY_{field}_VERSION\s+{number}\b', header, re.M):
                        raise ValueError('Python development headers do not match the interpreter')
                if not (python_include / 'Python.h').is_file():
                    raise ValueError('Missing Python.h')
                env['CPATH'] = os.pathsep.join(filter(None, (str(python_include), env.get('CPATH'))))
        result = subprocess.run([sys.executable, '-u', *command], cwd=PROJECT, env=env,
                                stdout=log, stderr=subprocess.STDOUT)
    (folder / f'{stage}_exit_code').write_text(f'{result.returncode}\n')
    if result.returncode:
        raise RuntimeError(f'{stage} exited {result.returncode}, see {log.name}')


def extract(folder, store, epoch, cid, python_include=None):
    work = folder / 'extraction'
    config = folder / 'extraction_config.json'
    atomic_json(config, dict(registry=REGISTRY, store=str(store.root), work_directory=str(work),
        checkpoint_id=cid, epoch=epoch, encoder_cohort='joint_inductive', reward_protocol='change_aligned',
        label=f'NuCLR-joint-inductive-E{epoch}-ZEN-VB-reward-0.8s-pretest'))
    run_stage(folder, 'extract', 'scripts/extract_zen_vb_reward.py', '--config', str(config),
              '--local', '--workers', '4', '--batch-windows', '8', '--max-batch-units', '6000',
              '--gpu-memory-fraction', '.9', python_include=python_include)
    [entry] = read(work / 'collections.json')
    audit = read(work / 'verification.json')
    collection = entry['collection_id']
    recipe = store.read('collections', collection)['recipe']
    if (entry['epoch'] != epoch or recipe['checkpoint_id'] != cid
            or audit['collection_id'] != collection or audit['missing_units']
            or not audit['all_finite'] or not audit['verified_payload_hashes']
            or audit['sessions'] != 103 or audit['held_out_sessions'] != 15
            or not audit['minimum_test_gap_seconds'] >= 20 - 1e-7):
        raise ValueError('Extraction failed the joint checkpoint or pre-test audit')
    return collection


def baseline(folder, store, epoch, collection):
    data = read(PROJECT / REGISTRY)['root']
    run_stage(folder, 'validate', 'scripts/validate_zen_decoder.py', '--dataset', 'vb',
              '--task', 'reward', '--local', '--collection-id', collection, '--data-root', data,
              '--artifact-root', str(store.root), '--batch-size', '128', '--num-workers', '25',
              '--output', str(folder / 'validation'))
    audit = read(folder / 'validation/validation.json')
    expected = dict(status='passed', zen_reference_behavior=True, reward_protocol='change_aligned',
                    context_window=.8, batch_size=128, num_workers=25, persistent_workers=True,
                    split_counts={'train': 73, 'val': 15, 'test': 15})
    if (any(audit.get(k) != v for k, v in expected.items())
            or audit['embedding_source']['collection_id'] != collection
            or any(c['missing_units'] for c in audit['embedding_source']['coverage'].values())):
        raise ValueError('Invalid no-CCF reference validation')
    run_stage(folder, 'train', 'train.py', '--config-name', 'train_zen_vb',
              'unit_encoder=zen_vb_collection', f'unit_encoder.collection_id={collection}',
              f'data_root={data}', f'artifact_root={store.root}', f'output_dir={folder}',
              'seed=42', 'batch_size=128', 'micro_batch_size=null', 'num_workers=25',
              'persistent_workers=true', 'disable_pbar=true', 'zen_reference_behavior=true',
              'dataset.reward_protocol=change_aligned', 'dataset.context_window=0.8',
              'progress_every_n_batches=10', f'wandb.name=zen-joint-vb-e{epoch}-seed42-reference',
              'ckpt.every_n_epochs=null', 'ckpt.publish_best=false')
    result = publish_selected_checkpoint(folder, str(store.root), f'ZEN joint VB E{epoch} selected decoder')
    (folder / 'exit_code').write_text('0\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local', action='store_true', required=True, help='Authorized workstation GPU')
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--artifact-root', type=Path, required=True)
    parser.add_argument('--package', type=Path, required=True)
    parser.add_argument('--python-include', type=Path, help='Existing CPython headers for Triton extraction only')
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--checkpoint', nargs=2, action='append', metavar=('EPOCH', 'ID'), required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--ccf-artifact', help='Also fit a paired decoder with these coordinates')
    mode.add_argument('--no-ccf', action='store_true', help='Fit only the regular ZEN decoder')
    args = parser.parse_args()
    checkpoints = {int(e): cid for e, cid in args.checkpoint}
    if len(checkpoints) != len(args.checkpoint) or len(set(checkpoints.values())) != len(checkpoints):
        parser.error('Expected distinct epochs and checkpoint IDs')
    store = ArtifactStore(args.artifact_root)
    package = ArtifactStore(args.package / 'artifacts')
    root = working_path(args.root, root=store.root)
    root.mkdir(parents=True, exist_ok=True)
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=PROJECT, text=True).strip()
    verify_source(commit)
    with (root / 'queue.json').open('x') as handle:
        json.dump(dict(commit=commit, run_id=args.run_id, package=str(package.root),
                       checkpoints=checkpoints, ccf_artifact=args.ccf_artifact, no_ccf=args.no_ccf,
                       python_include=str(args.python_include) if args.python_include else None), handle, indent=2)
    state = dict(stage='preflight', runs={})

    def update(**changes):
        state.update(changes, updated_at=datetime.now(timezone.utc).isoformat())
        atomic_json(root / 'queue-status.json', state)

    update()
    try:
        if not args.no_ccf:
            store.read('analyses', args.ccf_artifact)
        check_inputs(package, args.run_id, checkpoints)
        with store.defer_checkpoint_catalog():
            for cid in checkpoints.values():
                import_checkpoint(package, store, cid)
        for epoch, cid in checkpoints.items():
            verify_source(commit)
            if shutil.disk_usage(store.root).free < 4 * 2**30:
                raise RuntimeError('Less than 4 GiB free before the next checkpoint')
            folder = root / f'e{epoch}'
            folder.mkdir()
            record = state['runs'][str(epoch)] = dict(checkpoint_id=cid, step=epoch * 3658)
            update(epoch=epoch, stage='extraction')
            collection = record['collection_id'] = extract(folder, store, epoch, cid, args.python_include)
            update(stage='baseline')
            record['baseline'] = baseline(folder, store, epoch, collection)
            if args.no_ccf:
                update(stage='baseline_complete')
                print(f'E{epoch}: regular ZEN fit complete', flush=True)
                continue
            update(stage='ccf')
            analysis = read(folder / 'published_results.json')['id']
            pair = run_pair(args, root / f'pair-e{epoch}', folder, commit, epoch, analysis)
            if pair['collection_id'] != collection:
                raise ValueError('CCF and baseline collections differ')
            record['ccf'] = {key: pair[key] for key in record['baseline']}
            update(stage='pair_complete')
            print(f'E{epoch}: both fits complete', flush=True)
        update(stage='complete')
    except BaseException as exc:
        update(failed=True, error=str(exc))
        raise


if __name__ == '__main__':
    main()
