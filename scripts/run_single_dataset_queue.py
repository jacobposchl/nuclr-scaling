"""Sequential experiment queue inside an existing, exclusive B200 job step."""
import argparse
import json
import os
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.artifacts.lifecycle import resolve_path, working_path
import subprocess
import time


def comparable_config(cfg):
    """Keep queued science fixed while allowing a new execution timestamp."""
    from omegaconf import OmegaConf
    result = OmegaConf.to_container(cfg, resolve=True)
    result.pop('output_dir', None)
    result.pop('artifact_root', None)
    for section, field in (('wandb', 'dir'), ('ckpt', 'dir'), ('save_embs', 'path')):
        result.get(section, {}).pop(field, None)
    return result


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--root', required=True)
    parser.add_argument('--after-extraction', required=True)
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        raise RuntimeError('Requires a step in an existing allocation')
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from src.artifacts.store import write_json
    from src.datasets.allen_sessions import AllenRegistry
    root = working_path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    plan = []
    expected = {'vb': ('allen_visual_behavior', 103), 'vc': ('allen_visual_coding', 58),
                'ibl': ('ibl_brain_wide_bench_2026', 452)}
    for dataset in ('vb', 'vc', 'ibl'):
        for variant in ('nuclr', 'nuclr_rd'):
            name = f'{variant}-{dataset}'
            config = f'train_{variant}_{dataset}_parcc_10epochs'
            with initialize_config_dir(config_dir=str(Path.cwd()/'configs'), version_base='1.2'):
                cfg = compose(config_name=config)
            manifest = json.loads(resolve_path(cfg.dataset.split_manifest).read_text())
            entries = manifest['partitions']['pretrain']
            dataset_id, count = expected[dataset]
            assert len(entries) == 1 and entries[0]['dataset_id'] == dataset_id
            assert len(entries[0]['sessions']) == count and not manifest['partitions']['eval']
            assert len(set(entries[0]['sessions'])) == count
            assert cfg.num_epochs == 10 and cfg.ckpt.enable and cfg.ckpt.every_n_epochs == 1
            assert cfg.ckpt.save_last and cfg.ckpt.load_from is None and not cfg.ckpt.resume
            assert cfg.samples_per_recording is None and cfg.batch_size == 84 and cfg.micro_batch_size == 21
            assert cfg.num_workers == 28 and cfg.compile_kernels and cfg.precision == 'bf16'
            assert bool(cfg.model.get('rate_separation', False)) == (variant == 'nuclr_rd')
            assert ('rate_separated' in cfg.loss._target_) == (variant == 'nuclr_rd')
            if variant == 'nuclr_rd':
                assert cfg.loss.rate_supervision_weight == .1 and cfg.loss.rate_correlation_weight == .1
                assert cfg.loss.rate_scale_hz == 10
            registry = AllenRegistry(cfg.dataset.registry)
            spec = registry.spec(dataset_id)
            if dataset in ('vb', 'vc'):
                assert spec.get('optotagging')
            assert sorted(map(str, entries[0]['sessions'])) == registry.sessions(dataset_id)
            for session in entries[0]['sessions']:
                registry.path(dataset_id, session).resolve(strict=True)
            plan.append(dict(name=name, config=config, dataset=dataset_id, sessions=count,
                             epochs=10, checkpoint_every=1, output=str(root/name)))
            snapshot = root/f'{name}.yaml'
            resolved = OmegaConf.to_yaml(cfg, resolve=True)
            if snapshot.exists():
                if comparable_config(OmegaConf.load(snapshot)) != comparable_config(cfg):
                    raise ValueError(f'Queued configuration changed: {name}')
            else:
                snapshot.write_text(resolved)
    write_json(root/'queue.json', {'job_id': os.environ['SLURM_JOB_ID'],
                                 'after_extraction': args.after_extraction, 'runs': plan})
    if args.validate_only:
        print(json.dumps(plan, indent=2), flush=True)
        return
    completed = json.loads(resolve_path(args.after_extraction).read_text())
    if len(completed['collections']) != 12:
        raise RuntimeError('Expected all 12 embedding collections before training')
    def publish(**state):
        temporary = root/'queue-status.tmp'
        write_json(temporary, dict(state, updated_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
                                  job_id=os.environ['SLURM_JOB_ID']))
        temporary.replace(root/'queue-status.json')
    for index, run in enumerate(plan):
        output = Path(run['output'])
        command = [sys.executable, '-u', 'scripts/run_allen_pretraining.py', '--output', str(output),
                   '--config', run['config']]
        if output.exists():
            status = json.loads((output/'status.json').read_text())
            if status.get('state') == 'complete' and status.get('completed_epochs') == 10:
                continue
            checkpoint = status.get('last_completed_checkpoint')
            if not checkpoint or not resolve_path(checkpoint).is_file():
                raise RuntimeError(f'Existing run has no completed checkpoint to resume: {output}')
            command += ['--resume', checkpoint]
        publish(state='running', current=run['name'], run_number=index+1, total_runs=len(plan))
        print(f"START_RUN {index+1}/{len(plan)} {run['name']}", flush=True)
        with (root/f"{run['name']}.log").open('a') as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            publish(state='failed', current=run['name'], returncode=result.returncode)
            raise SystemExit(result.returncode)
        status = json.loads((output/'status.json').read_text())
        if status['state'] != 'complete' or status['completed_epochs'] != 10:
            raise RuntimeError(f"Run exited without completing ten epochs: {run['name']}")
        checkpoint_dir = Path(status['checkpoint_dir'])
        if not all(resolve_path(checkpoint_dir/f'epoch_{epoch}.pt').is_file() for epoch in range(1, 11)):
            raise RuntimeError(f"Missing requested epoch checkpoints: {run['name']}")
        print(f"COMPLETE_RUN {run['name']}", flush=True)
    publish(state='complete', completed_runs=len(plan))


if __name__ == '__main__':
    main()
