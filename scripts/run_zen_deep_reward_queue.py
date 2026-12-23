"""Validate and run deep E5/E10 reward decoders with and without CCF in job 11412939."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.artifacts.lifecycle import resolve_path, working_path
import subprocess

from run_zen_ibl_queue import COLLECTIONS, now, run_summary, write_json

JOB = '11412939'
COORDINATES = 'd3120c193cab70c4bcc363d204778ab97ae1d46b793aadbba194eac6ba69af42'
PRESETS = ('zen_nuclr_42m_deep_e5', 'zen_nuclr_42m_deep_e10')
SCIENCE_KEYS = ('task', 'dataset', 'unit_encoder', 'seed', 'batch_size', 'num_epochs', 'lr', 'wd',
                'grad_clip', 'train_transform', 'eval_transform', 'early_stopping', 'model_ema',
                'precision', 'unit_encoder_window_gap', 'unit_encoder_train', 'val', 'test', 'decoder')


def read(path):
    return json.loads(resolve_path(path).read_text())


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--project-root', type=Path, required=True)
    args = parser.parse_args()
    if (os.environ.get('SLURM_JOB_ID') != JOB or not os.environ.get('SLURM_STEP_ID', '').isdigit()
            or int(os.environ.get('SLURM_CPUS_PER_TASK', '0')) != 28):
        raise RuntimeError('Use only the existing 28-CPU allocation 11412939')
    project = args.project_root.resolve()
    root = working_path(args.root, root=project / "artifacts")
    runtime = Path(__file__).resolve().parents[1]
    os.chdir(runtime)
    root.mkdir(parents=True, exist_ok=True)
    lock = (root/'runner.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    cases = [dict(key=f'e{epoch}_' + ('with_ccf' if ccf else 'without_ccf'), epoch=epoch,
                  preset=preset, ccf=ccf, collection=COLLECTIONS[preset])
             for epoch, preset in zip((5, 10), PRESETS) for ccf in (False, True)]
    if any((root/case['key']/'reward').exists() for case in cases):
        raise ValueError('Use a fresh queue directory; existing training results will not be overwritten')
    state = dict(state='preparing', job_id=JOB, step_id=os.environ['SLURM_STEP_ID'], started_at=now(),
                 num_epochs=30, seed=42, batch_size=512, early_stopping=False,
                 runtime=str(runtime), runs={case['key']:dict(state='pending', **case) for case in cases})

    def publish(**updates):
        state.update(updates, updated_at=now())
        write_json(root/'queue-status.json', state)

    def verify_source():
        subprocess.run(['sha256sum', '--check', '--quiet', 'source.sha256'], check=True)

    def execute(command, log_path, callback=None):
        verify_source()
        print(json.dumps(dict(time=now(), command=command, log=str(log_path))), flush=True)
        with log_path.open('x') as log:
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            publish(child_pid=child.pid, current_log=str(log_path))
            try:
                while True:
                    try:
                        code = child.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        code = None
                    if callback:
                        callback()
                    publish()
                    if code is not None:
                        break
            except BaseException:
                child.terminate()
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
                raise
        verify_source()
        if code:
            raise RuntimeError(f'Command exited {code}; see {log_path}')

    try:
        publish(state='testing', current='config_and_ccf_tests')
        execute([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_zen*.py', '-v'], root/'tests.log')
        from hydra import compose, initialize_config_dir
        from omegaconf import OmegaConf
        from src.artifacts.store import ArtifactStore, file_digest
        store = ArtifactStore(project/'artifacts')
        prior_path = project/'runs/zen-ccf-validation/reward-11412939/summary.json'
        prior = read(prior_path)
        if prior['state'] != 'passed' or prior['checks']['coordinates_and_reference'] != 'passed':
            raise ValueError('Missing validated CCF convention')
        if Path(prior['coordinate_artifact']).name != COORDINATES:
            raise ValueError('Unexpected coordinate artifact')
        store.read('analyses', COORDINATES)
        reference_summary = read(project/'runs/zen-ibl/nuclr-ibl-e10-reward-full-20261126/summary.json')
        reference_results = resolve_path(reference_summary['runs']['reward']['results'], root=project/'artifacts')
        reference_protocol = read(reference_results/'protocol.json')
        original = read(runtime/'configs/references/zen_ibl_may01.json')['runs']['reward']['config']
        commands, configurations = {}, {}
        for case in cases:
            folder = root/case['key']
            folder.mkdir()
            model = store.read('collections', case['collection'], verify=False)
            training = store.read('checkpoints', model['recipe']['checkpoint_id'])['recipe']['training']
            if training['family'] != 'NuCLR-42M-deep-standard' or training['completed_epochs'] != case['epoch']:
                raise ValueError('Wrong encoder family or epoch')
            overrides = ['task=reward', 'zen_reference_behavior=false', f"unit_encoder={case['preset']}",
                         f'artifact_root={project / "artifacts"}', f'output_dir={folder / "reward"}',
                         'batch_size=512', 'num_workers=25', 'num_epochs=30', 'seed=42',
                         'stop_after_epochs=null', 'ckpt.load_from=null', 'early_stopping.enable=false',
                         'early_stopping.patience=10', 'disable_pbar=true',
                         f"wandb.name=42m-deep-e{case['epoch']}-reward-{case['key'].split('_',1)[1]}-seed42"]
            if case['ccf']:
                overrides.append(f'ccf.artifact_id={COORDINATES}')
            config_name = 'train_zen_ibl_ccf' if case['ccf'] else 'train_zen_ibl'
            with initialize_config_dir(config_dir=str(runtime/'configs'), version_base='1.2'):
                cfg = compose(config_name=config_name, overrides=overrides)
            resolved = OmegaConf.to_container(cfg, resolve=True)
            for key, expected in original.items():
                if key in ('unit_encoder', 'decoder'):
                    continue
                actual = resolved[key]
                if key == 'dataset':
                    actual = {name:actual[name] for name in expected}
                if key == 'early_stopping':
                    expected = dict(expected, enable=False)
                if actual != expected:
                    raise ValueError(f'Reference protocol mismatch: {case["key"]}.{key}')
            for key, expected in original['decoder'].items():
                if key != '_target_' and resolved['decoder'][key] != expected:
                    raise ValueError(f'Decoder architecture mismatch: {key}')
            if resolved['unit_encoder']['collection_id'] != case['collection'] or cfg.unit_encoder_train.enable:
                raise ValueError('Incorrect frozen embeddings')
            OmegaConf.save(cfg, folder/'planned_config.yaml', resolve=True)
            commands[case['key']] = [sys.executable, '-u', 'train.py', '--config-name', config_name, *overrides]
            configurations[case['key']] = resolved
        for epoch in (5, 10):
            off, on = [configurations[f'e{epoch}_{suffix}'] for suffix in ('without_ccf','with_ccf')]
            for key in SCIENCE_KEYS:
                if key != 'decoder' and off[key] != on[key]:
                    raise ValueError(f'Pair differs beyond CCF: {key}')
            for key, value in off['decoder'].items():
                if key != '_target_' and on['decoder'].get(key) != value:
                    raise ValueError(f'Pair decoder mismatch: {key}')
        write_json(root/'plan.json', dict(cases=cases, commands=commands,
            coordinate_validation=str(prior_path), coordinate_validation_sha256=file_digest(prior_path),
            coordinate_artifact=COORDINATES, reference_protocol=reference_protocol,
            schedule='30 complete epochs per condition; no early stopping',
            selection='latest maximum validation balanced accuracy; test never used for selection'))

        # Validate all four combinations before committing to the four-hour training queue.
        reports = {}
        for case in cases:
            key, folder = case['key'], root/case['key']
            state['runs'][key]['state'] = 'validating'
            publish(state='validating', current=key)
            command = [sys.executable, '-u', 'scripts/validate_zen_decoder.py', '--task', 'reward',
                       '--embeddings', case['preset'], '--batch-size', '512', '--num-workers', '2',
                       '--output', str(folder/'validation')]
            if case['ccf']:
                command += ['--ccf-artifact', COORDINATES]
            execute(command, folder/'validation.log')
            report = read(folder/'validation/validation.json')
            if report['status'] != 'passed' or report['task'] != 'reward':
                raise ValueError(f'Numerical validation failed: {key}')
            source = report['embedding_source']
            if source['collection_id'] != case['collection'] or source['dimension'] != 256 or source['units'] != 67160:
                raise ValueError('Unexpected deep embedding population')
            if any(v['missing_units'] for v in source['coverage'].values()):
                raise ValueError('Decoder neurons missing embeddings')
            if any(v['samples'] != 512 for v in report['batches'].values()):
                raise ValueError('Validation did not use full batches')
            paths = list((folder/'validation/results').glob('*/protocol.json'))
            if len(paths) != 1 or read(paths[0]) != reference_protocol:
                raise ValueError('Recording split or neuron protocol changed')
            if report['split_counts'] != {'train':288, 'val':40, 'test':29}:
                raise ValueError('Incorrect recording counts')
            if bool((report['ccf'] or {}).get('enabled')) != case['ccf']:
                raise ValueError('CCF validation condition mismatch')
            reports[key] = report
            state['runs'][key].update(state='validated', validation=str(folder/'validation/validation.json'))
            publish()
        for epoch in (5, 10):
            off, on = [reports[f'e{epoch}_{suffix}'] for suffix in ('without_ccf','with_ccf')]
            if off['embedding_source'] != on['embedding_source']:
                raise ValueError('CCF pair consumed different embeddings')
        if reports['e5_with_ccf']['ccf'] != reports['e10_with_ccf']['ccf']:
            raise ValueError('Coordinate settings differ between encoder epochs')
        write_json(root/'validation-summary.json', dict(state='passed', job_id=JOB,
            cases=list(reports), batch_size=512, all_embeddings_present=True, protocols_matched=True,
            paired_embedding_payloads_matched=True, coordinate_provenance_matched=True))

        for case in cases:
            key, folder = case['key'], root/case['key']
            summary = dict(state='running', started_at=now(), job_id=JOB, step_id=os.environ['SLURM_STEP_ID'],
                unit_encoder=case['preset'], embedding_collection=case['collection'], ccf=case['ccf'],
                coordinate_artifact=COORDINATES if case['ccf'] else None, batch_size=512, num_workers=25,
                num_epochs=30, seed=42, early_stopping={'enable':False, 'patience':10},
                command=commands[key], runs={'reward':dict(state='running', output=str(folder/'reward'))})
            checked = False

            def update():
                nonlocal checked
                summary['runs']['reward'].update(run_summary(folder/'reward'))
                summary['updated_at'] = now()
                if summary['runs']['reward'].get('results') and not checked:
                    results = resolve_path(summary['runs']['reward']['results'], root=project/'artifacts')
                    required = ('config.yaml', 'protocol.json', 'embeddings.json') + (('ccf.json',) if case['ccf'] else ())
                    if all((results/name).exists() for name in required):
                        actual = OmegaConf.to_container(OmegaConf.load(results/'config.yaml'), resolve=True)
                        if any(actual[k] != configurations[key][k] for k in SCIENCE_KEYS):
                            raise ValueError('Running configuration differs from the validated plan')
                        if actual.get('ccf') != configurations[key].get('ccf'):
                            raise ValueError('Running CCF configuration changed')
                        if read(results/'protocol.json') != reference_protocol:
                            raise ValueError('Running recording protocol changed')
                        if read(results/'embeddings.json') != reports[key]['embedding_source']:
                            raise ValueError('Running embedding payload changed')
                        if case['ccf'] and read(results/'ccf.json') != reports[key]['ccf']:
                            raise ValueError('Running coordinate provenance changed')
                        checked = True
                write_json(folder/'summary.json', summary)
                state['runs'][key].update(summary['runs']['reward'], started_at=summary['started_at'])

            update()
            publish(state='running', current=key)
            execute(commands[key], folder/'reward.log', update)
            update()
            result = summary['runs']['reward']
            if not checked or result['completed_epochs'] != 30 or not result.get('best'):
                raise ValueError('Run did not complete all 30 validated epochs')
            if not all(resolve_path(result[name], root=project/'artifacts').is_file() for name in ('best_checkpoint','last_checkpoint')):
                raise ValueError('Missing saved decoder checkpoints')
            summary.update(state='complete', finished_at=now())
            result.update(state='complete', finished_at=now(), stop_reason='epoch_cap')
            write_json(folder/'summary.json', summary)
            state['runs'][key].update(result)
            publish()
        publish(state='plotting', current='paired_comparison', child_pid=None)
        execute([sys.executable, '-u', 'scripts/plot_zen_ccf_comparison.py', '--project-root', str(project),
                 '--expected-job-id', JOB, '--pairs-json', str(root/'plot-pairs.json'),
                 '--output', str(root/'figures')], root/'plot-comparison.log')
        publish(state='complete', current=None, child_pid=None, finished_at=now(), figures=str(root/'figures'))
        write_json(root/'summary.json', state)
    except BaseException as error:
        publish(state='failed', error=f'{type(error).__name__}: {error}', finished_at=now())
        raise


if __name__ == '__main__':
    main()
