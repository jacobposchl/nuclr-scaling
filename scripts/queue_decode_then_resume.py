"""Wait for extraction, decode, then resume one run in its existing allocation.

The login-node waiter uses only the standard library. Analysis, verification,
and training execute sequentially inside a single reserved Slurm step.
"""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.artifacts.lifecycle import resolve_path, working_path
import subprocess
import time


def read_json(path):
    return json.loads(resolve_path(path).read_text())


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name('.' + path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def validate_plan(plan):
    if not str(plan['job_id']).isdigit() or plan['allow_new_allocations'] is not False:
        raise ValueError('Only the specified existing allocation is permitted')
    if plan['resume_after_decoding'] is not True:
        raise ValueError('Explicit resume after decoding is required')
    if plan['epochs'] != [5, 10, 20] or plan['resume_epoch'] != 20 or plan['target_epochs'] != 30:
        raise ValueError('Unexpected extraction or training epochs')
    run = resolve_path(plan['training_run'])
    checkpoint = resolve_path(plan['checkpoint']).resolve(strict=True)
    status = read_json(run / 'status.json')
    logical = Path(plan['checkpoint']).resolve()
    checkpoint_dir = status.get('checkpoint_dir')
    if checkpoint_dir:
        valid = (resolve_path(checkpoint_dir).is_relative_to(run / 'checkpoints')
                 and resolve_path(Path(checkpoint_dir) / 'epoch_20.pt') == checkpoint)
    else:
        valid = (logical.is_relative_to(Path(plan['training_run']).resolve() / 'checkpoints')
                 and logical.name == 'epoch_20.pt')
    if not valid:
        raise ValueError('Resume checkpoint is not the requested run at epoch 20')
    if (status['state'] != 'paused' or status['completed_epochs'] != 20
            or status['target_epochs'] != 30 or str(status['job_id']) != str(plan['job_id'])
            or resolve_path(status['resume_checkpoint']) != checkpoint):
        raise ValueError('Run is no longer paused at the authorized checkpoint')


def verify_extraction(plan):
    root = Path(plan['extraction_work'])
    if read_json(root / 'status.json')['state'] != 'complete':
        raise RuntimeError('Extraction is not complete')
    summary = read_json(root / 'summary.json')
    if sorted(c['epoch'] for c in summary) != plan['epochs']:
        raise ValueError('Extraction completed different checkpoints')
    for item in summary:
        if (item['label'] != f"NuCLR-95M-standard-E{item['epoch']}"
                or item['sessions'] != 613 or item['neurons'] != 179540 or item['dimension'] != 768):
            raise ValueError('Incomplete or incorrect extraction')


def run_stages(decode, verify_decoding, resume):
    """A decoder failure or missing completion marker must never resume training."""
    decode()
    verify_decoding()
    resume()


def run_allocated(plan, work, publish):
    if (os.environ.get('SLURM_JOB_ID') != str(plan['job_id'])
            or not os.environ.get('SLURM_STEP_ID')
            or int(os.environ.get('SLURM_CPUS_PER_TASK', '0')) != 28):
        raise RuntimeError('Requires the specified allocation and its 28 CPUs')
    validate_plan(plan)
    verify_extraction(plan)
    training_queue = working_path(plan['training_queue'])
    # Serialize with any other owner of this run; never start a second trainer.
    lock = (training_queue / 'controller.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    source, runtime = Path(plan['training_source']), Path(plan['analysis_runtime'])
    env = os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1', MPLBACKEND='Agg',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', NUMBA_NUM_THREADS='1')

    def command(args, cwd, environment, log):
        with Path(log).open('a') as stream:
            subprocess.run(args, cwd=cwd, env=environment, stdout=stream,
                           stderr=subprocess.STDOUT, check=True)

    command(['sha256sum', '--check', '--quiet', str(work / 'queue.sha256')], work, env, work / 'validation.log')
    command(['sha256sum', '--check', '--quiet', str(work / 'analysis-source.sha256')], runtime, env, work / 'validation.log')
    command(['sha256sum', '--check', '--quiet', str(training_queue / 'source.sha256')], source, env, work / 'validation.log')
    analysis_env = dict(env, CUDA_VISIBLE_DEVICES='', PYTHONPATH=f'{runtime}:{runtime / "tests"}',
                        OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
    training_env = dict(env, PYTHONPATH=f'{source}:{source / "tests"}')
    analysis_work = working_path(plan['analysis_work'])

    def decode():
        publish('decoding')
        command([plan['python'], '-u', 'scripts/compare_95m_model_sizes.py',
                 '--store', plan['artifact_store'], '--extractions', plan['extractions'],
                 '--work', str(analysis_work), '--atlas', plan['atlas'],
                 '--epochs', *map(str, plan['epochs']), '--workers', '3', '--include-standard-95m'],
                runtime, analysis_env, work / 'decoding.log')

    def verify_decoding():
        result = read_json(analysis_work / 'completed.json')
        status = read_json(analysis_work / 'status.json')
        if status['state'] != 'complete' or status['analysis_id'] != result['analysis_id']:
            raise RuntimeError('Decoding did not publish a complete comparison')
        directory = Path(result['directory'])
        if not (directory / 'region_decoding_sizes.png').is_file():
            raise RuntimeError('Comparison plot was not published')
        write_json(work / 'decoding-completed.json', result)
        command(['sha256sum', '--check', '--quiet', str(work / 'analysis-source.sha256')],
                runtime, env, work / 'validation.log')

    def resume():
        validate_plan(plan)
        publish('validating_resume')
        command([plan['python'], str(work / 'validate_resume.py'), str(work / 'workflow-plan.json')],
                source, training_env, work / 'resume-validation.log')
        publish('training', resume_from=plan['checkpoint'])
        write_json(training_queue / 'queue-status.json', dict(state='training', job_id=plan['job_id'],
                   resume_from=plan['checkpoint'], continuation=str(work), updated_at=now()))
        command([plan['python'], '-u', 'scripts/run_allen_pretraining.py',
                 '--output', plan['training_run'], '--resume', plan['checkpoint'],
                 '--require-idle-gpu', '--min-free-gib', '30'],
                source, training_env, work / 'training-resume.log')
        status = read_json(Path(plan['training_run']) / 'status.json')
        if status['state'] != 'complete' or status['completed_epochs'] != 30:
            raise RuntimeError('Training exited before reaching epoch 30')
        write_json(training_queue / 'queue-status.json', dict(state='complete', job_id=plan['job_id'],
                   completed_epochs=30, continuation=str(work), updated_at=now()))

    run_stages(decode, verify_decoding, resume)
    publish('complete', completed_epochs=30)


def now():
    return datetime.datetime.now().astimezone().isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True, type=Path)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    plan = read_json(args.plan)
    work = working_path(args.plan.resolve().parent)

    def publish(state, **extra):
        result = dict(state=state, job_id=plan['job_id'], allow_new_allocations=False,
                      resume_after_decoding=True, updated_at=now(), **extra)
        write_json(work / 'status.json', result)
        print(json.dumps(result), flush=True)

    try:
        if args.run:
            run_allocated(plan, work, publish)
            return
        lock = (work / 'controller.lock').open('a')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (work / 'controller.pid').write_text(str(os.getpid()) + '\n')
        (work / 'controller.host').write_text(os.uname().nodename + '\n')
        validate_plan(plan)
        publish('waiting_for_extraction')
        while True:
            # Missing allocation is a terminal condition; never request another.
            try:
                rows = subprocess.check_output(['squeue', '--noheader', '--user', str(os.getuid()),
                                                '--format=%A|%T'], text=True).splitlines()
            except subprocess.CalledProcessError:
                time.sleep(30)
                continue
            if f"{plan['job_id']}|RUNNING" not in rows:
                publish('allocation_unavailable')
                return
            state = read_json(Path(plan['extraction_work']) / 'status.json')['state']
            if state == 'complete':
                verify_extraction(plan)
                break
            if state == 'failed':
                raise RuntimeError('Extraction failed; decoding and training remain stopped')
            time.sleep(30)
        publish('waiting_for_resources')
        with (work / 'allocation.log').open('a') as log:
            subprocess.run(['srun', '--jobid=' + str(plan['job_id']), '--partition=dgx-b200', '--exact',
                            '--nodes=1', '--ntasks=1', '--cpus-per-task=28', '--gres=gpu:1',
                            plan['python'], '-u', str(Path(__file__).resolve()), '--plan', str(args.plan.resolve()), '--run'],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    except BaseException as error:
        training = read_json(Path(plan['training_run']) / 'status.json')
        publish('interrupted' if training['state'] == 'interrupted' else 'failed',
                error=f'{type(error).__name__}: {error}', training_state=training['state'],
                last_completed_checkpoint=training.get('last_completed_checkpoint'))
        raise


if __name__ == '__main__':
    main()
