"""Pause one existing training step at a saved epoch, extract, and resume it.

Unlike the single-dataset queue controller, this uses last.pt, so the pause
epoch need not coincide with the retained periodic checkpoint cadence.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.artifacts.lifecycle import resolve_path, working_path
import re
import subprocess
import time


def read_json(path):
    return json.loads(resolve_path(path).read_text())


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def validate_allocation(old_step, job, current_step, status):
    if not job.isdigit() or not current_step.isdigit():
        raise RuntimeError('Requires an existing numeric Slurm job and step')
    if not re.fullmatch(re.escape(job) + r'\.[0-9]+', old_step):
        raise RuntimeError('Training step must be within this allocation')
    if old_step == f'{job}.{current_step}':
        raise RuntimeError('Refusing to stop the extraction controller itself')
    if str(status.get('job_id')) != job:
        raise RuntimeError('Training status belongs to another allocation')


def completed_checkpoint(status, target, run):
    if int(status.get('completed_epochs', 0)) < target:
        return None
    checkpoint = resolve_path(status['last_completed_checkpoint'])
    directory = resolve_path(status['checkpoint_dir'])
    expected = resolve_path(Path(status['checkpoint_dir']) / 'last.pt')
    if not directory.is_relative_to(resolve_path(run) / 'checkpoints') or checkpoint != expected:
        raise RuntimeError('Resume checkpoint is outside the requested training run')
    if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
        raise RuntimeError('Completed checkpoint is missing or empty')
    return checkpoint


def step_active(step):
    result = subprocess.check_output(
        ['squeue', '--noheader', '--steps=' + step, '--format=%i'], text=True)
    return step in result.split()


def extract_and_resume(extraction_command, resume_command, work):
    """Always restore training if extraction fails after a confirmed stop."""
    result = dict(state='extracting', extraction_command=extraction_command,
                  resume_command=resume_command)
    write_json(work / 'controller-status.json', result)
    extraction_error = None
    try:
        with (work / 'extraction.log').open('a') as log:
            subprocess.run(extraction_command, stdout=log, stderr=subprocess.STDOUT, check=True)
        result['extraction_complete'] = True
    except Exception as error:
        extraction_error = error
        result['extraction_error'] = repr(error)
    finally:
        result['state'] = 'resuming_training'
        write_json(work / 'controller-status.json', result)
        print('RESUMING_TRAINING ' + json.dumps(resume_command), flush=True)
        try:
            with (work / 'training-resume.log').open('a') as log:
                subprocess.run(resume_command, stdout=log, stderr=subprocess.STDOUT, check=True)
        except Exception as error:
            result.update(state='resume_failed', resume_error=repr(error))
            write_json(work / 'controller-status.json', result)
            raise
        result.update(state='complete' if extraction_error is None else 'extraction_failed_training_completed')
        write_json(work / 'controller-status.json', result)
    if extraction_error is not None:
        raise extraction_error


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--old-step', required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--pause-after-epoch', type=int, required=True)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--batch-windows', type=int, default=32)
    parser.add_argument('--max-batch-units', type=int, default=24000)
    args = parser.parse_args()
    job, current_step = os.environ.get('SLURM_JOB_ID', ''), os.environ.get('SLURM_STEP_ID', '')
    config = read_json(args.config)
    work = working_path(config['work_directory'], root=config.get('store', 'artifacts'))
    work.mkdir(parents=True, exist_ok=True)
    with (work / 'interleave.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status_path = args.run / 'status.json'
        initial = read_json(status_path)
        validate_allocation(args.old_step, job, current_step, initial)
        if not 0 < args.pause_after_epoch < int(initial['target_epochs']):
            raise ValueError('Pause epoch must precede the final training epoch')
        if args.workers < 1 or args.workers + 2 > int(os.environ['SLURM_CPUS_PER_TASK']):
            raise ValueError('Input workers exceed the allocated CPU budget')
        for item in config['checkpoints']:
            path = resolve_path(item['path'])
            if not path.is_file() or path.stat().st_size == 0:
                raise RuntimeError(f'Missing extraction checkpoint: {path}')
        if not step_active(args.old_step):
            raise RuntimeError('Training step is no longer active')
        plan = dict(state='waiting_for_saved_epoch', job_id=job, old_step=args.old_step,
                    controller_step=f'{job}.{current_step}', run=str(args.run.resolve()),
                    pause_after_epoch=args.pause_after_epoch, extraction_config=str(args.config.resolve()))
        write_json(work / 'controller-status.json', plan)
        print('WAITING ' + json.dumps(plan), flush=True)
        last_health_check = time.monotonic()
        while True:
            status = read_json(status_path)
            if status['state'] not in ('running', 'starting'):
                raise RuntimeError(f'Training unexpectedly changed state: {status["state"]}')
            checkpoint = completed_checkpoint(status, args.pause_after_epoch, args.run)
            if checkpoint is not None:
                break
            if time.monotonic() - last_health_check > 60:
                if not step_active(args.old_step):
                    raise RuntimeError('Training step disappeared before saving the requested epoch')
                last_health_check = time.monotonic()
            time.sleep(1)
        receipt = dict(job_id=job, paused_step=args.old_step, completed_epochs=status['completed_epochs'],
                       checkpoint=str(checkpoint), run=str(args.run.resolve()))
        # Terminate only this training step, never the allocation or another job.
        subprocess.run(['scancel', '--signal=TERM', args.old_step], check=True)
        deadline = time.monotonic() + 180
        while step_active(args.old_step):
            if time.monotonic() > deadline:
                raise RuntimeError('Training did not exit; refusing to overlap GPU workloads')
            time.sleep(2)
        write_json(work / 'training_pause.json', receipt)
        print('PAUSED ' + json.dumps(receipt), flush=True)
        extraction_command = [sys.executable, '-u', 'scripts/extract_all_checkpoints.py',
                              '--config', str(args.config), '--workers', str(args.workers),
                              '--batch-windows', str(args.batch_windows),
                              '--max-batch-units', str(args.max_batch_units)]
        resume_command = [sys.executable, '-u', 'scripts/run_allen_pretraining.py',
                          '--output', str(args.run), '--resume', str(checkpoint), '--require-idle-gpu']
        extract_and_resume(extraction_command, resume_command, work)


if __name__ == '__main__':
    main()
