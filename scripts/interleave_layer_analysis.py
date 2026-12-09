"""Pause an existing training step after a saved epoch, analyze, then resume its queue."""
import argparse
import json
import os
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.artifacts.lifecycle import resolve_path, working_path
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--old-step', required=True)
    parser.add_argument('--queue-root', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    args = parser.parse_args()
    job = os.environ['SLURM_JOB_ID']
    if not os.environ.get('SLURM_STEP_ID') or not args.old_step.startswith(job + '.'):
        raise RuntimeError('Requires a step within the same existing allocation')
    args.work = working_path(args.work)
    args.queue_root = working_path(args.queue_root)
    args.work.mkdir(parents=True, exist_ok=True)
    state = json.loads((args.queue_root / 'queue-status.json').read_text())
    current = state['current']
    status_path = args.queue_root / current / 'status.json'
    initial = json.loads(status_path.read_text())
    target = int(initial.get('completed_epochs', 0)) + 1
    print(f'Waiting for {current} to save epoch {target}', flush=True)
    paused = False
    try:
        while True:
            status = json.loads(status_path.read_text())
            if int(status.get('completed_epochs', 0)) >= target:
                checkpoint = resolve_path(Path(status['checkpoint_dir']) / f'epoch_{target}.pt')
                if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
                    raise RuntimeError('Expected completed periodic checkpoint')
                paused = True
                subprocess.run(['scancel', '--signal=TERM', args.old_step], check=True)
                receipt = dict(job_id=job, paused_step=args.old_step, training_run=current,
                               completed_epochs=status['completed_epochs'], checkpoint=str(checkpoint))
                (args.work / 'training_pause.json').write_text(json.dumps(receipt, indent=2) + '\n')
                print('PAUSED ' + json.dumps(receipt), flush=True)
                break
            if status['state'] not in ('running', 'starting'):
                raise RuntimeError(f'Training unexpectedly changed state: {status["state"]}')
            time.sleep(1)
        while subprocess.check_output(['squeue', '--noheader', '--steps=' + args.old_step, '--format=%i'], text=True).strip():
            time.sleep(2)
        (args.queue_root / 'queue-status.json').write_text(json.dumps(dict(
            state='paused_for_layer_analysis', current=current, job_id=job, resume_checkpoint=str(checkpoint))) + '\n')
        deadline = time.monotonic() + 1800
        ready = args.work / 'commands.json'
        while not ready.exists():
            if time.monotonic() > deadline:
                raise RuntimeError('Analysis preparation timed out; restoring training')
            time.sleep(2)
        for command in json.loads(ready.read_text()):
            print('ANALYSIS_COMMAND ' + json.dumps(command), flush=True)
            subprocess.run(command, check=True)
        (args.work / 'analysis_commands_completed.json').write_text(json.dumps(dict(completed=True)) + '\n')
    finally:
        if paused:
            print('RESUMING_TRAINING_QUEUE', flush=True)
            completion = str(resolve_path('artifacts/.working/extraction/nuclr-and-rd-all-checkpoints/completed.json'))
            command = ['bash', 'scripts/queue_single_dataset_after_extraction.sh', job, args.old_step,
                       str(args.queue_root), completion]
            with (args.queue_root / 'controller.log').open('a') as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == '__main__':
    main()
