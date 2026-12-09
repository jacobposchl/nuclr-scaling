"""Low-overhead supervisor for extraction inside an existing Slurm allocation."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.artifacts.lifecycle import resolve_path, working_path
import subprocess
import time


def decision(status, job_id, run_id, training_step, active_steps):
    if str(status.get('job_id'))!=job_id or status.get('run_id')!=run_id:
        raise ValueError('Training identity differs from the authorized run')
    if status.get('state')=='failed': raise RuntimeError('Pretraining failed; extraction will not start')
    if status.get('state')!='complete': return 'waiting_for_training'
    if status.get('completed_epochs')!=status.get('target_epochs') or status.get('target_epochs')!=30:
        raise ValueError('Completion marker does not contain all 30 epochs')
    if training_step in active_steps: return 'waiting_for_training_step_exit'
    return 'ready'


def atomic_json(path, value):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n')
    temporary.replace(path)


def supervise(plan_path, check_only=False):
    plan=json.loads(resolve_path(plan_path).read_text()); bundle=working_path(plan_path.parent)
    with (bundle/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not check_only and (bundle/'supervisor-status.json').exists():
            previous=json.loads((bundle/'supervisor-status.json').read_text())
            if previous['state']=='completed': return
        def publish(state, **extra):
            record=dict(state=state,supervisor_pid=os.getpid(),job_id=plan['job_id'],
                training_run_id=plan['run_id'],updated_utc=datetime.now(timezone.utc).isoformat(),**extra)
            if check_only: print(json.dumps(record),flush=True)
            else: atomic_json(bundle/'supervisor-status.json',record)
        try:
            while True:
                allocation=subprocess.run(['squeue','-h','-j',plan['job_id'],'-o','%T'],
                    check=True,capture_output=True,text=True).stdout.strip()
                if allocation!='RUNNING': raise RuntimeError('Existing allocation is no longer running; no replacement requested')
                steps=subprocess.run(['squeue','--steps','-h','-j',plan['job_id'],'-o','%i'],
                    check=True,capture_output=True,text=True).stdout.split()
                status=json.loads(resolve_path(plan['training_status']).read_text())
                state=decision(status,plan['job_id'],plan['run_id'],plan['training_step'],steps)
                publish(state,completed_epochs=status.get('completed_epochs'),current_epoch=status.get('current_epoch'))
                if check_only: return
                if state=='ready': break
                time.sleep(30)
            publish('extraction_step_running')
            command=['srun','--jobid='+plan['job_id'],'--partition=dgx-b200','--overlap','--exact',
                '--nodes=1','--ntasks=1','--cpus-per-task=28','--gres=gpu:1','--immediate=60',
                '/bin/bash',str(bundle/'run.sh')]
            with (bundle/'srun.log').open('a') as output:
                subprocess.run(command,check=True,stdout=output,stderr=subprocess.STDOUT)
            completed=json.loads((bundle/'completed.json').read_text())
            if completed['state']!='completed': raise RuntimeError('Extraction did not publish verified completion')
            publish('completed',collections=completed['collections'],wandb_url=completed.get('wandb_url'))
        except Exception as error:
            publish('failed',error=f'{type(error).__name__}: {error}')
            raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    supervise(args.plan,args.check_only)
