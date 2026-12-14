"""Validate, extract, and log scalar progress after the training step exits."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.artifacts.lifecycle import working_path
import time

from scripts.prepare_joint10m_extraction import prepare
from scripts.queue_extraction_after_training import atomic_json


def main(bundle):
    bundle=working_path(bundle)
    from dotenv import load_dotenv
    from src.utils.run_resources import check_free_storage, require_idle_gpu
    plan=json.loads((bundle/'plan.json').read_text())
    check_free_storage(bundle,25)
    require_idle_gpu(os.environ.get('CUDA_VISIBLE_DEVICES','0'))
    config,audit=prepare(bundle)
    work=working_path(config['work_directory'], root=config.get('store', 'artifacts'))
    child=None
    load_dotenv(Path(plan['project'])/'.env')
    try:
        command=[sys.executable,'-u','scripts/extract_checkpoints_multigpu.py','--config',str(bundle/'extraction.json'),
            '--gpus','1','--workers','12','--batch-windows','64','--max-batch-units','48000']
        environment = dict(os.environ, WANDB_MODE="disabled")
        with (bundle/'extraction.log').open('a') as output:
            child=subprocess.Popen(command,stdout=output,stderr=subprocess.STDOUT,
                env=environment)
            atomic_json(bundle/'execution.json',dict(state='extracting',job_id=os.environ['SLURM_JOB_ID'],
                step_id=os.environ['SLURM_STEP_ID'],pid=child.pid,started_utc=datetime.now(timezone.utc).isoformat(),
                checkpoints=len(config['checkpoints']),epochs=[c['epoch'] for c in config['checkpoints']],sessions=audit['sessions']))
            while child.poll() is None:
                log=work/'workers'/'0'/'run.log'
                contents=log.read_text() if log.exists() else ''
                completed={int(n):int(w) for n,w in re.findall(r'^SESSION (\d+)/\d+ .* windows=(\d+) checkpoints=',contents,re.MULTILINE)}
                metrics={'progress/sessions_completed':len(completed),'progress/windows_completed':sum(completed.values())}
                progress=work/'workers'/'0'/'progress.json'
                try:
                    partial=json.loads(progress.read_text())
                    metrics['progress/current_session_window']=partial['window']
                except (FileNotFoundError,json.JSONDecodeError,KeyError): pass
                atomic_json(bundle/'progress.json',dict(**metrics,updated_utc=datetime.now(timezone.utc).isoformat()))
                time.sleep(30)
            if child.returncode: raise RuntimeError(f'Extraction exited with code {child.returncode}; see extraction.log')
        status=json.loads((work/'status.json').read_text())
        collections=json.loads((work/'collections.json').read_text())
        if status['state']!='completed' or len(collections)!=len(config['checkpoints']):
            raise RuntimeError('Missing verified collection publication')
        result=dict(state='completed',collections=len(collections),sessions=audit['sessions'],
            epochs=[c['epoch'] for c in config['checkpoints']],work_directory=str(work),
            tracking_status='disabled')
        atomic_json(bundle/'completed.json',result); atomic_json(bundle/'execution.json',result)
        print(json.dumps(result),flush=True)
    except Exception as error:
        if child is not None and child.poll() is None: child.terminate(); child.wait(timeout=60)
        atomic_json(bundle/'execution.json',dict(state='failed',error=f'{type(error).__name__}: {error}'))
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',type=Path,required=True)
    main(parser.parse_args().bundle)
