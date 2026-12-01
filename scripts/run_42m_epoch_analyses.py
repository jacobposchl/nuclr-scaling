"""Validate, wait for the existing extraction step, then publish decoding and UMAPs."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def atomic_json(path, value):
    temporary = path.with_suffix('.tmp.json')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True)+'\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(__doc__)
    for name in ('store', 'extractions', 'work', 'atlas', 'coding-labels'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--extraction-step', required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        raise RuntimeError('Use an existing allocation')
    if args.extraction_step.split('.')[0] != os.environ['SLURM_JOB_ID']:
        raise ValueError('Extraction must belong to this same existing allocation')
    args.work.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()

    def status(state, **extra):
        record = dict(state=state, updated_at=datetime.now(timezone.utc).isoformat(),
                      elapsed_seconds=time.monotonic()-start, job_id=os.environ['SLURM_JOB_ID'],
                      step_id=os.environ['SLURM_STEP_ID'], extraction_step=args.extraction_step, **extra)
        atomic_json(args.work/'status.json', record)
        print(json.dumps(record), flush=True)

    def run(name, command):
        status(name, command=command)
        with (args.work/(name+'.log')).open('a') as output:
            subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, check=True)

    shared = ['--store', str(args.store), '--extractions', str(args.extractions), '--work', str(args.work)]
    decoding = [sys.executable, '-u', 'scripts/analyze_42m_epochs.py', *shared,
                '--atlas', str(args.atlas), '--coding-labels', str(args.coding_labels)]
    umaps = [sys.executable, '-u', 'scripts/plot_42m_umap_epochs.py', *shared]
    with (args.work/'runner.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run('tests', [sys.executable, '-m', 'unittest', 'tests.test_42m_epochs', 'tests.test_e10_cell_types',
                          'tests.test_cell_type_probe_epochs', 'tests.test_e10_single_scaled',
                          'tests.test_e10_visual_comparison', 'tests.test_umap_epoch_grid'])
            run('decoding_preflight', decoding+['--preflight-e10'])
            run('umap_preflight', umaps+['--preflight-e10'])
            extraction = args.extractions/'nuclr-42m-retained-epochs'
            while not (extraction/'completed.json').exists():
                steps = subprocess.check_output(['squeue', '--steps', '--jobs', os.environ['SLURM_JOB_ID'],
                                                 '--noheader', '--format=%i'], text=True, timeout=30).split()
                if args.extraction_step not in steps:
                    # Publication can race the queue query when extraction is finishing.
                    if (extraction/'completed.json').exists():
                        break
                    raise RuntimeError('Extraction step exited before publishing completed collections')
                progress_path = extraction/'progress.json'
                progress = json.loads(progress_path.read_text()) if progress_path.exists() else None
                status('waiting_for_extraction', extraction_progress=progress)
                time.sleep(30)
            run('decoding', decoding)
            run('umaps', umaps)
            result = {name: json.loads((args.work/(name+'_completed.json')).read_text()) for name in ('decoding', 'umap')}
            atomic_json(args.work/'completed.json', result)
            status('complete', **result)
        except Exception as error:
            status('failed', error=repr(error))
            raise


if __name__ == '__main__':
    main()
