"""Profile authorized local training with isolated, disposable micro-batch trials."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--config', default='train_nuclr_allen_ibl_rate_separated')
    parser.add_argument('--sizes', type=int, nargs='+', default=[1, 3, 6, 9])
    parser.add_argument('--candidate', type=int)
    parser.add_argument('--pipeline-only', action='store_true')
    parser.add_argument('--local', action='store_true', required=True)
    args = parser.parse_args()
    if any(size < 1 for size in args.sizes) or (args.candidate is not None and args.candidate < 1):
        parser.error('Micro-batch sizes must be positive')
    os.environ.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                      NUMBA_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='0', WANDB_MODE='disabled')
    from src.utils.run_resources import require_idle_gpu, check_free_storage
    output = Path(args.output).resolve()
    if args.candidate is not None:
        from src.utils.gpu_profile import profile_candidate
        return profile_candidate(output, args.config, args.candidate, args.pipeline_only)
    require_idle_gpu('0')
    check_free_storage(output, 2)
    output.mkdir(parents=True, exist_ok=False)
    for size in args.sizes:
        require_idle_gpu('0')
        with (output / f'candidate_{size}.log').open('w') as stream:
            subprocess.run([sys.executable, '-u', __file__, '--local', '--output', str(output),
                            '--config', args.config, '--candidate', str(size)],
                           stdout=stream, stderr=subprocess.STDOUT, check=True)
        print(f'Finished micro-batch {size}; results in {output}', flush=True)
        # GPU utilization is a trailing sample and can briefly reflect our exited trial.
        time.sleep(3)


if __name__ == '__main__':
    main()
