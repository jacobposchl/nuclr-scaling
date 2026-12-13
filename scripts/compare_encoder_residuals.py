"""Compare VB-only and scaled E10 representations after cross-encoder regression."""
import argparse
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/analyses/vb_scaled_residuals.json'))
    args = parser.parse_args()
    for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['MPLBACKEND'] = 'Agg'
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.artifacts.encoder_residual_probes import compare_encoder_residuals
    compare_encoder_residuals(json.loads(args.config.read_text()))


if __name__ == '__main__':
    main()
