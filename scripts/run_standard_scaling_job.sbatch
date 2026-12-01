#!/usr/bin/env bash
#SBATCH --account=dyer1-lab
#SBATCH --partition=dgx-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=28
#SBATCH --time=3-00:00:00

set -euo pipefail
queue_root=${1:?Absolute queue root required}
python_bin=$(jq -er .python "$queue_root/plan.json")
driver=$(jq -er .driver "$queue_root/plan.json")
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
exec "$python_bin" -u "$driver" "$queue_root"
