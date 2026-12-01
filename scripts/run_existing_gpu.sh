#!/usr/bin/env bash
# Run a command only inside the supplied, already-running single-GPU allocation.
set -euo pipefail
allocation_id=${1:?Pass an existing GPU job ID}
shift
[[ "$allocation_id" =~ ^[0-9]+$ ]] || { echo "Expected a numeric job ID" >&2; exit 2; }
[[ $# -gt 0 ]] || { echo "Pass the command to run" >&2; exit 2; }
allocation=$(squeue --noheader --jobs="$allocation_id" --format='%T %P')
read -r job_state partition <<< "$allocation"
[[ "$job_state" == RUNNING ]] || { echo "Job $allocation_id is not running" >&2; exit 2; }
case "$partition" in
    dgx-b200) cpu_threads=28 ;;
    b200-mig90) cpu_threads=14 ;;
    b200-mig45) cpu_threads=6 ;;
    *) echo "Unsupported GPU partition: $partition" >&2; exit 2 ;;
esac
project_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project_root"
exec srun --jobid="$allocation_id" --partition="$partition" --overlap --exact \
    --nodes=1 --ntasks=1 --cpus-per-task="$cpu_threads" --gres=gpu:1 --immediate=30 \
    /usr/bin/env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$project_root" "$@"
