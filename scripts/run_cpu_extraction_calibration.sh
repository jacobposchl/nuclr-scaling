#!/usr/bin/env bash
# Uses only the supplied allocation. --wait polls its state; never submits a job.
set -euo pipefail
allocation_id=${1:?Existing CPU job ID required}
output=${2:?New output directory required}
checkpoint=${3:?Checkpoint path required}
wait_for_job=${4:-}
[[ "$allocation_id" =~ ^[0-9]+$ ]] || exit 2
[[ -z "$wait_for_job" || "$wait_for_job" == --wait ]] || exit 2
project_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project_root"
[[ -f "$checkpoint" && ! -e "$output" ]] || { echo 'Checkpoint missing or output already exists' >&2; exit 2; }
echo "Waiting only for existing job $allocation_id; no allocation will be requested."
while true; do
    allocation=$(squeue --noheader --jobs="$allocation_id" --format='%T %P %C %D')
    read -r state partition cpus nodes <<< "$allocation"
    if [[ "$state" == RUNNING ]]; then break; fi
    if [[ "$state" != PENDING || "$wait_for_job" != --wait ]]; then
        echo "Job is $state; calibration has not started." >&2
        exit 2
    fi
    sleep 30
done
[[ "$cpus" -ge 64 && "$nodes" == 1 && "$partition" == genoa-* ]] || {
    echo 'Requires at least 64 CPUs on one existing Genoa CPU node' >&2; exit 2;
}
run_step() {
    local step_cpus=$1
    shift
    srun --jobid="$allocation_id" --partition="$partition" --overlap --exact \
        --nodes=1 --ntasks=1 --cpus-per-task="$step_cpus" --cpu-bind=cores --immediate=30 \
        /usr/bin/env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$project_root" \
        "$project_root/.venv/bin/python" -u scripts/benchmark_cpu_extraction.py "$@" --output "$output"
}
run_step 1 prepare --checkpoint "$checkpoint"
# Reverse order in the second round to reduce ordering/cache effects.
for setting in '32 4 1' '64 4 1' '64 2 1' '32 2 1' \
               '32 2 2' '64 2 2' '64 4 2' '32 4 2'; do
    read -r budget threads repeat <<< "$setting"
    run_step "$budget" pass --cpus "$budget" --threads "$threads" --repeat "$repeat"
done
run_step 1 summarize
echo "Calibration complete: $output/summary.json"
