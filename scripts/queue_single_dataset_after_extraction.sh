#!/usr/bin/env bash
# Lightweight controller: uses an existing allocation, never submits a new job.
set -euo pipefail
allocation_id=${1:?Existing B200 allocation required}
extraction_step=${2:?Existing extraction step ID required}
queue_root=${3:?Queue output root required}
completion=${4:?Extraction completed.json path required}
[[ "$allocation_id" =~ ^[0-9]+$ && "$extraction_step" == "$allocation_id".* ]]
project_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project_root"
[[ -f "$queue_root/queue.json" ]] || { echo 'Validate the queue first' >&2; exit 2; }
exec 9> "$queue_root/controller.lock"
flock -n 9 || { echo 'This experiment queue already has a controller' >&2; exit 2; }
echo $$ > "$queue_root/controller.pid"
hostname > "$queue_root/controller.host"
printf '{"state":"waiting_for_extraction","job_id":"%s","extraction_step":"%s"}\n' \
    "$allocation_id" "$extraction_step" > "$queue_root/queue-status.json"
echo "Waiting for extraction step $extraction_step to complete all 12 collections."
while true; do
    allocation=$(squeue --noheader --jobs="$allocation_id" --format='%T %P')
    [[ "$allocation" == 'RUNNING dgx-b200' ]] || {
        echo 'The existing B200 allocation is no longer running; queue stopped.' >&2; exit 2;
    }
    step=$(squeue --noheader --steps="$extraction_step" --format='%i')
    if [[ -z "$step" ]]; then
        [[ -f "$completion" ]] || { echo 'Extraction ended without completion; training not started.' >&2; exit 2; }
        break
    fi
    sleep 30
done
# A controller hosted in an existing compute step can run the sequence directly.
# Its log must be redirected on that node, independently of the launching terminal.
if [[ ${SLURM_JOB_ID:-} == "$allocation_id" && -n ${SLURM_STEP_ID:-} ]]; then
    [[ ${SLURM_CPUS_PER_TASK:-0} -ge 28 ]] || { echo 'Controller step needs 28 CPUs' >&2; exit 2; }
    exec "$project_root/.venv/bin/python" -u scripts/run_single_dataset_queue.py \
        --root "$queue_root" --after-extraction "$completion"
fi
# No --overlap: reserve all allocation CPUs/GPU exclusively for this sequence.
exec srun --jobid="$allocation_id" --partition=dgx-b200 --exclusive --exact \
    --nodes=1 --ntasks=1 --cpus-per-task=28 --gres=gpu:1 \
    /usr/bin/env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$project_root" \
    "$project_root/.venv/bin/python" -u scripts/run_single_dataset_queue.py \
    --root "$queue_root" --after-extraction "$completion"
