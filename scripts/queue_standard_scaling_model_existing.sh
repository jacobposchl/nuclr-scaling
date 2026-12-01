#!/usr/bin/env bash
# Wait for one user-provided allocation and run one model there. No sbatch.
set -euo pipefail
model_root=${1:?Absolute model queue root required}
plan="$model_root/plan.json"
allocation_id=$(jq -er .existing_job_id "$plan")
[[ "$allocation_id" =~ ^[0-9]+$ ]]
[[ $(jq -r .allow_new_allocations "$plan") == false ]]
python_bin=$(jq -er .python "$plan")
source_root=$(jq -er .source "$plan")
driver=$(jq -er .driver "$plan")

if [[ "${2:-}" == --run ]]; then
    [[ "${SLURM_JOB_ID:-}" == "$allocation_id" && -n "${SLURM_STEP_ID:-}" ]]
    [[ "${SLURM_CPUS_PER_TASK:-0}" -eq 28 ]]
    cd "$source_root"
    export PYTHONPATH="$source_root:$source_root/tests"
    "$python_bin" - <<'PY'
import os
from src.utils.run_resources import require_idle_gpu
print("RESOURCE_CHECK", require_idle_gpu(os.environ.get("CUDA_VISIBLE_DEVICES", "0")), flush=True)
PY
    exec "$python_bin" -u "$driver" "$model_root"
fi

exec 9> "$model_root/existing-allocation.lock"
flock -n 9 || { echo 'Model queue already running' >&2; exit 2; }
echo $$ > "$model_root/existing-allocation.pid"
hostname > "$model_root/existing-allocation.host"
publish() {
    jq -n --arg state "$1" --arg job "$allocation_id" --arg updated "$(date -Is)" \
        '{state:$state,job_id:$job,sampling:"original",allow_new_allocations:false,updated_at:$updated}' \
        > "$model_root/.queue-status.tmp"
    mv "$model_root/.queue-status.tmp" "$model_root/queue-status.json"
}
trap 'result=$?; if (( result != 0 )); then publish failed; echo "QUEUE_FAILED exit=$result"; fi' EXIT
publish waiting_for_allocation
while true; do
    [[ $(jq -er .existing_job_id "$plan") == "$allocation_id" ]] || {
        echo 'Model allocation assignment changed; refusing to launch' >&2; exit 2;
    }
    if ! rows=$(squeue --noheader --user="$(id -u)" --format='%A|%T|%P'); then
        echo "Scheduler query failed; retrying $(date -Is)" >&2
        sleep 30
        continue
    fi
    allocation=$(awk -F'|' -v wanted="$allocation_id" '$1 == wanted {print $2 "|" $3}' <<< "$rows")
    case "$allocation" in
        'RUNNING|dgx-b200') break ;;
        'PENDING|dgx-b200'|'CONFIGURING|dgx-b200') sleep 30 ;;
        *) publish allocation_unavailable; echo "Allocation unavailable: $allocation_id $allocation"; exit 0 ;;
    esac
done
publish waiting_for_resources
echo "Launching model in existing allocation $allocation_id $(date -Is)"
controller=$(realpath "$0")
srun --jobid="$allocation_id" --partition=dgx-b200 --exact \
    --nodes=1 --ntasks=1 --cpus-per-task=28 --gres=gpu:1 \
    /usr/bin/env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
    PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1 \
    bash "$controller" "$model_root" --run
jq -e '.state == "complete" and .completed_epochs == 30' "$model_root/queue-status.json" >/dev/null
echo "QUEUE_COMPLETE $(date -Is)"
