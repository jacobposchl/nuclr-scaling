#!/usr/bin/env bash
# Lightweight login-node waiter; all validation and training run in the job.
set -euo pipefail
queue_root=${1:?Absolute queue root required}
allocation_id=$(jq -er .job_id "$queue_root/plan.json")
[[ "$allocation_id" =~ ^[0-9]+$ ]]
exec 9> "$queue_root/controller.lock"
flock -n 9 || { echo 'Queue controller already running' >&2; exit 2; }
echo $$ > "$queue_root/controller.pid"
hostname > "$queue_root/controller.host"
publish() {
    jq -n --arg state "$1" --arg job "$allocation_id" --arg updated "$(date -Is)" \
        '{state:$state,job_id:$job,updated_at:$updated}' > "$queue_root/queue-status.tmp"
    mv "$queue_root/queue-status.tmp" "$queue_root/queue-status.json"
}
trap 'result=$?; if (( result != 0 )); then publish failed; echo "QUEUE_FAILED exit=$result"; fi' EXIT
publish waiting_for_allocation
echo "Waiting for B200 allocation $allocation_id $(date -Is)"
while true; do
    # A transient scheduler query failure must not silently lose the queue.
    if ! allocation=$(squeue --noheader --jobs="$allocation_id" --format='%T %P'); then
        echo "Scheduler query failed; retrying $(date -Is)" >&2
        sleep 30
        continue
    fi
    case "$allocation" in
        'RUNNING dgx-b200') break ;;
        'PENDING dgx-b200'|'CONFIGURING dgx-b200') sleep 30 ;;
        *) echo "Allocation unavailable: $allocation" >&2; exit 2 ;;
    esac
done
publish waiting_for_resources
echo "Allocation running; requesting its GPU and 28 CPUs $(date -Is)"
# --exact waits for the resources; do not overlap other work in this allocation.
srun --jobid="$allocation_id" --partition=dgx-b200 --exact \
    --nodes=1 --ntasks=1 --cpus-per-task=28 --gres=gpu:1 \
    /usr/bin/env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
    PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1 \
    bash "$queue_root/source/scripts/run_95m_pretraining.sh" "$queue_root"
jq -e '.state == "complete"' "$queue_root/queue-status.json" >/dev/null
echo "QUEUE_COMPLETE $(date -Is)"
