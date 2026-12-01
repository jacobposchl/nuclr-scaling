#!/usr/bin/env bash
# Lightweight waiter: every training command uses the specified existing job.
# This controller never requests or extends an allocation.
set -euo pipefail
queue_root=${1:?Absolute queue root required}
plan="$queue_root/existing-allocation-plan.json"
allocation_id=$(jq -er .job_id "$plan")
[[ "$allocation_id" =~ ^[0-9]+$ ]]
[[ $(jq -r .allow_new_allocations "$plan") == false ]]
exec 9> "$queue_root/existing-allocation.lock"
flock -n 9 || { echo 'Existing-allocation queue already running' >&2; exit 2; }
echo $$ > "$queue_root/existing-allocation.pid"
hostname > "$queue_root/existing-allocation.host"
current=95m-width
publish() {
    jq -n --arg state "$1" --arg current "$current" --arg job "$allocation_id" \
        --arg updated "$(date -Is)" \
        '{state:$state,current:$current,job_id:$job,allow_new_allocations:false,updated_at:$updated}' \
        > "$queue_root/.existing-allocation-status.tmp"
    mv "$queue_root/.existing-allocation-status.tmp" "$queue_root/existing-allocation-status.json"
}
trap 'result=$?; if (( result != 0 )); then publish failed; echo "QUEUE_FAILED exit=$result"; fi' EXIT
allocation_available() {
    local allocation_rows
    # Read the user's jobs, so an expired allocation is an empty result rather
    # than an invalid-job-ID query error. A scheduler outage is retried.
    while ! allocation_rows=$(squeue --noheader --user="$(id -u)" --format='%A %T %P'); do
        echo "Scheduler query failed; retrying $(date -Is)" >&2
        sleep 30
    done
    if [[ "$allocation_rows" != *"$allocation_id RUNNING dgx-b200"* ]]; then
        publish allocation_ended
        echo "Allocation $allocation_id ended; leaving remaining training queued."
        exit 0
    fi
}
predecessor_status=$(jq -er .predecessor_status "$plan")
predecessor_queue=$(jq -er .predecessor_queue_status "$plan")
publish waiting_for_predecessor
while true; do
    allocation_available
    if [[ -f "$predecessor_status" ]]; then
        state=$(jq -er .state "$predecessor_status")
        case "$state" in
            complete)
                jq -e '.completed_epochs == 30' "$predecessor_status" >/dev/null
                break ;;
            failed|interrupted)
                echo "Predecessor $state; not starting the next model" >&2
                exit 2 ;;
        esac
    fi
    if [[ -f "$predecessor_queue" ]] && [[ $(jq -r .state "$predecessor_queue") == failed ]]; then
        echo 'Predecessor setup failed; inspect before continuing' >&2
        exit 2
    fi
    sleep 30
done
mapfile -t model_roots < <(jq -er '.model_roots[]' "$plan")
for model_root in "${model_roots[@]}"; do
    current=$(jq -er .name "$model_root/plan.json")
    allocation_available
    python_bin=$(jq -er .python "$model_root/plan.json")
    driver=$(jq -er .driver "$model_root/plan.json")
    publish running
    # --jobid confines execution to the original allocation. --exact waits for
    # the previous training step to release its resources; no overlapping GPU work.
    if ! srun --jobid="$allocation_id" --partition=dgx-b200 --exact \
        --nodes=1 --ntasks=1 --cpus-per-task=28 --gres=gpu:1 \
        /usr/bin/env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        NUMBA_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1 \
        "$python_bin" -u "$driver" "$model_root"; then
        allocation_available
        echo "Training step failed for $current" >&2
        exit 2
    fi
    jq -e '.state == "complete" and .completed_epochs == 30' "$model_root/queue-status.json" >/dev/null
done
publish complete
