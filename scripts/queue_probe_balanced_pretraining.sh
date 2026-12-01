#!/usr/bin/env bash
# Sleeping login-node controller. Never allocates a node or runs Python here.
set -euo pipefail
queue_root=${1:?Absolute queue root required}
plan="$queue_root/plan.json"
allocation_id=$(jq -r .job_id "$plan")
predecessor_step=$(jq -r .after_step "$plan")
predecessor_log=$(jq -r .after_log "$plan")
python_bin=$(jq -r .python "$plan")
[[ "$allocation_id" =~ ^[0-9]+$ && "$predecessor_step" == "$allocation_id".* ]]
[[ -x "$python_bin" && -d "$queue_root/source" ]]
exec 9> "$queue_root/controller.lock"
flock -n 9 || { echo 'Queue controller already running' >&2; exit 2; }
echo $$ > "$queue_root/controller.pid"
hostname > "$queue_root/controller.host"
publish() {
    jq -n --arg state "$1" --arg job "$allocation_id" --arg after "$predecessor_step" \
        --arg updated "$(date -Is)" '{state:$state,job_id:$job,after_step:$after,updated_at:$updated}' \
        > "$queue_root/queue-status.tmp"
    mv "$queue_root/queue-status.tmp" "$queue_root/queue-status.json"
}
trap 'result=$?; if (( result != 0 )); then publish failed; echo "QUEUE_FAILED exit=$result"; fi' EXIT
publish waiting_for_predecessor
echo "Waiting for step $predecessor_step in existing allocation $allocation_id."
while true; do
    allocation=$(squeue --noheader --jobs="$allocation_id" --format='%T %P')
    [[ "$allocation" == 'RUNNING dgx-b200' ]] || {
        echo 'The existing allocation is no longer running; no new allocation will be opened.' >&2; exit 2;
    }
    steps=$(squeue --noheader --steps --jobs="$allocation_id" --format='%i')
    if ! rg -Fxq -- "$predecessor_step" <<< "$steps"; then
        tail -n 1 "$predecessor_log" | rg -q '^PIPELINE_COMPLETE ' || {
            echo 'Predecessor exited without completing the comparison; queue stopped.' >&2; exit 2;
        }
        break
    fi
    sleep 30
done
publish waiting_for_resources
echo "Predecessor complete; requesting an exclusive step in $allocation_id."
# Do not use --overlap. Slurm waits if another step has acquired the resources.
# Here --exact reserves the full allocation's requested resources. The site's
# filter interprets --exclusive as a new whole-node request even for job steps.
srun --jobid="$allocation_id" --partition=dgx-b200 --exact \
    --nodes=1 --ntasks=1 --cpus-per-task=28 --gres=gpu:1 \
    /usr/bin/env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
    PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1 \
    bash "$queue_root/source/scripts/run_probe_balanced_pretraining.sh" "$queue_root" "$python_bin"
