#!/usr/bin/env bash
# Invoked by the queue in an exclusive step of the already-running allocation.
set -euo pipefail
queue_root=${1:?Queue root required}
python_bin=${2:?Absolute environment Python required}
: "${SLURM_JOB_ID:?Use the existing allocation}"
: "${SLURM_STEP_ID:?Use an exclusive job step}"
[[ "$SLURM_JOB_ID" == "$(jq -r .job_id "$queue_root/plan.json")" ]]
cd "$queue_root/source"
export PYTHONPATH="$PWD:$PWD/tests"
config=train_nuclr_allen_ibl_parcc_probe_balanced_30epochs
run_output=$(jq -r .output "$queue_root/plan.json")
publish() {
    jq -n --arg state "$1" --arg job "$SLURM_JOB_ID" --arg step "$SLURM_STEP_ID" \
        --arg updated "$(date -Is)" '{state:$state,job_id:$job,step_id:$step,updated_at:$updated}' \
        > "$queue_root/queue-status.tmp"
    mv "$queue_root/queue-status.tmp" "$queue_root/queue-status.json"
}
trap 'result=$?; if (( result != 0 )); then publish failed; echo "PIPELINE_FAILED exit=$result"; fi' EXIT
[[ ! -e "$run_output" ]] || { echo 'Training output already exists' >&2; exit 2; }
sha256sum --check --quiet "$queue_root/source.sha256"
publish validating
"$python_bin" -m unittest test_probe_balanced test_nuclr.LossTests \
    test_recording_balanced_sampler test_gradient_accumulation \
    test_probe_balanced_queue > "$queue_root/tests.log" 2>&1
"$python_bin" -u scripts/validate_probe_balanced_pretraining.py \
    --config "$config" --output "$queue_root/preflight" > "$queue_root/preflight.log" 2>&1
publish training
"$python_bin" -u scripts/run_allen_pretraining.py --config "$config" \
    --output "$run_output" --require-idle-gpu --min-free-gib 25 \
    > "$queue_root/training.log" 2>&1
jq -e '.state == "complete" and .completed_epochs == 30' "$run_output/status.json" >/dev/null
publish complete
echo "PIPELINE_COMPLETE $(date -Is)"
