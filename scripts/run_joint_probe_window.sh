#!/usr/bin/env bash
# Separate validation from the explicitly approved scientific training launch.
set -euo pipefail
prepared=${1:?Prepared execution directory required}
python_bin=${2:?Absolute environment Python required}
mode=${3:?Choose validate or train}
: "${SLURM_JOB_ID:?Use the existing allocation}"
: "${SLURM_STEP_ID:?Use an allocation step}"
[[ "$SLURM_JOB_ID" == "$(jq -r .job_id "$prepared/plan.json")" ]] || exit 2
cd "$prepared/source"
export PYTHONPATH="$PWD:$PWD/tests"
sha256sum --check --quiet "$prepared/source.sha256"
source_digest=$(sha256sum "$prepared/source.sha256" | cut -d ' ' -f 1)
config=$(jq -r .config "$prepared/plan.json")
artifact_root=$(jq -r .artifact_root "$prepared/plan.json")
case "$mode" in
    validate)
        export WANDB_MODE=disabled
        validation="$prepared/validation-$(date -u +%Y%m%d-%H%M%S)"
        "$python_bin" -m unittest test_probe_balanced test_nuclr.LossTests \
            test_recording_balanced_sampler test_gradient_accumulation \
            test_multi_extract test_parallel_extract \
            > "$validation.tests.log" 2>&1
        "$python_bin" -u scripts/validate_probe_window_pretraining.py \
            --config "$config" --output "$validation" --artifact-root "$artifact_root" \
            > "$validation.log" 2>&1
        jq -e '.state == "passed" and .training_started == false' "$validation/result.json" >/dev/null
        jq -n --arg path "$validation" --arg digest "$source_digest" \
            '{validation_directory:$path,source_manifest_sha256:$digest}' \
            > "$prepared/validation-receipt.json"
        echo "Validation passed; weights discarded. Training remains unstarted. Report: $validation/result.json"
        ;;
    train)
        [[ "${4:-}" == --green-light ]] || { echo 'Training requires the user green light.' >&2; exit 2; }
        receipt="$prepared/validation-receipt.json"
        [[ -f "$receipt" ]] || { echo 'Run validation first.' >&2; exit 2; }
        [[ "$source_digest" == "$(jq -r .source_manifest_sha256 "$receipt")" ]] || exit 2
        validation=$(jq -r .validation_directory "$receipt")
        jq -e '.state == "passed"' "$validation/result.json" >/dev/null
        output=$(jq -r .output "$prepared/plan.json")
        [[ ! -e "$output" ]] || { echo 'Training output already exists; use the recorded resume workflow.' >&2; exit 2; }
        "$python_bin" -u scripts/run_allen_pretraining.py --config "$config" \
            --output "$output" --artifact-root "$artifact_root" --require-idle-gpu --min-free-gib 25 \
            --override "dataset.registry=$PWD/configs/registries/parcc_allen_ibl_probe_qc.json" \
            --override "dataset.split_manifest=$PWD/configs/splits/allen_ibl_inductive_pretrain_probe_qc.json" \
            > "$prepared/training.log" 2>&1
        ;;
    *) echo 'Choose validate or train.' >&2; exit 2 ;;
esac
