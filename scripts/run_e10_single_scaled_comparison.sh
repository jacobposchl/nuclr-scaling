#!/usr/bin/env bash
# Invoke through run_existing_gpu.sh with an existing allocation; never allocates.
set -euo pipefail
: "${SLURM_JOB_ID:?Use an existing allocation}"
: "${SLURM_STEP_ID:?Run within a Slurm step}"
cd "$(dirname "$0")/.."
work=artifacts/.working/analysis/e10-single-scaled-four-models
mkdir -p "$work"
exec 9>"$work/runner.lock"
flock -n 9 || { echo 'Comparison is already running' >&2; exit 1; }
trap 'result=$?; if (( result != 0 )); then echo "PIPELINE_FAILED exit=$result"; fi' EXIT
.venv/bin/python -m unittest tests.test_e10_visual_comparison tests.test_e10_single_scaled >"$work/tests.log" 2>&1
for config in single_e10_vb_rd single_e10_vc_both single_e10_ibl_both; do
    extraction_work=$(jq -r .work_directory "configs/extraction/$config.json")
    if [[ -f "$extraction_work/completed.json" ]]; then
        echo "EXTRACT_REUSE $config $(date -Is)"
        continue
    fi
    echo "EXTRACT_START $config $(date -Is)"
    .venv/bin/python -u scripts/extract_all_checkpoints.py \
        --config "configs/extraction/$config.json" --workers 12 --batch-windows 32 --max-batch-units 45000
    echo "EXTRACT_COMPLETE $config $(date -Is)"
done
echo "PROBES_START $(date -Is)"
CUDA_VISIBLE_DEVICES= .venv/bin/python -u scripts/compare_e10_single_scaled.py --work "$work" --workers 3
echo "PIPELINE_COMPLETE $(date -Is)"
