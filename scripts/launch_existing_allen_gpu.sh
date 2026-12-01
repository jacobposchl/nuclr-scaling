#!/usr/bin/env bash
# Lightweight controller only; Python runs inside the supplied allocation.
set -euo pipefail
allocation_id=${1:?Pass an existing GPU job ID}
run_output=${2:?Pass the run output directory}
shift 2
project_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project_root"
python_bin=${NUCLR_PYTHON:-$project_root/.venv/bin/python}
runner_args=(--output "$run_output")
if [[ $# -gt 0 && "$1" != --* ]]; then
    runner_args+=(--resume "$1")
    shift
fi
[[ -x "$python_bin" ]] || { echo "Python environment missing: $python_bin" >&2; exit 2; }
exec bash scripts/run_existing_gpu.sh "$allocation_id" \
    "$python_bin" -u scripts/run_allen_pretraining.py "${runner_args[@]}" "$@"
