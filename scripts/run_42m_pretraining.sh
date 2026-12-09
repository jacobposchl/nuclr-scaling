#!/usr/bin/env bash
# Run only through run_existing_gpu.sh in an existing allocation.
set -euo pipefail
: "${SLURM_JOB_ID:?Use an existing allocation}"
: "${SLURM_STEP_ID:?Run within a Slurm step}"
cd "$(dirname "$0")/.."
execution_id="$(date -u +%Y%m%d-%H%M%S)-${SLURM_JOB_ID}"
work="artifacts/.working/benchmark/nuclr-42m-${execution_id}"
run="artifacts/.working/pretraining/allen-ibl-parcc-42m-${execution_id}"
config=train_nuclr_allen_ibl_parcc_42m_30epochs_compiled
mkdir -p "$work"
exec 9>"$work/runner.lock"
flock -n 9 || { echo '42M pipeline already running' >&2; exit 1; }
trap 'result=$?; if (( result != 0 )); then echo "PIPELINE_FAILED exit=$result"; fi' EXIT
[[ ! -e "$run" && ! -e "$work/calibration" ]] || {
    echo 'Existing run or calibration; inspect before restarting' >&2; exit 1;
}
.venv/bin/python - "$config" "$work" <<'PY'
import json
import os
import sys
from pathlib import Path
from hydra import compose, initialize_config_dir
from src.utils import instantiate
from src.utils.run_resources import require_idle_gpu

require_idle_gpu(os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
with initialize_config_dir(config_dir=str(Path("configs").resolve()), version_base="1.2"):
    cfg = compose(config_name=sys.argv[1])
assert cfg.model.dim == 512 and cfg.model.self_heads == 8 and cfg.model.dim_head == 64
assert cfg.model.t_layers == 2 and cfg.model.st_layers == 4
assert cfg.model.rate_separation is False
assert cfg.num_epochs == 30 and cfg.batch_size == 84
assert cfg.ckpt.every_n_epochs == 5 and cfg.ckpt.save_last
assert cfg.ckpt.load_from is None and not cfg.ckpt.resume
assert cfg.precision == "bf16" and cfg.compile_kernels and cfg.num_workers == 28
assert cfg.samples_per_recording is None
assert cfg.dataset.registry == "configs/registries/parcc_allen_full_non_opto_ibl.json"
assert cfg.dataset.split_manifest == "configs/splits/allen_full_non_opto_ibl_all.json"
model = instantiate(cfg.model)
cfg.loss.dim_in = model.emb_dim
loss = instantiate(cfg.loss)
counts = dict(encoder=sum(p.numel() for p in model.parameters()),
              projector=sum(p.numel() for p in loss.parameters()))
assert counts == dict(encoder=42040832, projector=526336), counts
counts["total"] = sum(counts.values())
counts["job_id"] = os.environ["SLURM_JOB_ID"]
(Path(sys.argv[2]) / "model.json").write_text(json.dumps(counts, indent=2) + "\n")
print("PREFLIGHT_PASSED", json.dumps(counts), flush=True)
PY
echo "CALIBRATION_START $(date -Is)"
.venv/bin/python -u scripts/benchmark_pretraining_batches.py \
    --config "$config" --output "$work/calibration" \
    --batch 84 --effective-batches 84 --micro-sizes 7 12 14 --samples 1008 --repeats 2
micro=$(.venv/bin/python - "$work/calibration/summary.json" <<'PY'
import json
import sys
result = json.load(open(sys.argv[1]))
micro = result["selected_micro_batch_size"]
assert micro in (7, 12, 14) and 84 % micro == 0
print(micro)
PY
)
echo "TRAINING_START micro=$micro $(date -Is)"
.venv/bin/python -u scripts/run_allen_pretraining.py --config "$config" \
    --output "$run" --override "micro_batch_size=$micro" --require-idle-gpu \
    >"$work/training.log" 2>&1
echo "TRAINING_COMPLETE $(date -Is)"
