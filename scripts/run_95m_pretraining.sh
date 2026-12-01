#!/usr/bin/env bash
set -euo pipefail
queue_root=${1:?Absolute queue root required}
: "${SLURM_JOB_ID:?Use the reserved allocation}"
: "${SLURM_STEP_ID:?Use a resource-reserved Slurm step}"
[[ "$SLURM_JOB_ID" == "$(jq -r .job_id "$queue_root/plan.json")" ]]
[[ "${SLURM_CPUS_PER_TASK:-0}" -eq 28 ]]
cd "$queue_root/source"
export PYTHONPATH="$PWD:$PWD/tests"
python_bin=$(jq -er .python "$queue_root/plan.json")
config=$(jq -er .config "$queue_root/plan.json")
run_output=$(jq -er .output "$queue_root/plan.json")
sampling=$(jq -er .sampling "$queue_root/plan.json")
publish() {
    jq -n --arg state "$1" --arg job "$SLURM_JOB_ID" --arg step "$SLURM_STEP_ID" \
        --arg updated "$(date -Is)" '{state:$state,job_id:$job,step_id:$step,updated_at:$updated}' \
        > "$queue_root/queue-status.tmp"
    mv "$queue_root/queue-status.tmp" "$queue_root/queue-status.json"
}
trap 'result=$?; if (( result != 0 )); then publish failed; echo "PIPELINE_FAILED exit=$result"; fi' EXIT
[[ ! -e "$run_output" && ! -e "$queue_root/calibration" ]] || {
    echo 'Existing output; inspect before restarting' >&2; exit 2;
}
sha256sum --check --quiet "$queue_root/source.sha256"
publish validating
"$python_bin" -m unittest test_probe_balanced test_nuclr.LossTests \
    test_recording_balanced_sampler test_gradient_accumulation test_compiled_kernels \
    > "$queue_root/tests.log" 2>&1
"$python_bin" - "$config" "$queue_root" "$sampling" <<'PY'
import json
import os
import sys
from pathlib import Path
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from src.utils import instantiate
from src.utils.run_resources import require_idle_gpu

config, root, sampling = sys.argv[1:]
require_idle_gpu(os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
baseline = ("train_nuclr_allen_ibl_parcc_probe_balanced_30epochs" if sampling == "equal_probe"
            else "train_nuclr_allen_ibl_parcc_42m_30epochs_compiled")
assert sampling in {"equal_probe", "original"}
with initialize_config_dir(config_dir=str(Path("configs").resolve()), version_base="1.2"):
    cfg = compose(config_name=config)
    prior = compose(config_name=baseline)
assert cfg.model.dim == 768 and cfg.model.self_heads == 12 and cfg.model.dim_head == 64
assert cfg.model.t_layers == 2 and cfg.model.st_layers == 4 and not cfg.model.rate_separation
assert cfg.num_epochs == 30 and cfg.batch_size == 84 and cfg.num_workers == 28
assert cfg.precision == "bf16" and cfg.compile_kernels
assert cfg.ckpt.every_n_epochs == 5 and cfg.ckpt.save_last
assert cfg.ckpt.load_from is None and not cfg.ckpt.resume
assert cfg.dataset.registry == "configs/registries/parcc_allen_full_non_opto_ibl.json"
assert cfg.dataset.split_manifest == "configs/splits/allen_full_non_opto_ibl_all.json"
assert cfg.samples_per_recording is None
if sampling == "equal_probe":
    assert cfg.samples_per_epoch == 179306 and cfg.loss.weighting == "equal_probe"
def scientific_settings(configuration):
    settings = OmegaConf.to_container(configuration, resolve=True)
    for key in ("dim", "self_heads"):
        settings["model"].pop(key)
    settings["model"].setdefault("rate_separation", False)
    settings.pop("micro_batch_size")
    settings["wandb"].pop("name")
    return settings
assert scientific_settings(cfg) == scientific_settings(prior), "Unexpected change from baseline"
model = instantiate(cfg.model)
cfg.loss.dim_in = model.emb_dim
objective = instantiate(cfg.loss)
counts = dict(encoder=sum(p.numel() for p in model.parameters()),
              projector=sum(p.numel() for p in objective.parameters()))
assert counts == dict(encoder=94518528, projector=1182720), counts
counts.update(total=sum(counts.values()), job_id=os.environ["SLURM_JOB_ID"],
              baseline=baseline, sampling=sampling)
(Path(root) / "model.json").write_text(json.dumps(counts, indent=2) + "\n")
print("PREFLIGHT_PASSED", json.dumps(counts), flush=True)
PY
publish calibrating
if [[ "$sampling" == equal_probe ]]; then
    candidates=(7 14 21)
else
    candidates=(3 4 6 7)
fi
"$python_bin" -u scripts/benchmark_pretraining_batches.py \
    --config "$config" --output "$queue_root/calibration" \
    --batch 84 --effective-batches 84 --micro-sizes "${candidates[@]}" --samples 1008 --repeats 2 \
    > "$queue_root/calibration.log" 2>&1
micro=$("$python_bin" - "$queue_root" "$sampling" <<'PY'
import json
import sys
from pathlib import Path
root, sampling = Path(sys.argv[1]), sys.argv[2]
result = json.loads((root / "calibration/summary.json").read_text())
workload = json.loads((root / "calibration/workload.json").read_text())
assert workload["sessions"] == dict(allen_visual_behavior=103, allen_visual_coding=58,
                                    ibl_brain_wide_bench_2026=452)
assert workload["windows_per_epoch"] == 179306
if sampling == "equal_probe":
    quotas = json.loads((root / "calibration/probe_quotas.json").read_text())
    assert quotas["eligible_probes"] == 1620
    assert quotas["quota_min"] == 110 and quotas["quota_max"] == 111
    assert quotas["probes_by_dataset"] == dict(allen_visual_behavior=609, allen_visual_coding=332,
                                              ibl_brain_wide_bench_2026=679)
micro = result["selected_micro_batch_size"]
assert 84 % micro == 0
selected = next(r for r in result["results"] if r["micro_batch_size"] == micro)
assert selected["encoder_parameters"] == 94518528 and selected["eligible"]
estimate = dict(micro_batch_size=micro, batch_size=84, target_epochs=30,
                measured_pairs_per_second=selected["median_pairs_per_second"],
                estimated_training_hours=30*179306/selected["median_pairs_per_second"]/3600,
                caveat="Warm-cache calibration estimate; full epochs include additional I/O, compilation and checkpoint overhead.")
(root / "timing-estimate.json").write_text(json.dumps(estimate, indent=2) + "\n")
print(micro)
PY
)
sha256sum --check --quiet "$queue_root/source.sha256"
publish training
echo "TRAINING_START micro=$micro $(date -Is)"
"$python_bin" -u scripts/run_allen_pretraining.py --config "$config" \
    --output "$run_output" --override "micro_batch_size=$micro" \
    --require-idle-gpu --min-free-gib 30 > "$queue_root/training.log" 2>&1
jq -e '.state == "complete" and .completed_epochs == 30' "$run_output/status.json" >/dev/null
sha256sum --check --quiet "$queue_root/source.sha256"
publish complete
echo "PIPELINE_COMPLETE $(date -Is)"
