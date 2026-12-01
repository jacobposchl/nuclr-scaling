# Multi-checkpoint embedding extraction

The standard CUDA extraction path uses fused feed-forward and rotary-position
kernels, bf16 inference, parallel input preparation, and streaming neuron means.
Both the multi-checkpoint runner and the single-checkpoint collection API use
these kernels. Training kernel settings are separate and unchanged.

Every retained neuron and complete context window is evaluated. Probe attention
boundaries, chronological order, recording gaps and optotagging exclusions are
preserved. Each window contributes to a float64 running sum for each neuron;
only the final float32 mean and observation count are stored by default, along
with unit metadata, mean firing rates and window bounds. Memory is bounded by
the input/output batches, rather than all window embeddings in a recording.
Explicit `"output": "both"` additionally exports window vectors and firing rates.

Run inside an existing, user-authorized allocation. For a six-CPU MIG45:

```bash
srun --jobid=JOB_ID --partition=b200-mig45 --exact \
  --nodes=1 --ntasks=1 --cpus-per-task=6 --gres=gpu:1 \
  env PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  TORCHINDUCTOR_COMPILE_THREADS=4 \
  .venv/bin/python -u scripts/extract_all_checkpoints.py \
  --config configs/extraction/nuclr_95m_probe_balanced_e5_e10_e15.json \
  --workers 4 --batch-windows 32 --max-batch-units 24000
```

The CLI defaults to allocated CPUs minus two input workers (capped at 12),
16 windows and 12,000 neuron-windows per batch. The main process uses two Torch
threads and a background writer overlaps accumulation with GPU execution.
Input batches are prepared once and reused across compatible checkpoints.
CUDA out-of-memory recovery splits only between windows; a single probe
population is never split. `--smoke` selects two windows per dataset.

Compilation specializes the fixed head/context/feature dimensions while keeping
population size dynamic. Fused bf16 operations have small rounding differences
from eager inference: validation on 95M epochs 5/10/15 across VB, VC and IBL
found at most 0.061% relative L2 difference in pooled vectors, with cosine
similarity at least 0.9999995. In a representative 700-neuron, 32-window batch,
forward time fell from 1.47 to 0.79 seconds on MIG45. A separate complete-pipeline
benchmark projected about 2h50m for all 613 sessions at all three checkpoints;
this estimate depends on the workload and excludes initial compilation.

`plan.json` records checkpoints, numerical policy, source fingerprints and
output mode. `progress.json` tracks extraction; `collections.json` and
`completed.json` identify published artifact collections. Only completed,
checksum-verified session shards can resume under an identical recipe. Use a
new work directory after changing source, numerical policy or output mode.
Run from a frozen source snapshot so concurrent development cannot invalidate
publication. The 95M production run uses
`artifacts/extraction_runs/nuclr-95m-probe-balanced-e5-e10-e15-fused-means/`.
Historical benchmark and extraction artifacts retain their original provenance.

Inside an allocated compute step, validate the pipeline with
`PYTHONPATH=.:tests .venv/bin/python -m unittest test_multi_extract test_artifacts`.
This checks metadata, observation counts, pooling, optional window export,
resumability and corruption detection. No tests or extraction run on a login node.

## Layerwise rate analysis

`scripts/extract_layerwise_embeddings.py` extracts the final NuCLR E30 and
NuCLR-RD E29 checkpoints from an existing multi-checkpoint plan. It reuses every
session, neuron and window in those published collections. It records the input
projection, both temporal blocks, the spatial and temporal residual stages of
each spatiotemporal block, and the output. Each stage is averaged over temporal
latents within a window, then over all windows per neuron. RD's output includes
only its 255 content coordinates; its intermediate stages have 256 dimensions.
The dedicated rate head is never included in this comparison.

```bash
bash scripts/run_existing_gpu.sh JOB_ID .venv/bin/python -u scripts/extract_layerwise_embeddings.py \
  --reference artifacts/extraction_runs/nuclr-and-rd-all-checkpoints \
  --work artifacts/extraction_runs/layerwise-final-checkpoints --workers 12
```

Run only when the GPU is free within the allocation. This runner saves session
means, metadata and checksums as separate artifact collections, avoiding the
storage cost of window activations at every stage. It checks forward parity
against the original model and compares final means with the existing output
collection for every session. Completed session shards can be reused after an
interruption with the same extraction recipe. Use only one writer per work directory.

Inside an existing compute step, run `scripts/analyze_layerwise_rates.py` with
`--extraction` pointing to the layer extraction work directory, `--source`
identifying the original `per_dataset_rate_encoding_trajectories_v1` analysis,
and `--workers 6`. It fits intercept-bearing linear regressions for raw Hz and
log1p Hz separately within VB, VC and IBL. All layers use the original five
animal folds, neurons and targets. Final-layer out-of-fold predictions must
match the earlier analysis. Probe weights, predictions, folds, metrics and
PNG/PDF/SVG figures publish under `artifacts/analyses/<analysis_id>/`;
`rate_analysis.json` in the work directory points to that artifact.

These scores measure linearly recoverable **neuron-average** rate. They do not
measure window-level decorrelation, nonlinear information, or generalization
to animals absent from encoder pretraining. Figures include the full R² scale
and an enlarged view of the same curves.

When explicitly authorized to interrupt training,
`scripts/interleave_layer_analysis.py` can run inside the same existing GPU
allocation. It waits for the next epoch checkpoint before terminating the old
training step, waits for that step to release its resources, then runs the argv
lists from its work directory's `commands.json`. Its `finally` block resumes
the existing six-run queue from the completed checkpoint even if analysis
fails. It requests no allocation. `training_pause.json` records the checkpoint;
`controller.log` records analysis and resumption. This controller is specific
to the existing single-dataset queue and its completed 12-collection prerequisite.

## Matched E10 visual-region comparison

`configs/extraction/nuclr_vb_only_e10_all_datasets.json` extracts the completed
VB-only NuCLR E10 encoder on all VB, VC and IBL recordings with the original
window selection and bf16 inference settings. Extraction preserves complete
probe populations; visual-region filtering happens only when fitting probes.

`scripts/compare_e10_visual_regions.py` compares that collection with the
published multi-dataset NuCLR E10 and NuCLR-RD E10 collections. Pass `--single`
and `--reference` extraction work directories and a separate `--work` analysis
directory inside an existing CPU allocation. It validates the requested
cohorts before waiting for the single-dataset extraction to publish. With
`--preflight-only`, it performs just that validation.

All three models use the same positive-rate neurons, window means, and five
stratified animal folds within each dataset. The exact six classes are VISal,
VISam, VISl, VISp, VISpm and VISrl. Unlike the previous five-animal eligibility
rule, this explicitly requested comparison includes IBL VISal (86 neurons
from three animals). Every training fold must contain all six classes; some
test folds can omit a class. Primary scores pool all held-out predictions and
report six-class balanced accuracy (chance 1/6). RD uses content coordinates.
The classifier is the existing shrinkage LDA with equal class priors.

Saved outputs include overall/fold scores, per-area recalls, predictions,
confusion counts, cohort identities, consumed payload digests, paired model
differences and figures. Confidence intervals resample animals 2,000 times
with fixed out-of-fold predictions; they do not capture encoder seed or probe
refit variability. E10 matches epoch count but does not match optimizer steps,
data exposure or learning-rate schedule: the VB-only run used a ten-epoch
schedule and the multi-dataset runs used thirty-epoch schedules. VC and IBL
were absent from the VB-only encoder's pretraining, although their labeled
training-fold neurons are used to fit their respective downstream probes.

### Single-dataset versus scaled E10 models

`scripts/run_e10_single_scaled_comparison.sh` extends the comparison to four
models per dataset: NuCLR single, NuCLR scaled, NuCLR-RD single, NuCLR-RD scaled.
"Single" means pretraining on the evaluated dataset only; "scaled" means
pretraining on VB+VC+IBL. Both RD probes exclude the dedicated rate coordinate.
The six-region task, animals, folds, and uncertainty calculation remain the same.

Run through `bash scripts/run_existing_gpu.sh JOB_ID bash
scripts/run_e10_single_scaled_comparison.sh` only on an idle existing allocation.
The runner validates the probe code, extracts missing single-dataset E10
embeddings (VB RD, VC both, IBL both), and then runs three parallel CPU probes
using that allocation's CPUs. VC/IBL checkpoints share loaded input batches.
The already published VB-only NuCLR and scaled collections are reused.
No allocation is requested. Extraction is resumable; outputs include all window
embeddings and unit means from full recordings, retaining optotagging exclusions.

`scripts/compare_e10_single_scaled.py` also runs separately when all inputs are
published. It compares source fingerprints and inference settings within each
dataset, validates E10/model identities, and checks exact metadata and window
agreement before probing. All previously evaluated scaled-model scores and the
VB-only NuCLR score must reproduce the earlier analysis before publication.
Overall scores, six pairwise differences per dataset, per-region recalls,
predictions, and PNG/PDF/SVG figures are saved in a new immutable analysis.
`artifacts/analysis_runs/e10-single-scaled-four-models/completed.json` points to it.
The E10 schedule/update-count caveat and limited IBL VISal animal support still
apply; this is not a matched-compute estimate of the effect of scaling.

The active four-model run was resumed from an isolated code snapshot after
unrelated training changes in the shared checkout triggered the source-integrity
guard. `artifacts/analysis_runs/e10-single-scaled-four-models/recovery.json`
records the active runtime and Slurm step, plus a separately verified fallback
snapshot at `runtime/`. Both reproduce the original source and package
fingerprint; all extraction integrity checks remain enabled. Use the recorded
active runtime and its `PYTHONPATH` when resuming this comparison, and first
check the active step to avoid starting duplicate recovery work.
