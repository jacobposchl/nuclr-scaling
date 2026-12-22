# NuCLR pretraining

NuCLR trains the encoder representations. [ZEN](ZEN_DECODING.md) trains a
behavioral decoder using its selected input representation. The W&B project
`nuclr-scaling/pretraining` contains both kinds of training runs.

Use PARCC for NuCLR training under the restrictions in [AGENTS.md](../AGENTS.md).
This document does not authorize allocating or entering compute resources.

## How an optimizer update is assembled

Each rank draws its usual windows, creates both views and applies the configured
unit dropout once per view. A worker collects one update on CPU. It puts the
heaviest pairs first into the lightest micro-batches with room, using the sum
of retained neurons across both views as the weight. Both views stay together.
Only one micro-batch moves to the GPU at a time. The sampler, micro-batch
capacities, loss weighting, final partial update and scheduler cadence are
unchanged. Worker assignment and floating-point order can change, so the same
seed need not reproduce an older trajectory bit for bit.

The NuCLR training entry points enable PyTorch expandable CUDA segments before
loading torch. This helps reuse reserved memory as activation sizes vary.
It cannot make live tensors fit a device with insufficient memory. Each worker
prefetches one update, so account for CPU and shared memory when choosing
the worker count. GPU capacity checks should use the actual training split.

## Choose the scientific configuration

The following presets describe the current held-out/QC experiment family:

| Preset | Training population / model |
| --- | --- |
| `train_nuclr_allen_ibl_pretrain_qc_10m_parcc_30epochs` | Joint VB/VC/IBL, 10.5M encoder, 30 epochs. |
| `train_nuclr_allen_ibl_pretrain_qc_42m_parcc_30epochs` | Matched joint population, 42M encoder, 30 epochs. |
| `train_nuclr_vb_pretrain_parcc_30epochs` | VB pretraining sessions, 10.5M encoder, 30 epochs. |
| `train_nuclr_vb_pretrain_parcc_50k` | VB-only inductive, unchanged 88 pretraining sessions, 10.5M encoder, approximately 50,000 optimizer updates. |
| `train_nuclr_vc_pretrain_parcc_50k` | VC-only inductive, published 42-animal pretraining cohort, 10.5M encoder, approximately 50,000 optimizer updates. |
| `train_nuclr_joint_inductive_probe_window_150k` | Inductive VB88/VC42/IBL391 with [probe-window sampling](#joint-probe-window-pretraining), batch 126, 41 epochs and 149,978 updates. |
| `train_nuclr_joint_stimulus_150k` | Same joint cohort and exposure with [stimulus-matched positives](#stimulus-matched-positives) in VB and VC. |
| `train_nuclr_ibl_pretrain_qc_10m_parcc_50epochs` | Neural-QC IBL pretraining population, 10.5M encoder, 50 epochs. |

Resolve each preset and inspect its registry and split manifest before choosing
it. The older joint 30-epoch presets use 88 VB pretraining sessions, 58 VC sessions, and 391
neural-QC-eligible IBL pretraining sessions. Those joint presets hold out the VB
and IBL evaluation populations and include all 58 VC sessions. Equal epochs
across different populations do not imply equal numbers of training updates.

The VB-only 50,000-update preset retains `configs/splits/vb_pretrain_only.json`:
88 pretraining sessions (the existing 73 train plus 15 validation sessions), with
15 evaluation sessions held out by animal. These are session counts, not animal
counts. It starts from fresh weights and uses the compiled full-B200 settings:
effective batch 84, micro-batch 21, four accumulation passes. The 37,598 sampled
window pairs form 1,790 micro-batches and 448 optimizer updates per epoch, including
a final partial update of 42 pairs. Thus **112 epochs = 50,176 updates**. The
learning-rate schedule spans the new 112-epoch budget; this is a new run rather
than a continuation of the completed 30-epoch model. The held-out sessions supply
no training windows or online evaluation. Source-retained units, non-optotagging
periods, view settings, and checkpoint cadence match the existing VB setup.

The separate VC-only inductive preset uses
`configs/splits/vc_pretrain_only.json`: 42 pretraining animals and 16 held-out
animals, matching the cohort boundary used in [VC label reporting](VC_OPTOTAGGING.md).
The encoder trains on all source-retained neurons and available non-optotagging
periods from the 42 animals. Optotagging labels do not select training neurons.
The 16 animals supply no training windows, online validation, or model selection;
their split metadata is checked for animal overlap. The within-recording
`train+val` setting selects available time within the pretraining animals and
does not add held-out animals.

This preset retains the standard 20-second paired views (maximum separation
120 seconds), unit dropout, BF16, and 10.5M NuCLR encoder. On one full B200,
effective batch 84 comprises four micro-batches of 21 window pairs. Sampling is
proportional to available recording duration, with new sampled views each epoch.
The learning rate warms up for one epoch to 0.0005, then follows the existing
cosine schedule. Retained checkpoints publish every five epochs; `last.pt` is
saved every epoch.

The audited 42-animal population has 29,447 source-retained units and produces
19,610 sampled window pairs per epoch. The production loader drops the final
17 pairs to form 933 micro-batches: 233 full updates of 84 pairs and one final
update of 21 pairs. Thus **234 optimizer updates per epoch** and **214 epochs =
50,076 updates**. This is the preset's fixed epoch budget; these are optimizer
steps rather than forward/backward micro-batches.

`scripts/validate_vc_pretraining.py --output <unique-working-directory>` audits
the cohort and both view domains, runs two production epochs with the intended
long-run schedule, restores the first epoch checkpoint through the production
loader, and checks finite gradients and a largest-population memory stress case.
Use `--audit-only` to count windows and optimizer updates first. Both modes require
an existing authorized allocation; use `scripts/run_existing_gpu.sh <job-id>`.
Validation outputs are explicitly marked and are not the full scientific run.

### Joint probe-window pretraining

The [150k preset](../configs/train_nuclr_joint_inductive_probe_window_150k.yaml)
uses the [inductive split](../configs/splits/allen_ibl_inductive_pretrain_probe_qc.json).
All three datasets contribute only pretraining sessions during optimization.
IBL probes marked FAIL are excluded.

| Dataset | Pretraining sessions | Held-out sessions | Pairs per epoch | Target share |
| --- | ---: | ---: | ---: | ---: |
| VB | 88 | 15 | 222,177 | 48.21% |
| VC | 42 | 16 | 112,102 | 24.33% |
| IBL | 391 | 29 | 126,550 | 27.46% |
| Total | 521 | 60 | 460,829 | 100% |

Both temporal views come from the same probe. The
[sampler](../src/samplers/probe_window.py) sums `floor(duration / 20s)` across
valid intervals for each probe. It draws that many pairs with fresh continuous
start times each epoch. Longer recordings contribute more pairs. Each effective
batch approximates the dataset shares above, with cumulative deficits determining
rounding. The [trainer](../src/trainers/probe_window_pretrainer.py) checks the
configured capacities and requires one GPU.

Two micro-batches of 63 form an effective batch of 126. Each valid probe pair
contributes equally to the positive and negative loss terms. The final 47 pairs
retain their actual weight. This gives 3,657 full updates plus one partial
update per epoch, or **149,978 updates over 41 epochs**. The schedule has one
warmup epoch. Retained checkpoints and rolling resume state are saved every epoch.

#### Stimulus-matched positives

The [stimulus preset](../configs/train_nuclr_joint_stimulus_150k.yaml) keeps
the split, original per-probe capacities, augmentations, same-neuron positives,
equal-probe loss and schedule above. Only VB and VC override the 120-second
limit. Each first view is uniform over the continuous starts where a complete
20-second window fits inside one labeled epoch and the valid recording.
The second start is independently uniform across all such starts with the
same label on the same insertion, including repeated blocks. The views may
overlap. Labels describe stimulus types, without matching individual images
or trials. Removing the cap also changes the distribution of time differences.

Gabors take precedence over the overlapping VB spontaneous annotation.
Post-Gabor gray screen is distinct from other spontaneous intervals. Separate
movie and grating labels, active behavior and passive replay stay distinct.
Unlabeled time, gaps and straddling windows are ineligible. The registry reads
native VC epochs or verified sidecars and selects the private repaired session
816200189 on Betty. IBL keeps the original two-view sampler and its 120-second cap.

The full-B200 preset enables Triton recomputation for all six temporal attention
layers (`triton_kernels=temporal`). The optional `temporal_ffn` mode also fuses
the feed-forward projections, GEGLU and dropout. The `stock` control keeps the
original compiled kernels with the same sampling policy. These modes preserve
checkpoint keys. The source kernels come from revisions `5ce7cc5` and `7475e9c`.
Use the same implementation for a matched time-only control by overriding
`views.same_stimulus_datasets=null` and choosing a distinct tracking name.

Run checks only on authorized resources from the selected checkout. Each
validation requires its own output path and saves no training weights.

- CPU — `python -m scripts.validate_stimulus_pairs --output <path>`
  checks a full epoch of timestamps, exact IBL replay and one tokenized
  optimizer batch. Add `--workstation` for the workstation data root.
- Full B200 — `python -m scripts.validate_probe_window_pretraining --config train_nuclr_joint_stimulus_150k --output <new-path> --artifact-root <store> --warmup-updates 3 --timed-updates 8`.
  Add `--triton-kernels temporal_ffn` to check the optional mode. Inspect
  `kernel_check` for fixed-input loss, output and gradient errors and timing.
  The check requires absolute loss difference below 0.02, relative L2 output
  error below 3% and gradient error below 5%. Fixed micro-batch timing excludes
  data loading and optimizer work. Use the timed live updates for throughput.
- For authorized training, pass `--config train_nuclr_joint_stimulus_150k` to
  `scripts.run_allen_pretraining`. Match the validated mode with
  `--override triton_kernels=<mode>`. Use the original frozen config on resume.

#### Execution and tracking

- The [benchmark](../scripts/benchmark_probe_window_batches.py) measures input
  stalls, CPU and GPU activity, throughput and peak memory. It supports
  `--stress` for the largest probe. Compare throughput at fixed sample exposure
  when changing batch size. The original preset used 56 loader processes on
  28 logical CPUs with one math thread each to overlap reads.
- The [validator](../scripts/validate_probe_window_pretraining.py) checks
  deterministic sampling, exposure, batch composition, gradients, the partial
  tail and largest-probe memory. By default it runs 20 warmup and 100 timed
  updates on disposable weights. Both diagnostics save `resolved_config.yaml`
  and `result.json` with a local per-update loss trace and no W&B run.
- The [stage runner](../scripts/run_joint_probe_window.sh) checks the frozen
  source and validation receipt before training. Only authorized pretraining
  uses the [training logger](WANDB_WORKFLOW.md). It inherits the launch mode.
- Extraction reads the frozen registry and split manifest, including all 581
  sessions with pretraining and held-out labels preserved. It computes neuron
  means over eligible complete 20-second windows without probe dropout. The
  local `extraction-receipt.json` links the training run ID to each verified
  epoch, collection ID and path. No W&B sync is needed.

The [original supervisor](../scripts/run_joint_probe_window_pipeline.py)
chains validation, training and extraction in an existing Betty allocation.
**It cancels the supplied allocation after successful extraction.** Its
supervisor mode requires explicit authorization for the whole sequence and
allocation release. A failed stage stops the chain. Historical receipts and
plans do not authorize a new launch or cancellation. Follow the
[execution rules](WORKFLOW.md) for new work.

### Earlier configurations

Older full-population, rate-separated, probe-balanced, and scaling experiments
remain documented in [the historical workflow notes](history/WORKFLOW_NOTES.md).
Their checkpoints and scientific provenance are retained.

## Execution records

Every new execution uses a unique directory under `artifacts/.working/`. Direct
`train.py` configurations accept `output_dir` for working checkpoints, W&B local
files, and Hydra metadata. Retained checkpoints publish into
`artifacts/checkpoints/` during training; working state is separate.

The recorded single-GPU wrapper `scripts/run_allen_pretraining.py` uses its
optional `--output` directory (otherwise a unique working path), freezes dataset
selections, and records resolved
configuration and status. Its existing-allocation wrapper is
`scripts/launch_existing_allen_gpu.sh`. Direct `train.py` launches can use
multiple visible GPUs. The wrapper's single-GPU restriction still applies.

For direct launches, Hydra metadata is under `output_dir/hydra/`; the old
top-level `outputs/` destination is no longer a current default. Direct launches
and the wrapper are not yet identical in their status/provenance recording.
Follow [the workflow checklist](WORKFLOW.md) until that integration is completed.

## Resume and outputs

Resume recorded experiments from their frozen configuration. Keep their dataset,
split, batch policy, epoch budget, checkpoint cadence, and schedule. The wrapper
rejects new-run overrides on resume. Preserve original checkpoints and source
snapshots; the cleanup does not rewrite them.

Checkpoints include model and training state. RNG/dataloader state is not fully
captured, so resume is not a bitwise continuation of the sample sequence.
Retained epochs and rolling `last.pt` serve different purposes; downstream
extraction should identify an exact retained checkpoint.

Retained epoch checkpoints publish locally with their configuration, source
provenance, and training run ID when available. Improved `best.pt` files also get immutable
snapshots. The mutable `last.pt` file remains working state. The generated
`artifacts/catalog/checkpoints.json` supplies epoch identities and actual file
locations for selection; the user operates transfers separately. Rebuild it with
`python -m src.artifacts.catalog --store artifacts` when recovering an interrupted
publication.

[W&B tracking](WANDB_WORKFLOW.md) records training curves, settings and the
Git commit when available. Checkpoint files, code, Git diffs and embedding
exports stay on the host. Resuming from a checkpoint never uploads its bytes.

Resuming an archived execution reads its frozen records and checkpoint through
the location catalog, then creates a fresh working execution. It never writes
into an immutable historical archive. Original and resumed runs are identified
separately. Optional legacy tensor-collector exports publish as explicitly typed
collection artifacts; they are distinct from the standard extraction schema.

See [migration validation](MIGRATION_VALIDATION.md) for current checks and limits,
and [validation history](history/VALIDATION.md) for earlier numerical evidence.
