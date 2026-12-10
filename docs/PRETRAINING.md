# NuCLR pretraining

NuCLR trains the encoder representations. [ZEN](ZEN_DECODING.md) trains a
behavioral decoder using its selected input representation. The W&B project
`nuclr-scaling/pretraining` contains both kinds of training runs.

Use PARCC for NuCLR training under the restrictions in [AGENTS.md](../AGENTS.md).
This document does not authorize allocating or entering compute resources.

## Choose the scientific configuration

The following presets describe the current held-out/QC experiment family:

| Preset | Training population / model |
| --- | --- |
| `train_nuclr_allen_ibl_pretrain_qc_10m_parcc_30epochs` | Joint VB/VC/IBL, 10.5M encoder, 30 epochs. |
| `train_nuclr_allen_ibl_pretrain_qc_42m_parcc_30epochs` | Matched joint population, 42M encoder, 30 epochs. |
| `train_nuclr_vb_pretrain_parcc_30epochs` | VB pretraining sessions, 10.5M encoder, 30 epochs. |
| `train_nuclr_vb_pretrain_parcc_50k` | VB-only inductive, unchanged 88 pretraining sessions, 10.5M encoder, approximately 50,000 optimizer updates. |
| `train_nuclr_vc_pretrain_parcc_50k` | VC-only inductive, published 42-animal pretraining cohort, 10.5M encoder, approximately 50,000 optimizer updates. |
| `train_nuclr_ibl_pretrain_qc_10m_parcc_50epochs` | Neural-QC IBL pretraining population, 10.5M encoder, 50 epochs. |

Resolve each preset and inspect its registry and split manifest before choosing
it. The joint presets use 88 VB pretraining sessions, 58 VC sessions, and 391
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

Retained epoch checkpoints publish automatically with their configuration, source
provenance, and W&B relationship. Improved `best.pt` files also get immutable
snapshots. The mutable `last.pt` file remains working state. The generated
`artifacts/catalog/checkpoints.json` supplies epoch identities and actual file
locations for selection; the user operates transfers separately. Rebuild it with
`python -m src.artifacts.catalog --store artifacts` when recovering an interrupted
publication.

New products upload to W&B by default; failures leave retry receipts under
`artifacts/catalog/wandb/`. Use `scripts/sync_artifacts.py` to inspect and retry.
Historical reference-only artifacts remain references until explicitly uploaded.
An existing W&B record does not establish that its large payload is backed up.

Resuming an archived execution reads its frozen records and checkpoint through
the location catalog, then creates a fresh working execution. It never writes
into an immutable historical archive. Original and resumed runs are identified
separately. Optional legacy tensor-collector exports publish as explicitly typed
collection artifacts; they are distinct from the standard extraction schema.

See [migration validation](MIGRATION_VALIDATION.md) for current checks and limits,
and [validation history](history/VALIDATION.md) for earlier numerical evidence.
