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
| `train_nuclr_ibl_pretrain_qc_10m_parcc_50epochs` | Neural-QC IBL pretraining population, 10.5M encoder, 50 epochs. |

Resolve each preset and inspect its registry and split manifest before choosing
it. The joint presets use 88 VB pretraining sessions, 58 VC sessions, and 391
neural-QC-eligible IBL pretraining sessions. VB and IBL evaluation populations
are held out; VC has no session holdout in this family. Equal epochs across
different populations do not imply equal numbers of training updates.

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
