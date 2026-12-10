# Working in this project

Read [AGENTS.md](../AGENTS.md) first. [TARGET_WORKFLOW.md](TARGET_WORKFLOW.md)
defines the agreed organization; [CLEANUP.md](CLEANUP.md) records migration status.

## Before execution

1. Inspect local changes and preserve unrelated work. Check active jobs before
   relocating outputs or changing environments used by a running process.
2. Resolve exact scientific inputs: artifact IDs, checkpoint epochs, data
   release, selected sessions, QC, splits, activity windows, and representation.
   Use the artifact location resolver for historical paths; do not rewrite
   immutable manifests or assume workstation paths exist on Betty.
3. Select the authorized host and resources. Betty normally runs NuCLR and
   occasional ZEN training. Extraction/analysis normally use the workstation.
   Never run numerical work on the Betty login node. For this migration only,
   the user supplied existing allocation 11966481 for validation.
4. Choose a unique execution directory under `artifacts/.working/`. Configure
   W&B under `nuclr-scaling/pretraining` for NuCLR or ZEN training, or
   `nuclr-scaling/analysis` for extraction and downstream analysis.

## Execution and publication

Use the supported launchers with explicit inputs and an execution directory.
Record resolved configuration, code version and relevant uncommitted changes,
environment, command, host, resource allocation, start/end, and failure state.
Direct training configurations keep Hydra and W&B local data inside their
working directory. Never create top-level runs, outputs, results, figures, or
cache directories for new work.

Use the artifact store for reusable products. Published checkpoint, collection,
and analysis IDs identify exact recipes and inputs. Analyses include fitted
models, tables, and figures; they do not need a separate figures directory.
Retained epoch checkpoints publish while training continues. Mutable last/resume
snapshots remain working state. Preserve the frozen scientific configuration
when resuming; do not silently adopt today's defaults.

Every activity, including CPU analysis, records W&B inputs/outputs. Cross-project
artifact references connect NuCLR training, extraction, analyses, and ZEN.
Computation success and remote synchronization success are separate states.
Failed sync retains retryable evidence; never report an upload solely because a
local artifact was produced.

## Retention and recovery

Do not edit completed manifests or overwrite a published artifact with changed
results. Use catalog location mappings for moved legacy paths. Keep unique
historical output additions even if a neighboring manifest is duplicated.
Do not delete a working directory until its durable outputs, essential provenance,
and required remote synchronization have been checked. Failed jobs and resume
snapshots require an explicit retention decision.

The checkpoint inventory is derived from artifact records. Rebuild it after
recovery when necessary. It supplies actual local file locations for selecting
epochs. [Portable packages](PACKAGES.md) generate fixed selections for transfer
under `.working/packages/`; catalogs retain their inventories and receipts.
Build readiness and destination verification are distinct. Run payload hashing
and package validation on explicitly authorized compute. This migration does
not configure Globus, perform transfers, or modify
the workstation. Preserve references to workstation-only products as references.

## Validation and reporting

Run relevant tests on authorized compute, keeping the tests directory unchanged
for this cleanup. Check checkpoint publication/recovery, artifact integrity,
configuration resolution, training/resume, extraction, and downstream decoding
as appropriate. Keep synthetic validation outputs distinct from scientific runs
using purpose metadata within the same two W&B projects.

Report exact inputs, durable outputs, test results, W&B links and sync state.
Distinguish full payload verification, metadata-only checks, unavailable remote
files, and tests not run. Historical notes are evidence, not launch instructions.
