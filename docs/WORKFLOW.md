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
   Never run numerical work on the Betty login node. Use an explicitly
   authorized allocation for computation.
4. Choose a unique execution directory under `artifacts/.working/`.
   Follow the [training-only W&B policy](WANDB_WORKFLOW.md) on both hosts.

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

Use local manifests to trace inputs and outputs. Only NuCLR pretraining and
ZEN decoder training use W&B for metrics and configuration. Keep source code,
figures, files and artifact relationships on the host. Extraction, analysis,
standalone evaluation and validation must work without W&B. Never add a W&B
call to an artifact store or analysis script.

## Finding and registering versions

Eden keeps `jobs.sqlite` locally. On a compute host, the store reads immutable
`manifest.json` files by kind and full ID. A working trainer also records
retained epochs in `checkpoint_artifacts.json`. Resolve a version on the host
where it will run. A package copy is a valid input only when it is complete.
Never open or copy the Eden database on Penn.

From a checkout of Eden Compute with the registry CLI, select a reviewed copy.
Replace the placeholders with the local configuration and exact identity.

```text
python -m eden_compute.registry --config CONFIG lookup --project nuclr-scaling --kind checkpoint --id ID
python -m eden_compute.registry --config CONFIG handoff --project nuclr-scaling --host workstation --id ID --select ID=/absolute/checkpoint.pt
```

Repeat `--id` and, for ambiguous versions, `--select`. Pass the returned JSON
as **one argument** to a supported command on the same host. No shell startup
changes, second registry or file at a retired path are needed. For example, on
authorized compute, a full checkpoint verification uses

```text
python -m src.artifacts.cli --store /path/to/artifacts --host workstation --eden-inputs 'HANDOFF_JSON' show checkpoints ID
```

The placeholders represent the actual JSON and ID. When using Eden Compute,
give the JSON as one item in the argument list, without shell quote characters.
A host argument declares the expected host. It does not detect the machine or
authorize a job. Prefer native store lookup by ID for ordinary inputs. Large
jobs such as 34 collections and 34 checkpoints may exceed Eden's combined
argument limit. Pass only exceptional locations and resolve the other IDs in
the chosen store. If all inputs are package-local, use its artifact root for
read-only commands. Import verified packages into a writable destination before
publication. Never save outputs in a received package.

The artifact CLI, package planner, staged transfer, inductive trajectory
decoder, [multi-checkpoint extraction](MULTI_CHECKPOINT_EXTRACTION.md) and
registration helper accept `--host` and `--eden-inputs`. Python callers can
use `ArtifactStore(root, inputs=parse_handoff(text, host))` with `parse_handoff`
from `src.artifacts.inputs`. Other historical launchers still expect native IDs
or verified local paths. For stand-alone legacy weights the original manifest
and reference must remain under the chosen root. The payload is checked against
the recipe SHA-256. Matching digests never merge scientific identities.

On authorized host compute, emit registration evidence for selected IDs after
full file verification. Run separately by kind, repeating `--id` as needed.

```text
python scripts/artifact_registration.py --store /path/to/artifacts --host workstation --kind collection --id ID
```

Choose `checkpoint`, `collection` or `analysis`. Only use `--copy` for an
existing logical version whose manifest timestamp differs. Check metadata
differences first. Copy evidence retains parent IDs and file digests while
preserving the primary manifest's metadata on Eden. The command prints JSON
and does not register anything. Review that evidence before the Eden registry
dry run and guarded write. A NuCLR publication alone never updates SQLite.
Job receipts, host selection, data transfers and launch authorization are
separate.

The decoder checks the exact collection-to-checkpoint edges, run and epoch,
then compares training sessions to held-out sessions. It requires the original
run configuration and split or equivalent frozen evidence. A weights-only
transfer cannot supply missing training evidence. The result records the
source and digest of the configuration and split for each checkpoint.

## Retention and recovery

Do not edit completed manifests or overwrite a published artifact with changed
results. Resolve moved inputs by their verified ID and host. Keep unique
historical output additions even if a neighboring manifest is duplicated.
Do not delete a working directory until its durable outputs, essential provenance,
and local file integrity have been checked. Failed jobs and resume
snapshots require an explicit retention decision.

[Portable packages](PACKAGES.md) retain their own inventories, dependency
evidence and verification receipts in the package directory.
Build readiness and destination verification are distinct. Run payload hashing
and package validation on explicitly authorized compute. This migration does
not configure Globus, perform transfers, or modify
the workstation. Preserve references to workstation-only products as references.

NuCLR never updates the root `artifacts/catalog/` directory. Existing legacy
receipts and relocation prefixes remain optional read-only evidence. Keep the
historical material until its owners have verified the replacement on every
affected host. The old `migrate_local_storage.py --apply` operation is retired
because it required global redirects. Inspection and verification remain
available. Commit `acdfc6d` preserves the historical implementation. Directory
publication retains its working source for review.

The inventory commands `scripts/publish_checkpoint_catalog.py` and
`scripts/publish_artifact_catalog.py` now compute reports on demand. The latter
retains its allocation check. Use `--output` with a new file outside the store
only when a report is needed. They never rebuild a persistent runtime index.

## Validation and reporting

Run relevant tests on authorized compute. Check checkpoint recovery, artifact
integrity, configuration resolution, training/resume, extraction and downstream
decoding as appropriate. Use local fixtures and a mocked SDK for tracking tests.

Report exact inputs, durable outputs, test results and any training run link.
Distinguish full payload verification, metadata-only checks, unavailable remote
files, and tests not run. Historical notes are evidence, not launch instructions.
