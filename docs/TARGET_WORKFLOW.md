# Agreed research workflow

Updated 2026-12-14. [CLEANUP.md](CLEANUP.md) records the earlier migration.

## Scope and machine roles

Betty normally runs NuCLR pretraining and occasional ZEN decoder training.
The workstation normally runs extraction, downstream analysis and ZEN
decoding. Both use the same scientific identities and tracking policy.
Follow the [operating procedure](WORKFLOW.md) before execution.

## One local artifact tree

```text
artifacts/
  .working/     execution state, logs, caches, recovery files
  checkpoints/  retained NuCLR and ZEN checkpoints and their provenance
  collections/  embedding collections and their provenance
  analyses/     results, fitted models, tables, figures, retained evidence
```

There is no separate top-level runs, results, figures, outputs, or cache folder.
Local working directories contain execution records and recovery state. A completed product is published into durable artifact
storage, with the essential configuration and input identities needed to use it.
Caches and incomplete work remain under `.working/`. Do not remove working state
until durable outputs and local provenance have been verified.

Retained epoch checkpoints are published during training, after a successful
atomic checkpoint write. Rolling resume files remain mutable working state.
The trainer records retained epochs in the run's `checkpoint_artifacts.json`
before retiring working copies. Recover a failed publication by verifying the
owned artifact and the retained source before retrying.

[Portable packages](PACKAGES.md) keep transport inventories and receipts inside
the selected package under `.working/packages/`.
They preserve artifact IDs and provide one folder for user-operated transfers.
Globus configuration, transfer operation, and workstation changes remain separate.

## Scientific identity and migration

Preserve existing artifact IDs and immutable manifests. Eden's local SQLite
registry records host locations and exact versions. Pass only the selected
inputs needed by the job using the [workflow](WORKFLOW.md#finding-and-registering-versions). Moving a file must not invent a new
scientific result or erase its original provenance. New outputs record exact
inputs, dataset release, splits/QC, configuration, code/environment, and method.
Model size and epoch alone do not identify an experiment.

Verify duplicate bytes before consolidating copies. Preserve unique additions
as separate products. Keep remote-only references with their original host and
location; absence on Betty is not evidence that the science should be deleted.
Frozen historical configurations describe the original execution and are not
silently rewritten to resemble a new experiment.

## Training and lineage

Only NuCLR and ZEN training use [W&B](WANDB_WORKFLOW.md) for tracking and
visualization. Local manifests identify the inputs and outputs at each step.

```text
NuCLR training -> checkpoint -> extraction -> collection -> analysis
                                               |
                                               +-> ZEN decoder training
```

Comparisons record all inputs. Keep the same parent links even when a run
has no W&B ID. Use the host and local artifact ID to locate the payload.

## Agent instructions

[WORKFLOW.md](WORKFLOW.md) is the operating procedure. Keep the root README
brief, AGENTS as the entry point, and detailed instructions under docs. Use the
single pinned requirements file. Retain tests and historical evidence.
