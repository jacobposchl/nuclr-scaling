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
  catalog/      generated indexes, location mappings, historical receipts
```

There is no separate top-level runs, results, figures, outputs, or cache folder.
Local working directories contain execution records and recovery state. A completed product is published into durable artifact
storage, with the essential configuration and input identities needed to use it.
Caches and incomplete work remain under `.working/`. Do not remove working state
until durable outputs and local provenance have been verified.

Retained epoch checkpoints are published during training, after a successful
atomic checkpoint write. Rolling resume files remain mutable working state.
Publication is recoverable after interruption. The checkpoint catalog is rebuilt
from authoritative artifact records, not maintained as a manual transfer bundle.

A checkpoint entry identifies its run, model, dataset, epoch/step, checksum,
size, local file location, and W&B record when available. The December 10
extension adds [portable packages](PACKAGES.md): generated selections under
`.working/packages/`, with inventories and receipts under `catalog/packages/`.
They preserve artifact IDs and provide one folder for user-operated transfers.
Globus configuration, transfer operation, and workstation changes remain separate.

## Scientific identity and migration

Preserve existing artifact IDs and immutable manifests. Physical locations are
resolved through a separate relocation map. Moving a file must not invent a new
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
