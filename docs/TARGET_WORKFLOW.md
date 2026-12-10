# Agreed research workflow

Updated 2026-12-07. This is the agreed design; [CLEANUP.md](CLEANUP.md) records
implementation and validation status.

## Scope and machine roles

This migration changes the Betty checkout, its local scientific outputs, and
W&B organization. Workstation changes and Globus operation or transfer testing
are separate work. NuCLR pretraining and occasional ZEN decoder training run on
Betty; extraction, downstream analysis, and most ZEN decoding normally run on
the workstation. Both use the same scientific identities and methods.

Use only explicitly authorized compute resources. The login node is for source
and metadata work. Allocation 11966481 was supplied for this migration's tests;
it does not authorize later allocations.

## One local artifact tree

```text
artifacts/
  .working/     execution state, logs, caches, pending sync, recovery files
  checkpoints/  retained NuCLR and ZEN checkpoints and their provenance
  collections/  embedding collections and their provenance
  analyses/     results, fitted models, tables, figures, retained evidence
  catalog/      generated indexes, location mappings, synchronization records
```

There is no separate top-level runs, results, figures, outputs, or cache folder.
W&B retains the searchable execution history; local working directories support
execution and recovery. A completed product is published into durable artifact
storage, with the essential configuration and input identities needed to use it.
Caches and incomplete work remain under `.working/`. Do not remove working state
until outputs are durable and required synchronization has been verified.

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

## Two W&B projects

| Project | Contents |
| --- | --- |
| `nuclr-scaling/pretraining` | NuCLR pretraining and ZEN decoder training with associated evaluation; checkpoint outputs. |
| `nuclr-scaling/analysis` | Embedding extraction, downstream representation analyses, comparisons, figures and result tables. |

ZEN is a decoder. `pretraining` is the agreed organizational umbrella for both
kinds of training. There are no separate embedding, ZEN, or sandbox projects.
Preserve useful historical runs, artifacts, histories, and reports before
retiring `research` and `sandbox`.

Use job type, model family, study/group, dataset, checkpoint epoch, collection
IDs, evaluation split, host, and purpose as searchable fields. Engineering
checks use a validation purpose/tag within the relevant project. Scientific
pilots remain associated with the experiments they support.

Register explicit artifact inputs and outputs across projects:

```text
NuCLR training -> checkpoint -> extraction -> collection -> analysis
                                               |
                                               +-> ZEN decoder training
```

Comparisons record all inputs. Names and tags help discovery; they do not replace
lineage. Preserve local scientific IDs when remote record IDs differ.

## Tracking and remote storage

Standard workflows track automatically, including CPU analyses. Track
computation status separately from synchronization. Retain a retryable local
record if W&B is unavailable. Upload configurations, metrics, figures, and small
results; state accurately whether large payloads are uploaded or only referenced.
A W&B external reference is not a backup of a local checkpoint or embedding.
The repository must expose actual synchronization status, not infer success from
a completed computation.

## Agent instructions

[WORKFLOW.md](WORKFLOW.md) is the operating procedure. Keep the root README
brief, AGENTS as the entry point, and detailed instructions under docs. Use the
single pinned requirements file. Retain tests and historical evidence.
