# NuCLR scaling

NuCLR representation learning from neural recordings, embedding extraction,
downstream representation analyses, and ZEN behavioral decoding across Allen
Visual Behavior, Allen Visual Coding, and IBL datasets. ZEN is a decoder.

PARCC Betty is used for NuCLR pretraining and occasional ZEN training. The
workstation handles extraction, downstream analyses, and most ZEN decoding.
Both use the same code and scientific provenance conventions.

## Start here

- [Documentation index](docs/README.md): setup, methods, and historical records.
- [Setup](docs/SETUP.md): the single pinned `requirements.txt` and host prerequisites.
- [Workflow](docs/WORKFLOW.md): machine roles, working storage, artifacts, and agent procedures.
- [W&B workflow](docs/WANDB_WORKFLOW.md): the two projects, checkpoint inventory, and upload status.
- [Pretraining](docs/PRETRAINING.md), [extraction](docs/MULTI_CHECKPOINT_EXTRACTION.md),
  [collections and analyses](docs/COLLECTIONS.md), and [ZEN decoding](docs/ZEN_DECODING.md).
- [Agent instructions](AGENTS.md): read before doing work in this checkout.

Use Python 3.12 and install `requirements.txt` into a project environment only
on an authorized host/resource. On Betty, do not install, run numerical work,
or launch tests on the login node. Use only explicitly authorized compute resources.
Source datasets are external and remain unchanged.

## Cleanup status

Generated work lives under `artifacts/`: `.working/` for execution and recovery,
`checkpoints/`, `collections/`, and `analyses/` for durable products, and
`catalog/` for inventories and synchronization records. Retained checkpoints
automatically enter the checkpoint inventory during training.

W&B uses [pretraining](https://forge.coreweave.com/wandb/nuclr-scaling/pretraining)
for NuCLR and ZEN training and
[analysis](https://forge.coreweave.com/wandb/nuclr-scaling/analysis) for extraction
and downstream analysis. The
[checkpoint inventory](https://forge.coreweave.com/wandb/nuclr-scaling/pretraining/runs/checkpoint-inventory)
lists retained epochs and their Betty locations. The
[all-product inventory](https://forge.coreweave.com/wandb/nuclr-scaling/analysis/artifacts/artifact-inventory/artifact-inventory/v1)
indexes collections, analyses, and archives alongside checkpoints, with explicit
upload status. New published products upload
by default. Historical external file references remain references;
they do not mean that checkpoint or embedding payloads are remotely backed up.
See [migration status](docs/CLEANUP.md) and [validation](docs/MIGRATION_VALIDATION.md)
for preservation evidence and the checks performed.

Earlier experiment notes and validation results are preserved under
[docs/history](docs/history/WORKFLOW_NOTES.md).
