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
- [W&B workflow](docs/WANDB_WORKFLOW.md): training metrics and local storage.
- [Pretraining](docs/PRETRAINING.md), [extraction](docs/MULTI_CHECKPOINT_EXTRACTION.md),
  [collections and analyses](docs/COLLECTIONS.md), and [ZEN decoding](docs/ZEN_DECODING.md).
- [Agent instructions](AGENTS.md): read before doing work in this checkout.

Use Python 3.12 and install `requirements.txt` into a project environment only
on an authorized host/resource. On Betty, do not install, run numerical work,
or launch tests on the login node. Use only explicitly authorized compute resources.
Source datasets are external and remain unchanged.

## Where results go

Generated work lives under `artifacts/`: `.working/` for execution and recovery,
`checkpoints/`, `collections/`, and `analyses/` for durable products, and
`catalog/` for inventories and location records. Retained checkpoints
automatically enter the checkpoint inventory during training.

NuCLR and ZEN training send scalar metrics, training configuration, and the
Git commit when available to [W&B](https://forge.coreweave.com/wandb/nuclr-scaling/pretraining).
Checkpoints, embeddings, result files, figures, and code stay on the compute
host. Extraction, analysis, evaluation-only runs, and validation run locally
without W&B. See the [tracking policy](docs/WANDB_WORKFLOW.md).

Earlier experiment notes and validation results are preserved under
[docs/history](docs/history/WORKFLOW_NOTES.md).
