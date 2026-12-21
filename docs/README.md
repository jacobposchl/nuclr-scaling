# Project documentation

Current operating guidance and dated evidence serve different purposes.
The [migration record](CLEANUP.md) describes the earlier storage and W&B migration.

## Current guidance

| Document | Purpose |
| --- | --- |
| [Setup](SETUP.md) | Python, dependencies, data locations, and environment verification. |
| [Workflow](WORKFLOW.md) | Host selection, execution records, artifact provenance, and agent procedure. |
| [W&B workflow](WANDB_WORKFLOW.md) | Training metrics, local provenance, and historical W&B records. |
| [Pretraining](PRETRAINING.md) | NuCLR configurations, launch paths, and resume rules. |
| [VB on the RTX 5090](VB_RTX5090.md) | Workstation benchmarks, memory and throughput settings, and numerical checks for 84-pair updates. |
| [Extraction](MULTI_CHECKPOINT_EXTRACTION.md) | Single/multiple checkpoint embedding extraction. |
| [Collections and analyses](COLLECTIONS.md) | Artifact recipes, dataset choices, and analysis methods. |
| [Portable packages](PACKAGES.md) | Select checkpoints and embeddings into verified folders for user-operated transfers; verify and import received packages. |
| [VC optotagging](VC_OPTOTAGGING.md) | Original-NWB tagging criteria, versioned labels, and validation. |
| [ZEN decoding](ZEN_DECODING.md) | Decoder methods, reference splits, input collections, and task-specific checks. |
| [Migration validation](MIGRATION_VALIDATION.md) | Current checks, preservation evidence, and limits. |
| [Agreed target](TARGET_WORKFLOW.md) | Storage, machine roles, scientific identity, and tracking conventions. |

## Historical evidence

- [Workflow and experiment notes](history/WORKFLOW_NOTES.md): the former long
  README, including the dated training plans and observations.
- [Porting notes](history/PORTING.md): original implementation decisions and
  the validation limits at that stage.
- [Validation history](history/VALIDATION.md): dated checks, environments,
  timings, and limitations.
- [Downstream analysis records](history/ANALYSES.md): preserved methods,
  results, figures, and interpretations from the extraction notebook.
- [Old probe-QC checkpoint annotations](old_probe_qc_checkpoints.json):
  historical scientific provenance, retained independently of transfer inventories.

Run commands from the repository root. Historical commands refer to the inputs,
paths, and resources available at the time; they are not automatic launch instructions.
