# IMPORTANT - ALWAYS READ & FOLLOW IN ORDER

1) You are on a login node, not a compute node. Do not run processes that use up compute. 
2) Do not open a compute node. 
3) When asking for an explanation, respond about methodology, not code-level details unless prompted. 

## Project workflow

Read [docs/WORKFLOW.md](docs/WORKFLOW.md) before changing workflows or preparing
an experiment. Use [docs/README.md](docs/README.md) for detailed methods and
[docs/CLEANUP.md](docs/CLEANUP.md) for the current work order and unfinished items.
Keep historical evidence under `docs/history/`; it is not a current launch plan.

The authorized Betty migration includes repository organization, code, and W&B.
Use `artifacts/.working/` for execution state and `artifacts/checkpoints/`,
`artifacts/collections/`, and `artifacts/analyses/` for durable products.
`artifacts/catalog/` holds rebuildable indexes and relocation records.
W&B uses `pretraining` for NuCLR and ZEN decoder training, and `analysis` for
extraction and downstream analyses. ZEN is a decoder. Preserve historical
records and artifacts before retiring old W&B projects.

The user explicitly authorized existing allocation `11966481` for migration
validation on 2026-12-07. Use steps inside that allocation, without requesting
a new allocation or running numerical work on the login node. This exception
expires with that allocation; it is not authorization for future compute jobs.
Workstation changes and Globus setup, operation, and transfer testing are outside
this migration's scope.

Preserve existing scientific outputs, frozen run sources/configurations, and
unrelated working-tree changes. Keep `tests/` as is. Report validation and W&B
synchronization separately from computation status.
