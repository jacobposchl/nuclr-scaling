# W&B for training

The same policy applies on the Penn workstation and PARCC Betty.

| Activity | W&B | Files on the compute host |
| --- | --- | --- |
| NuCLR pretraining | Loss, learning rate, optimizer step and other scalar metrics | Checkpoints and training state |
| ZEN decoder training | Training curves and scalar validation/test scores | Checkpoints, per-recording results and figures |
| Embedding extraction | Disabled | Embedding collections |
| Analysis, plotting, evaluation-only runs, benchmarks and validation scripts | Disabled | Results, figures and execution records |

## Training

Both trainers use [nuclr-scaling/pretraining](https://forge.coreweave.com/wandb/nuclr-scaling/pretraining).
The [training logger](../src/training_tracking.py) allows numeric metrics,
run identity, training configuration, and the Git commit when available.
W&B can display system metrics during training. The SDK maintains its own
run records. Code snapshots, Git diffs, console logs, package lists, media,
tables and scientific files stay on the host.

Training defaults to online tracking. Use `WANDB_MODE=disabled` to skip
SDK initialization or `WANDB_MODE=offline` to keep training telemetry locally.
A disabled launch takes precedence over a saved online configuration.
Validation metrics within training belong to that run. A standalone check or
`eval_only=true` creates no run. Keep credentials out of training settings.

## Finding outputs

Select the retained epoch by [artifact ID and host](WORKFLOW.md#finding-and-registering-versions). Follow the local artifact IDs and parent links in
`manifest.json` from analyses to collections and checkpoints. An available
training run ID and URL in checkpoint provenance identify the training curves.
The working directory holds run logs and optional training figures under
`figures/<run_id>/`. Scripts using `tracked_execution` also write local status
under `artifacts/.working/executions/<id>/execution.json`.

Publishing means finalizing a local artifact. Creation, reuse, checkpoint
resume, and downstream training never enqueue W&B uploads. Verify the local
payload before cleanup and use [portable packages](PACKAGES.md) for transfers.
Use the Eden registry for exact versions and locations. Link scientific evidence from Obsidian.
Include the W&B link only for tracked training.

## Historical records

The former [analysis project](https://forge.coreweave.com/wandb/nuclr-scaling/analysis),
[checkpoint table](https://forge.coreweave.com/wandb/nuclr-scaling/pretraining/runs/checkpoint-inventory)
and [inventory snapshot](https://forge.coreweave.com/wandb/nuclr-scaling/analysis/artifacts/artifact-inventory/artifact-inventory/v1)
are historical. See the [migration record](CLEANUP.md) and
[verification evidence](MIGRATION_VALIDATION.md) for their coverage.
A reference to a file on Betty does not establish that W&B has a copy.

Old receipts under `artifacts/catalog/wandb/` remain readable.
`scripts/sync_artifacts.py` now only summarizes local receipts. A missing
receipt is reported as `no_local_receipt`. This does not imply a remote state.
Consult the Eden registry’s `legacyReceipts` for migrated historical records. The old upload, publication, and remote
migration write commands are retired. Preserve existing runs, manifests,
and migration ledgers.
