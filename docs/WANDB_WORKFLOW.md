# W&B tracking and recovery

Use `nuclr-scaling/pretraining` for NuCLR and ZEN decoder training, and
`nuclr-scaling/analysis` for extraction and downstream analysis. Validation uses
the same projects with a validation purpose/tag. W&B connects exact artifact
versions across the projects; project membership does not break lineage.

## New work

Training starts a W&B execution run. Retained checkpoint publication records
its exact recipe and uploads its owned payload. Resume/model-only inputs are
registered as input artifacts before training; an old input never becomes an
output of the run consuming it.

The primary artifact CLI (`python -m src.artifacts.cli`), batch extraction
launchers, and common biological-neighbor, firing-rate-probe, spectrum, and
region-direction analysis launchers record execution start/failure as well as
completed products. An existing active run is reused. Other scripts publishing
through `ArtifactStore` automatically record completed products and their
parents. Wrap a new computation in `tracked_execution` to also record failures
before any product exists. An agent must not equate a completed-product record
with evidence that every earlier failed attempt was recorded remotely.

By default, completed scientific products upload their payloads, including CPU
analysis results. The exact committed parent version is consumed, rather than
the mutable `latest` alias. Keep scientific input IDs, the execution command,
resolved configuration and resource information with each run.

Local working state and W&B upload staging live in `artifacts/.working/`.
Immutable products remain in `artifacts/checkpoints`, `artifacts/collections`
and `artifacts/analyses`. W&B is the remote run/product index; local storage is
still needed for execution, resume and transfer selection.

## Synchronization is a separate result

`artifacts/catalog/wandb/` contains publication receipts. `state: synced` means
the server committed the artifact version. `remote_payload_complete: true`
means this publication uploaded all listed payloads. A local computation can
succeed while its receipt is pending or failed; preserve its files and retry.

`WANDB_MODE=disabled` makes no tracking calls. Offline mode queues product
publication; it does not claim that artifact dependencies were synchronized.
An active training run's disabled/offline configuration is honored even when
the environment variable is absent. Input-edge failures have their own saved
receipts so they can be retried even if training never produced a checkpoint.

Inspect a local publication plan without uploading:

```bash
python scripts/sync_artifacts.py --kind analyses --id FULL_ARTIFACT_ID
```

Retry selected products and their pending input edges on authorized compute:

```bash
python scripts/sync_artifacts.py --kind analyses --id FULL_ARTIFACT_ID --upload
```

Without a selection, `--upload` considers every local product. Plan first:
historical collections can be very large. Do not perform bulk payload uploads
on the Betty login node.

## Historical references and checkpoint inventory

The migration copies already-uploaded remote files and preserves external
references. A `cluster://` or `file://` entry describes a location; it is not a
remote backup and may require access to the source host. Known moved Betty
paths are updated through the location catalog while their original paths are
retained as provenance. Workstation paths remain external references.

When explicitly published, historical execution archives upload small
provenance/results and reference large runtime payloads by default. Their
receipts explicitly state that the remote payload is incomplete. The migrated
archives are currently covered by the aggregate inventory rather than individual
uploads. Ordinary future scientific publications default to full payload upload.

`artifacts/catalog/checkpoints.json` is rebuilt from published checkpoint
manifests and location mappings. It includes checkpoint IDs, epochs, available
payload paths, sizes, original provenance and verified current W&B producers.
Checkpoint publication refreshes this local catalog automatically. It is the
inventory for choosing epochs and preparing a separate transfer operation.

To refresh and publish a searchable historical checkpoint table without
uploading tensors, run on authorized compute:

```bash
python scripts/publish_checkpoint_catalog.py --rebuild --upload
```

This publishes the exact JSON inventory plus external checkpoint references in
`pretraining`. Its receipt always says `remote_payload_complete: false`; it
does not replace each scientific artifact's own synchronization receipt.

The migrated inventory contains 572 checkpoint records. Open its
[searchable table](https://forge.coreweave.com/wandb/nuclr-scaling/pretraining/runs/checkpoint-inventory)
or [JSON snapshot and file references](https://forge.coreweave.com/wandb/nuclr-scaling/pretraining/artifacts/checkpoint-inventory/checkpoint-inventory/v0).
This is a dated snapshot; future publication creates later versions in the same
artifact collection. Local checkpoint publication refreshes the local inventory
automatically; publishing this consolidated W&B table is an explicit action.

## All-product inventory

`artifacts/catalog/artifacts.json` is a dated index of checkpoints, collections,
scientific analyses, and preserved archives. Each row records its exact local
identity, parents, location, manifest checksum, purpose, and synchronization
receipt. A product link opens its committed W&B version when one exists.
`catalog_only`, `product_reference`, and `payload_backup` distinguish an index
entry from a registered location and a complete remote payload.

Refresh and publish the searchable inventory on authorized compute:

```bash
python scripts/publish_artifact_catalog.py --rebuild --upload
```

This uploads the index and a W&B Table, with opaque Betty locations. It does not
scan or upload checkpoint and embedding tensors. Refresh is explicit; this
aggregate remote snapshot is not automatically updated by every publication.
Per-product publication and checkpoint inventory updates remain automatic.

The [verified inventory snapshot](https://forge.coreweave.com/wandb/nuclr-scaling/analysis/artifacts/artifact-inventory/artifact-inventory/v1)
contains 1,043 products as of 2026-12-08 05:14 UTC: 572 checkpoints, 107
collections, and 364 analysis/archive records. All 315 original scientific
products have committed W&B versions: 20 complete payload backups and 295
product references, including 15 analyses with selected files uploaded.
Another 727 migration imports are indexed without individual remote versions,
and one concurrent offline analysis is pending synchronization. Index entries
and product references do not imply complete remote payload backups.

Historical backfills retain the original scientific IDs. Registration runs are
labeled as metadata registration, and only share a run when they consume the
same exact parent versions. They do not represent rerunning the original
scientific computation. The completed backfill registered 35 checkpoints and
36 collections as locations without uploading tensors, plus 35 analyses.
Exact input/output relationships passed verification across all 59 registration
runs.

Following explicit user authorization, 20 small historical analyses were
uploaded in full and selected figures/tables from 15 larger analyses were
uploaded, totaling 338,543,485 bytes plus metadata. Fresh downloads verified
the original SHA256 checksums of all 2,679 selected scientific files and their
manifests. The other files in those 15 analyses remain local references.
The reviewed plan is `artifacts/catalog/migration/historical-publication-plan.json`;
download verification is in `historical-analysis-upload-verification.json` in
the same directory. Publication receipts and [migration status](CLEANUP.md)
record each product's actual remote coverage.

## Migration evidence

`artifacts/catalog/migration/wandb-projects/` records the pre-migration
inventory, run mappings, copied artifact versions, report mappings and
verification. Native moves preserve original run IDs, creation times, states
and metric histories. The duplicated historical inventory run ID requires a
separate reconstruction with its source evidence preserved.

The migration verifies copied file digests, external-reference destinations,
scientific producer/consumer edges, run configurations, scalar summaries,
history extent and report panels. Source-project retirement is a separate
guarded operation requiring a fresh source audit. External references remain
external after retirement. See `CLEANUP.md` for the current migration result;
the presence of a script alone is not evidence that its remote operation ran.

The original `prepare_wandb_migration.py`, `upload_wandb_migration.py`,
`verify_wandb_migration.py`, and `publish_wandb_migration_reports.py` scripts
describe the earlier import from local historical records. They are not normal
experiment launchers or a routine inventory refresh. Preserve their evidence;
use `publish_checkpoint_catalog.py` and `sync_artifacts.py` for current work.
Do not regenerate or overwrite the preserved source migration inventory.
