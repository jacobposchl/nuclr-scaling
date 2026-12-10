# Project cleanup and migration status

Updated 2026-12-08. The user approved the [artifact-only target](TARGET_WORKFLOW.md)
and authorized existing allocation 11966481 for validation. Scope is Betty
repository organization, matching code, and W&B. Workstation changes and Globus
configuration, transfers, and transfer testing are separate work.

## Earlier cleanup completed

- Removed the manually assembled `transfers/` bundle after verifying all 47
  checkpoint hard links had their original files intact.
- Removed the identical, unused `transfered_ckpts/checkpoint_inventory.json`.
- Preserved both old Hydra launch records and removed top-level `outputs/`.
- Consolidated four dependency files into one pinned `requirements.txt`, keeping
  existing versions and Git revisions. Existing environments were not replaced.
- Kept a brief README and AGENTS entry point. Detailed methods live in docs;
  earlier notes are preserved under docs/history.
- Kept tests unchanged, including preexisting user changes.

## Organization implemented

The migration implements these decisions together:

- Generated work uses `artifacts/.working/`, `checkpoints/`, `collections/`,
  `analyses/`, and `catalog/`. Top-level runs, results, and figures are retired
  after preserving their contents.
- Retained checkpoints publish during training; rolling resume state remains
  working storage. A generated checkpoint catalog identifies available epochs.
- Preserve existing manifests and IDs. Resolve historical locations through
  `artifacts/catalog/locations.json`; do not rewrite scientific history.
- Archive useful execution records, result bundles, figures, and unique additions.
  Verify duplicate contents before consolidating them.
- Use W&B `pretraining` for NuCLR and ZEN decoder training, and `analysis` for
  extraction and downstream work, with exact artifact dependencies and explicit
  synchronization state.
- Preserve historical remote runs, artifacts, files, and reports before retiring
  old projects. External file references do not imply uploaded payload backups.

## Storage evidence

The initial metadata inventory found 339,247 files totaling about 2.6 TiB of
apparent file sizes (hard-linked files may count more than once). Existing
collections and extraction recovery files account for most of this. Recovery
files are retained under working storage. All 74 previously registered
checkpoint references were present locally before migration.

Ten figures directories carried matching artifact manifests, but some included
unique additions. Duplicate consolidation requires byte checks. The two
workstation-only analysis links remain explicit historical references; this
migration does not inspect the workstation.

The migration integrity audit covered 572 checkpoint records, 107 collections,
and 363 analysis/archive records. The checkpoint catalog lists 560 unique payload paths,
all owned and available. All 315 original scientific manifests and 102 test files
remain byte-for-byte unchanged. All 966 location mappings passed the cycle and
local-payload existence audit; external workstation references are preserved.

Machine-readable migration evidence is under `artifacts/catalog/migration/`.
Validation logs and temporary source snapshots are under
`artifacts/.working/migration-20261207/`. Source snapshots preserve the already
modified working tree; unrelated modifications must not be reset.

## W&B organization completed

The two destination projects are `nuclr-scaling/pretraining` and
`nuclr-scaling/analysis`. All 220 original runs and 312 original artifact
versions passed preservation verification, including exact input/output
relationships and both reports. `research` and `sandbox` were retired after
fresh checks of every remaining source run, artifact version, consumer, and
report. Their retirement receipts and the destination verification are under
`artifacts/catalog/migration/wandb-projects/`.

The checkpoint inventory lists all 572 records. The refreshed all-product inventory
contains 1,043 records, including one concurrent offline analysis produced
after the 1,042-record local migration audit. Its 1,043 Table rows and directory
references and exact JSON checksum were independently verified after upload.

All 315 original scientific products now have exact W&B product versions.
This includes 106 newly registered products: 35 checkpoints, 36 collections,
and 35 analyses. Exact inputs and outputs passed verification across all 59
historical registration runs. Migration imports and archives are indexed
separately, without claiming tensor backups or scientific reruns.

The user authorized the prepared analysis upload on 2026-12-08. All
338,543,485 bytes (about 323 MiB) plus metadata are committed: 20 small analyses
in full and selected figures/tables from 15 larger analyses. Fresh downloads of
all 2,679 selected scientific files and their original manifests matched the
original SHA256 checksums. Checkpoint and embedding tensors remain local.
The authorization record preserves the earlier approval-review rejection and
subsequent user authorization; no upload authorization remains pending.

The [verified inventory snapshot](https://forge.coreweave.com/wandb/nuclr-scaling/analysis/artifacts/artifact-inventory/artifact-inventory/v1)
distinguishes 20 complete payload backups, 295 product references (including
the 15 partially uploaded analyses), 727 catalog-only migration imports, and
one concurrent offline analysis pending synchronization. Evidence is recorded
in `artifacts/catalog/migration/historical-publication-approval.json`,
`historical-analysis-upload-verification.json`, and `destination-coverage.json`.

## Validation

Validation runs inside the supplied allocation, never on the login node.
Track configuration equivalence, publication/recovery, relocation integrity,
training/resume, extraction, decoder behavior, and W&B synchronization separately.
Checks passed for configuration equivalence, artifact publication and recovery,
local payload integrity, targeted pipeline regressions, a bounded B200 ZEN
step, and an actual online checkpoint-to-collection-to-analysis publication.
See [MIGRATION_VALIDATION.md](MIGRATION_VALIDATION.md) for exact scope, test
counts, and receipts. The single requirements file has metadata validation;
a fresh combined install has not been tested. Workstation changes and Globus
operations remain outside this migration.

## Portable package extension (2026-12-10)

The user authorized package tooling and CPU allocation `12097996` for this
chat's validation. `src.artifacts.packages` now plans exact run/epoch/product
selections, builds portable artifact folders, verifies received packages, and
imports them into a destination store without changing scientific identities.
Generated packages live under `.working/packages/`; inventories and receipts
live under `catalog/packages/`. See [package instructions](PACKAGES.md).

Twelve synthetic validation cases passed inside `12097996`, covering relocation,
repeated imports, corrupt/missing files, conflicts, interrupted construction,
hard links/copy fallback, legacy references, and ambiguous collection selection.
The original `tests/` directory is unchanged. Execution evidence and the frozen
implementation are in `artifacts/.working/package-validation-20261210-12097996/`.
Both real packages passed full checksum verification of 15,053 artifact and
provenance files. The ready parent folder is
`artifacts/.working/packages/allen-inductive-50k-20261210/`: VB contains 23
checkpoints and 23 collections (5,765,474,926 bytes); VC contains 43 checkpoints
and 43 collections (8,331,990,208 bytes), plus small generated package metadata.
Collections cover each encoder's own dataset, including held-out sessions;
the separate final cross-dataset collections are not included. All payloads
were hard-linked for staging. The execution directory's `execution.json` and
the final parent `READY.json` record readiness and the exact package identities.
Packaging is transport bookkeeping, not a new scientific computation or W&B
upload. Globus delivery and workstation import remain user-operated and have
not been validated on the workstation.
