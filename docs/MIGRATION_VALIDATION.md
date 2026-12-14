# Betty organization migration validation

These checks describe the historical migration. New work follows the
[training-only W&B policy](WANDB_WORKFLOW.md).

Validated on 2026-12-07–08. Numerical checks use the user-supplied existing
allocation **11966481**, on a B200 GPU. No new allocation, workstation access,
or transfer operation is part of these checks.

## Completed checks

| Check | Result and scope |
| --- | --- |
| Existing pipeline tests | 75 tests run, 1 skipped; all executed tests passed in a frozen source snapshot. Covers artifact storage, single/multiple checkpoint extraction, resume links, post-training extraction, ZEN configuration/decoding/CCF/VB, metadata, QC, and downstream decoding. |
| Additional frozen regressions | A later 52-test batch passed 48 and skipped 2, with 2 compatibility errors. After fixes, the unchanged training-lifecycle suite passed all 6 tests and gradient-accumulation suite passed all 9, including two-rank equivalence. The whole 52-test batch was not repeated. |
| Training configurations | All 43 presets compose with working output paths and the intended W&B defaults. Scientific settings match their pre-migration snapshots. |
| Lifecycle checks | 23 checks passed for atomic publication, crash recovery, concurrent publishers, byte verification, legacy relocation, checkpoint ancestry, and working-directory protection. |
| Local migration fixtures | 5 checks passed: duplicate consolidation, unique additions, nested manifests, historical links, destination collision protection, and cache merging. |
| GPU ZEN check | One optimizer step plus held-out forwards on actual IBL inputs; finite gradients, frozen embeddings, evaluation determinism, and reward metric checks passed. This is a bounded functionality check, not a new scientific training result. |
| Actual online W&B check | A tiny Torch checkpoint, NumPy embedding collection, and CPU analysis automatically published into the two projects. Downloaded payload hashes and exact cross-project input relationships verified. |
| Tracking regressions | 10 focused checks passed for publication/retry status, disabled/offline handling, producer identity, and input dependencies. |
| W&B download location | Verified the actual SDK default artifact download path stays inside working storage and explicit user overrides remain respected. A tiny validation reference download was relocated into working storage. |
| Historical W&B preservation | 220 original runs checked and 312 artifact versions preserved: 266 copied and 46 reserved system versions preserved through native moves. Exact input/output relationships, configurations, scalar summaries, native run identities/times/states/history extents, current run-file inventories, media summaries, and both migrated reports passed independent verification. |
| Source-project retirement | `research` and `sandbox` were deleted after fresh source preservation checks. Verification repeated afterward passed with zero errors: all 220 original runs, 312 versions, relationships, and both reports remain accessible; the project listing contains exactly `pretraining` and `analysis`. All 397 original external artifact references were cluster locations, with no references to deleted W&B artifact IDs. |
| Historical backfill | All 106 additional products committed: 35 checkpoint references, 36 collection references, and 35 analyses. Exact inputs and outputs verified across all 59 metadata-registration runs. Checkpoint and embedding tensors were not uploaded. |
| Approved analysis payloads | Following user authorization on December 8, uploaded 20 analyses in full and selected figures/tables from 15 larger analyses. Fresh downloads of all 2,679 scientific files (338,543,485 bytes) and 35 original manifests matched their original SHA256 checksums. Registration metadata also matched. |
| Remote inventories | The 572-checkpoint snapshot and refreshed 1,043-product snapshot (v1) were published and downloaded for exact JSON checksum verification. All product Table cells and 1,043 opaque directory references also matched. All 315 original scientific products have committed versions. The snapshot includes one new concurrent offline analysis, separately from the 1,042 migration-audit records. |
| Final storage structure | 572 checkpoint, 107 collection, and 363 analysis manifests. All 315 original manifests and 102 original test files are byte-for-byte unchanged. All retired output roots are absent; the artifact tree has exactly the agreed five entries. |
| Checkpoint catalog and locations | All 572 records are owned and available, representing 560 unique payload paths. All 966 mappings were checked for cycles and missing local payload targets; none failed. Original workstation references and aggregate namespace links are documented separately below. |
| Independent payload integrity | 1,042 artifact records checked: full payload verification for all 572 checkpoints and 229 migrated archive/output records; manifest integrity for 241 unchanged existing products. No integrity failures. Existing large collection payloads that were not moved were not rehashed in this final pass. |
| Source checks | 258 Python files parse, 15 shell/batch files pass shell syntax checks, and current documentation links resolve. |
| Historical registration recovery | 8 focused checks passed for plan ordering, exact parent groups, canonical versions, the service's direct-reference limit, and recovery after a remote commit interrupted before its local receipt. |
| All-product inventory helper | 8 checks passed for bounded metadata reads, identity/count guards, canonical versions, and exact JSON/Table/reference verification, including detection of altered Table cells. |
| Dependency metadata | All 109 requirements entries checked against the existing Betty environment, its ZEN overlay, and the isolated report-tool installation: versions and Git commits match, with no declared dependency conflicts or missing transitive pins. |

The original tests directory is retained. Validation helpers and their results
live under `artifacts/.working/validation/` and
`artifacts/.working/migration-20261207/`.

## Preservation and migration evidence

`artifacts/catalog/migration/` contains the original manifest checksums, location
maps, local migration ledgers, W&B source inventory, and remote migration ledger.
The W&B inventory was captured before moving historical records. It must not be
overwritten with a new audit of partially migrated source projects.

Existing scientific manifests retain their IDs and original contents. Separate
location mappings resolve historical paths. Newly imported execution archives
are explicitly historical evidence; their publication does not assert that an
unfinished original computation succeeded.

The final storage audit is saved in
`artifacts/.working/migration-20261207/final-storage-verification.json`.
It retains the two workstation-only references from the original audit. Four
frozen-source symlinks refer to retired aggregate runs/results namespaces;
individual archived child paths resolve through the location catalog. These
are preserved historical links, not missing migrated payload files.

Local preservation verification and remote synchronization are separate checks.
Historical cluster references retain that status: copying a reference into a new
W&B project does not upload the large tensor payload. The migration-era software
uploaded new products by default and recorded failures for retry.

The approved analysis download check is recorded in
`artifacts/catalog/migration/historical-analysis-upload-verification.json`.
The complete registration lineage check is recorded in
`artifacts/catalog/migration/historical-completed-lineage-verification.json`;
`destination-coverage.json` in that directory separates 20 complete payload
backups, 295 product references, and catalog-only records. The 15 analyses with
selected files uploaded remain explicitly incomplete remote backups.

## Limits

The consolidated requirements file has not been installed into a fresh combined
environment. Runtime checks use the existing Betty environment, with its known
ZEN overlay and an isolated report-tool installation. They do not establish
workstation compatibility, performance at full scientific scale, true multi-rank
resume broadcasts, or bitwise training-resume equivalence. Retained extraction recovery files and rolling
resume checkpoints have not been garbage-collected.

The local integrity receipt is
`artifacts/catalog/migration/integrity-verification.json`. Historical W&B
preservation evidence is in
`artifacts/catalog/migration/wandb-projects/verification.json`. Run files were
preserved by native moves and inventoried afterward; there was no separate
pre-move checksum baseline for every run file.

The [final remote preservation evidence](https://forge.coreweave.com/wandb/nuclr-scaling/analysis/artifacts/migration-evidence/historical-reports-and-project-map/v2)
contains the source inventory, mappings, report evidence, final verification,
and both retirement receipts. All nine uploaded file digests were verified.
