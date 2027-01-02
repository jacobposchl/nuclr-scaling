# Portable artifact packages

Packages turn a manifest selection into one folder the user can select in
Globus. They retain existing scientific artifact IDs and manifests. Packaging
does not launch Globus, change workstation configuration, publish new W&B
products, or establish that delivery succeeded.

## Organization

```text
artifacts/.working/packages/<name>-<package-id>/
  README.txt
  inventory.tsv
  package.json
  READY.json
  artifacts/checkpoints/<artifact-id>/...
  artifacts/collections/<artifact-id>/...
  artifacts/catalog/locations.json
  provenance/<kind>/<parent-id>/manifest.json
```

The package is a fixed transport snapshot. Its internal `artifacts/catalog/locations.json`
is checked against the transport record and original checkpoint references.
Preserve that file and the complete package. NuCLR never creates or updates a
catalog in the source or destination store. A common parent can hold several packages
for one Globus selection. Hidden `.working` is part of the absolute path; paste
that path into the file browser when hidden directories are not displayed.

## Select and build on Betty

From the repository root, first save a metadata-only plan:

```bash
python -m src.artifacts.packages plan \
  --run 8zqz0ko7 --epochs all --products checkpoints collections \
  --dataset allen_visual_behavior --output-mode unit_mean \
  --output artifacts/.working/packages/vb-plan.json
```

`--epochs` accepts `all`, `final` (highest published epoch), or a comma-separated
list. `--run` can be repeated. Collection selection follows the exact checkpoint
identity; it requires one collection per selected checkpoint. `--dataset` is an
exact set of extraction datasets, not the encoder's training population. Repeat
it for a combined population. Ambiguity is an error; narrow the output mode or
use repeated `--collection-id` arguments. Missing epochs and missing files also
fail planning. The plan reports bytes, artifact count and external dependencies.

Build, verify, and import hash payloads. Run these inside user-authorized compute
resources, never on the login node. For the allocation explicitly authorized in
the December 10 packaging chat, an example is:

```bash
srun --jobid=12097996 --overlap --exact --nodes=1 --ntasks=1 \
  --cpus-per-task=2 --immediate=30 \
  /usr/bin/env PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 \
  python -m src.artifacts.packages build \
  --plan artifacts/.working/packages/vb-plan.json --name vb-inductive-50k
```

That allocation is chat-specific authorization, not permission to create a job
or use this job ID after it expires. Use the currently authorized allocation.

Build uses hard links where supported, falling back to copying across filesystems.
`--copy` forces independent copies. Never edit staged payloads: hard-linked files
share the source inode. Cleanup must unlink the staging folder, not modify its
files. Build does not chmod source files. The receipt reports linked/copied file
counts; transfer size counts all selected bytes regardless of local hard links.

The tool preserves frozen scientific manifests and includes complete selected
products. Embedding-only packages retain available parent manifests separately
without automatically copying upstream weights. Missing parent manifests are
explicit references. Legacy absolute checkpoint references are preserved and
their actual payloads travel with package-relative relocation mappings.

All referenced payloads are checksummed before the final package folder appears.
An interrupted build cannot produce a ready final directory. Rebuilding the
same selection verifies and reuses the package; changed selections have new IDs.
The plan is frozen: create a new plan file after changing a selection.

### Stage the inductive IBL and joint runs together

[The pinned selection](../configs/packages/inductive-ibl-joint.json) lists the
10 IBL-only collections from E5 to E50 and the 41 joint collections from E1 to
E41. Each includes VB, VC and IBL unit means. The planner selects the linked
weights and checks each epoch. For older checkpoints without a recorded run ID,
it checks the original checkpoint directory recorded in the immutable reference.
The manifests and session split labels stay unchanged.

On authorized Betty compute, use the module `scripts.stage_transfer_packages`
with `--store` set to the shared artifact root, `--selection` set to
`configs/packages/inductive-ibl-joint.json`, `--output` set to the job output
directory and `--output-parent` set to the dedicated transfer folder under
`artifacts/.working/packages/`. The plans stay in the job output directory.
Wait for the job's `transfer-ready.json` before selecting its recorded parent
folder in Globus. Verify and import the two child packages individually.

## Transfer and use on the workstation

Select the complete ready folder in Globus. Keep the package structure intact.
The destination needs this repository's packaging module, but verification does
not require Torch, GPUs, raw recordings, or the original Betty paths.

```bash
python -m src.artifacts.packages verify /path/to/received-package
python -m src.artifacts.packages --store /path/to/local/artifacts \
  import /path/to/received-package
```

Verification checks payload hashes, manifests, package metadata, path containment,
and lineage. Import copies products into the destination store without publishing
new scientific identities or uploading to W&B. Matching existing artifacts are
verified and skipped; conflicting or corrupt files are not overwritten. Import
preserves exact identities and returns the package path, checksum and dependencies. Collections
remain discoverable through their manifests and existing artifact listing tools.
It is safe to retry a partially completed import: each artifact is published by
an atomic directory rename. The import receipt records newly copied and already
present products. Import is a merge, not a rollback transaction for the whole set.

For durable import evidence use `import /path/to/package --receipt-output /path/to/job`.
The default is the current job's `EDEN_OUTPUT_DIR` when defined. The resulting
`package-import-<id>/` contains `import.json` and any included dependency manifests.
Choose a fresh job output for each retry. With neither option, the result is
returned on stdout. Preserve the original package and capture the result.
Legacy checkpoints keep their original references and own a copy in
`checkpoints/payloads/<sha256>/checkpoint.pt`. No location map is installed.

Raw data, Python environments, and historical source paths are not made portable
by transferring embeddings or weights. Extraction still requires a destination
data registry; analyses must have their own required labels and inputs.

Build readiness, destination verification/import, and W&B synchronization are
separate states. Packaging records `wandb_status=not_applicable_transport_only`:
it copies existing products and does not represent a new scientific computation
or alter their existing W&B synchronization receipts. Do not delete staging
until destination verification is recorded or the user makes a retention decision.

## Validation

`scripts/validate_artifact_packages.py --output <working-directory>` exercises
synthetic round trips, relocation, repeated imports, corruption, conflicts,
selection ambiguity, interrupted construction, hard links/copy fallback,
legacy references, and path/symlink rejection inside an authorized allocation.
It does not change `tests/` or touch scientific products.
