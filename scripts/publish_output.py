"""Publish standalone figure outputs through the shared artifact lifecycle."""

import json
from pathlib import Path

from src.artifacts.lifecycle import resolve_path
from src.artifacts.store import ArtifactStore, file_digest


def publish_output(output, operation, *, artifact_root="artifacts", inputs=(), parents=()):
    """Register completed outputs and exact inputs; retain working data for sync retry.

    Call after the last output write. Existing scientific artifacts are inputs,
    never edited. Tracking status lives outside the immutable publication.
    """
    store = ArtifactStore(artifact_root)
    output = Path(output)
    sources, relationships = [], list(parents)
    for original in inputs:
        path = resolve_path(original, root=store.root)
        sources.append({"path": str(path), "sha256": file_digest(path)})
        for folder in path.parents:
            if folder.parent.name in {"analyses", "collections", "checkpoints"}:
                try:
                    store.path(folder.parent.name, folder.name)
                except ValueError:
                    continue
                parent = {"kind": folder.parent.name, "id": folder.name}
                if parent not in relationships:
                    relationships.append(parent)
                break
    recipe = {"operation": operation, "inputs": sources,
              "files": {str(path.relative_to(output)): file_digest(path)
                        for path in sorted(output.rglob("*")) if path.is_file()}}
    artifact_id = store.publish_directory(output, "analyses", recipe,
                                          label=operation.replace("_", " "), parents=relationships)
    destination = store.path("analyses", artifact_id)
    print(json.dumps({"artifact_id": artifact_id, "path": str(destination)}), flush=True)
    return destination
