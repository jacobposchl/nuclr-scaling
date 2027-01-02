"""Small, dependency-free helpers for artifact locations and working storage.

Location changes are kept outside immutable scientific manifests. Paths in old
recipes remain evidence. Existing historical mappings are read-only fallbacks.
"""

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
from functools import lru_cache
import json
import os
import re
from pathlib import Path
import tempfile


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix="." + path.name + "-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


@contextmanager
def catalog_lock(root, name):
    """Serialize metadata updates; kernel locks are released after a crash."""
    folder = Path(root) / ".working" / "locks"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / (name + ".lock")).open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def _absolute(path, base):
    path = Path(path).expanduser()
    if not path.is_absolute():
        path = base / path
    # Do not follow symlinks here: a historical link can itself be relocated.
    return Path(os.path.abspath(path))


@lru_cache(maxsize=8)
def _compiled_locations(catalog, base, revision):
    # revision is part of the key: atomic replacements invalidate this cache,
    # even if their contents have the same length and timestamp resolution.
    record = json.loads(Path(catalog).read_text())
    if record.get("schema_version") != 1 or not isinstance(record.get("locations"), dict):
        raise ValueError(f"Invalid location catalog: {catalog}")
    locations = {}
    for old, new in record["locations"].items():
        # Preserve the original first-entry precedence if absolute and relative
        # spellings normalize to the same historical prefix.
        locations.setdefault(_absolute(old, Path(base)), _absolute(new, Path(base)))
    return locations


def _locations_at(root):
    catalog = root / "catalog" / "locations.json"
    try:
        info = catalog.stat()
    except FileNotFoundError:
        return {}
    revision = (info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns, info.st_size)
    return _compiled_locations(str(catalog), str(root.parent), revision)


def _resolve_locations(path, base, locations):
    current = _absolute(path, base)
    visited = set()
    for _ in range(len(locations) + 1):
        if current in visited:
            raise ValueError(f"Cyclic location mapping for {path}")
        visited.add(current)
        # Only ancestors can be matching prefixes. Checking from the path to
        # its root preserves longest-prefix semantics without scanning the map.
        for old in (current, *current.parents):
            new = locations.get(old)
            if new is not None:
                target = new / current.relative_to(old)
                if target == current:
                    return current
                current = target
                break
        else:
            return current
    raise ValueError(f"Location mapping did not converge for {path}")


def epoch_payload(root, pointer, epoch):
    """Resolve only retained epoch receipts. Never substitute a mutable best or last."""
    from .store import ArtifactStore

    data = json.loads(pointer.read_text())
    if data.get("schema_version", 1) != 1 or not isinstance(data.get("checkpoints"), dict):
        raise ValueError(f"Invalid checkpoint receipt: {pointer}")
    rows = [r for r in data["checkpoints"].values()
            if r.get("role") == "epoch" and r.get("epoch") == epoch]
    if not rows:
        return None
    if len(rows) != 1:
        raise ValueError(f"Ambiguous epoch {epoch} in {pointer}")
    row = rows[0]
    store = ArtifactStore(root)
    version = row.get("artifact_id")
    training = store.read("checkpoints", version, verify=False)["recipe"]["training"]
    if (training.get("completed_epochs", training.get("epoch", epoch)) != epoch
            or training.get("checkpoint_role", "epoch") not in ("epoch", "retained")):
        raise ValueError(f"Checkpoint receipt epoch/role mismatch: {pointer}")
    # Resuming into a new run preserves the original producer for each epoch.
    producer = training.get("run_id")
    expected = data.get("run_id")
    if row.get("inherited_from"):
        expected = row.get("source_run_id")
        if expected != producer:
            raise ValueError(f"Inherited checkpoint producer mismatch: {pointer}")
    elif expected and producer and expected != producer:
        raise ValueError(f"Checkpoint receipt run mismatch: {pointer}")
    # Do not recursively follow another receipt from a legacy reference.
    payload = store.checkpoint_path(version, verify=False,
                                    resolve_location=lambda p: _absolute(p, root.parent))
    if payload != _absolute(row["path"], root.parent) or not payload.is_file():
        raise ValueError(f"Checkpoint receipt payload mismatch: {pointer}")
    return payload


@lru_cache(maxsize=8)
def _archived_files(root, version, operation, revision):
    from .store import ArtifactStore

    manifest = ArtifactStore(root).read("analyses", version, verify=False)
    if manifest["recipe"].get("operation") != operation:
        raise ValueError("Unexpected working archive kind")
    return manifest["files"]


def archived_record(root, pointer):
    """Read an original record from a verified archive only if its live folder is absent.

    A record may be a package inventory, trainer receipt or saved comparison input.
    Never use this for output paths, checkpoint weights or executable snapshots.
    """
    from .store import file_digest

    root = Path(root).expanduser().resolve()
    pointer = _absolute(pointer, root.parent)
    working = root / ".working"
    if os.path.lexists(pointer.parent) or not pointer.is_relative_to(working):
        return pointer
    packages = working / "packages"
    if pointer.is_relative_to(packages):
        relative = Path("records") / pointer.relative_to(packages)
        operation = "preserve_working_packages_v1"
    else:
        relative = Path("records") / pointer.relative_to(working)
        operation = "working_runs_archive_v1"
    matches = []
    for folder in (root / "analyses").glob("?" * 64):
        candidate = folder / relative
        if not os.path.lexists(candidate):
            continue
        if not candidate.is_file() or candidate.resolve(strict=True) != candidate:
            raise ValueError("Invalid archived record path")
        info = (folder / "manifest.json").lstat()
        revision = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        files = _archived_files(root, folder.name, operation, revision)
        if file_digest(candidate) != files.get(relative.as_posix()):
            raise ValueError("Archived record checksum mismatch")
        matches.append(candidate)
    if len(matches) > 1:
        raise ValueError(f"Ambiguous archived record for {pointer}")
    return matches[0] if matches else pointer


def checkpoint_receipt(root, directory):
    pointer = directory / "checkpoint_artifacts.json"
    if directory.is_relative_to(root / ".working/pretraining"):
        return archived_record(root, pointer)
    return pointer


def resolve_path(path, root="artifacts"):
    """Resolve current paths and retained epochs, then legacy relocation prefixes."""
    root = Path(root).expanduser().resolve()
    source = _absolute(path, root.parent)
    match = re.fullmatch(r"epoch_(\d+)\.pt", source.name)
    if source.name == "checkpoint_artifacts.json":
        receipt = checkpoint_receipt(root, source.parent)
        if receipt != source:
            return receipt
    if match and not source.exists():
        pointer = checkpoint_receipt(root, source.parent)
        if not pointer.is_file():
            return _resolve_locations(source, root.parent, _locations_at(root))
        payload = epoch_payload(root, pointer, int(match[1]))
        if payload is not None:
            return payload
    return _resolve_locations(source, root.parent, _locations_at(root))


def location_snapshot(root="artifacts"):
    """Return a cached resolver for one coherent catalog location revision.

    The metadata rebuild uses one point-in-time location map. Writers are held
    only while capturing that map, not while reading configs or building the
    derived checkpoint index. Ordinary readers still see live replacements.
    """
    root = Path(root).expanduser().resolve()
    locations = _locations_at(root)

    @lru_cache(maxsize=8192)
    def resolve_cached(path):
        return _resolve_locations(path, root.parent, locations)

    return resolve_cached


def protected_source(path):
    """Protect ready transport packages and published inputs under any store root."""
    for folder in (path, *path.parents):
        if (folder / "READY.json").is_file() and (folder / "package.json").is_file():
            return True
        if folder.parent.name in {"checkpoints", "collections", "analyses"}:
            if folder.name == "payloads" or (folder / "manifest.json").is_file():
                return True
    return False


def working_path(path, root="artifacts"):
    """Resolve an execution location and reject writes into durable storage.

    Older callers may use an external working directory. This guard preserves
    that compatibility while ensuring a historical alias or symlink cannot turn
    a writable execution directory into a published artifact or catalog.
    """
    root = Path(root).expanduser().resolve()
    destination = resolve_path(path, root).resolve()
    if protected_source(destination):
        raise ValueError(f"Execution directory is inside a package or published input: {destination}")
    for kind in ("checkpoints", "collections", "analyses", "catalog"):
        if destination.is_relative_to(root / kind):
            raise ValueError(
                f"Execution directory resolves into durable storage: {destination}; "
                f"choose a new directory under {root / '.working'}"
            )
    return destination

