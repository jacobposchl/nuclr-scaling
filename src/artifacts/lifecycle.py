"""Small, dependency-free helpers for artifact locations and working storage.

Location changes are kept outside immutable scientific manifests. Paths in old
recipes remain evidence; consumers resolve them through the explicit catalog.
"""

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
from functools import lru_cache
import json
import os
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


def resolve_path(path, root="artifacts"):
    """Resolve explicit relocations using the longest matching path prefix.

    Relative locations are relative to the artifact store's parent, normally
    the repository root. Missing files remain missing; this never guesses a
    replacement checkpoint from its name or epoch.
    """
    root = Path(root).expanduser().resolve()
    return _resolve_locations(path, root.parent, _locations_at(root))


def location_snapshot(root="artifacts"):
    """Return a cached resolver for one coherent catalog location revision.

    The metadata rebuild uses one point-in-time location map. Writers are held
    only while capturing that map, not while reading configs or building the
    derived checkpoint index. Ordinary readers still see live replacements.
    """
    root = Path(root).expanduser().resolve()
    with catalog_lock(root, "locations"):
        locations = _locations_at(root)

    @lru_cache(maxsize=8192)
    def resolve_cached(path):
        return _resolve_locations(path, root.parent, locations)

    return resolve_cached


def record_locations(locations, root="artifacts"):
    """Atomically add relocations without losing another publisher's entries."""
    root = Path(root).expanduser().resolve()
    path = root / "catalog" / "locations.json"
    with catalog_lock(root, "locations"):
        record = (json.loads(path.read_text()) if path.exists()
                  else {"schema_version": 1, "locations": {}})
        if record.get("schema_version") != 1 or not isinstance(record.get("locations"), dict):
            raise ValueError(f"Invalid location catalog: {path}")
        record["locations"].update({str(old): str(new) for old, new in locations.items()})
        record["updated_at"] = datetime.now(timezone.utc).isoformat()
        atomic_json(path, record)


def working_path(path, root="artifacts"):
    """Resolve an execution location and reject writes into durable storage.

    Older callers may use an external working directory. This guard preserves
    that compatibility while ensuring a historical alias or symlink cannot turn
    a writable execution directory into a published artifact or catalog.
    """
    root = Path(root).expanduser().resolve()
    destination = resolve_path(path, root).resolve()
    for kind in ("checkpoints", "collections", "analyses", "catalog"):
        if destination.is_relative_to(root / kind):
            raise ValueError(
                f"Execution directory resolves into durable storage: {destination}; "
                f"choose a new directory under {root / '.working'}"
            )
    return destination

