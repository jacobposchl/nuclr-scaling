"""Content-addressed manifests with atomic publication and payload validation.

No database service is required. Only directories containing a valid manifest
are visible. Producers work in private staging directories and never mutate
published artifacts. JSON identity excludes display labels and timestamps.
"""

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

from .lifecycle import catalog_lock, protected_source, resolve_path


KINDS = {"checkpoints", "collections", "analyses"}
SCHEMA_VERSION = 1
PROJECT = Path(__file__).resolve().parents[2]


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_digest(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def implementation_stamp():
    """Fingerprint source and numeric-library versions, including uncommitted edits."""
    paths = sorted((PROJECT / "src").rglob("*.py"))
    packages = {}
    for name in ("numpy", "torch", "torch-brain", "h5py", "scikit-learn", "matplotlib", "umap-learn", "numba", "pynndescent", "joblib"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {"source_sha256": digest({str(p.relative_to(PROJECT)): file_digest(p) for p in paths}),
            "packages": packages}


class ArtifactStore:
    def __init__(self, root="artifacts", *, inputs=None):
        self.root = Path(root).expanduser().resolve()
        self.inputs = inputs or {}

    def path(self, kind, artifact_id):
        if kind not in KINDS or not re.fullmatch(r"[0-9a-f]{64}", artifact_id):
            raise ValueError("Expected a valid artifact kind and full SHA256 ID")
        if artifact_id in self.inputs:
            from .inputs import selected_folder
            return selected_folder(self.root, kind, artifact_id, self.inputs[artifact_id])
        return self.root / kind / artifact_id

    def resolve_path(self, path):
        """Resolve moved legacy locations without changing scientific recipes."""
        return resolve_path(path, self.root)

    @contextmanager
    def defer_checkpoint_catalog(self):
        """Compatibility for older producer loops. Publishing needs no index refresh."""
        yield self

    def identity(self, kind, recipe):
        if kind not in KINDS:
            raise ValueError(kind)
        return digest({"schema_version": SCHEMA_VERSION, "kind": kind, "recipe": recipe})

    def read(self, kind, artifact_id, verify=True):
        folder = self.path(kind, artifact_id)
        if (folder / "manifest.json").is_symlink():
            raise ValueError("Linked artifact manifest")
        manifest = json.loads((folder / "manifest.json").read_text())
        if (manifest["id"] != artifact_id or manifest["kind"] != kind
                or manifest["schema_version"] != SCHEMA_VERSION
                or self.identity(kind, manifest["recipe"]) != artifact_id):
            raise ValueError(f"Invalid manifest: {folder}")
        selected = self.inputs.get(artifact_id)
        if selected and (digest(manifest["files"]) != selected["filesSha256"]
                         or ("parentsSha256" in selected and digest(manifest["parents"]) != selected["parentsSha256"])
                         or (kind == "checkpoints" and selected["checkpointSha256"]
                             != manifest["recipe"]["checkpoint_sha256"])):
            raise ValueError("Selected version disagrees with immutable manifest")
        if verify:
            for relative, checksum in manifest["files"].items():
                path = (folder / relative).resolve()
                if not path.is_relative_to(folder) or not path.is_file() or file_digest(path) != checksum:
                    raise ValueError(f"Missing or corrupt artifact payload: {relative}")
        return manifest

    def find(self, kind, recipe):
        artifact_id = self.identity(kind, recipe)
        if not self.path(kind, artifact_id).exists():
            return None
        return self.read(kind, artifact_id)

    @contextmanager
    def build(self, kind, recipe, label="", parents=(), *, published_from=None):
        """Yield (staging path or None on a cache hit, artifact ID).

        Failed producers leave no completed result. Concurrent identical writes
        are rejected by a kernel lock, released automatically after process exit.
        Old directory locks are reported rather than silently removed. The winner
        publishes by a same-filesystem directory rename.
        """
        recipe = json.loads(canonical(recipe))
        artifact_id = self.identity(kind, recipe)
        if artifact_id in self.inputs or protected_source(self.root):
            raise ValueError("A selected input or package cannot be a publication target")
        destination = self.path(kind, artifact_id)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            self.read(kind, artifact_id)
            yield None, artifact_id
            return
        old_lock = destination.parent / ("." + artifact_id + ".lock")
        if old_lock.exists():
            raise RuntimeError(f"Legacy artifact lock requires review: {old_lock}")
        lock_root = self.root / ".working" / "locks"
        lock_root.mkdir(parents=True, exist_ok=True)
        lock = (lock_root / f"{kind}-{artifact_id}.lock").open("a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close()
            raise RuntimeError(f"Artifact publication lock is held: {kind}/{artifact_id}") from None
        stage = None
        try:
            if destination.exists():
                self.read(kind, artifact_id)
                yield None, artifact_id
            else:
                working = self.root / ".working" / "publication"
                working.mkdir(parents=True, exist_ok=True)
                stage = Path(tempfile.mkdtemp(prefix=f"{kind}-{artifact_id[:12]}-", dir=working))
                yield stage, artifact_id
                files = {}
                for path in sorted(stage.rglob("*")):
                    if path.is_symlink():
                        raise ValueError("Artifact payloads must not contain symlinks")
                    if path.is_file():
                        if path == stage / "manifest.json":
                            raise ValueError("manifest.json is reserved for the store")
                        files[str(path.relative_to(stage))] = file_digest(path)
                write_json(stage / "manifest.json", {
                    "schema_version": SCHEMA_VERSION, "kind": kind, "id": artifact_id,
                    "label": label, "created_at": datetime.now(timezone.utc).isoformat(),
                    "recipe": recipe, "parents": list(parents), "files": files,
                    **({"published_from": str(published_from)} if published_from else {}),
                })
                os.rename(stage, destination)
                stage = None
        finally:
            if stage is not None:
                shutil.rmtree(stage)
            lock.close()

    def list(self, kind=None):
        kinds = [kind] if kind else sorted(KINDS)
        if any(k not in KINDS for k in kinds):
            raise ValueError(kind)
        for current in kinds:
            versions = {p.parent.name for p in (self.root / current).glob("*/manifest.json")
                        if not p.parent.name.startswith(".")}
            if self.inputs:
                from .inputs import KINDS as input_kinds
                versions.update(k for k, v in self.inputs.items() if input_kinds[v["kind"]] == current)
            for version in sorted(versions):
                yield self.read(current, version, verify=False)

    def register_checkpoint(self, path, training_provenance, label=""):
        """Record, but do not copy, a checkpoint. Its bytes are rechecked on use.

        training_provenance should contain the run identifier, dataset/session
        selections, and split artifact, or explicitly state unknown provenance.
        """
        path = self.resolve_path(path).resolve(strict=True)
        recipe = {"checkpoint_sha256": file_digest(path), "training": training_provenance}
        with self.build("checkpoints", recipe, label) as (stage, artifact_id):
            if stage is not None:
                write_json(stage / "reference.json", {"path": str(path), "size": path.stat().st_size})
        return artifact_id

    def checkpoint_id_for_path(self, path, verify=True):
        """Reuse a producer's identity when a path identifies it unambiguously.

        Equal weights alone do not merge historical scientific identities. A
        shared legacy payload can have multiple valid registrations; ambiguous
        paths return None so callers can use their original provenance recipe.
        """
        requested = Path(path).expanduser()
        requested = Path(os.path.abspath(requested if requested.is_absolute()
                                           else self.root.parent / requested))
        payload = self.resolve_path(path)
        checkpoint_root = self.root / "checkpoints"
        if payload.is_relative_to(checkpoint_root):
            relative = payload.relative_to(checkpoint_root)
            if len(relative.parts) > 1 and re.fullmatch(r"[0-9a-f]{64}", relative.parts[0]):
                artifact_id = relative.parts[0]
                if self.checkpoint_path(artifact_id, verify=verify) == payload:
                    return artifact_id
        exact, candidates = [], []
        requested_hash = None
        for manifest in self.list("checkpoints"):
            artifact_id = manifest["id"]
            reference = json.loads((self.path("checkpoints", artifact_id) / "reference.json").read_text())
            original = Path(reference["path"]).expanduser()
            if not reference.get("relative"):
                original = Path(os.path.abspath(original if original.is_absolute()
                                                else self.root.parent / original))
                if original == requested and payload.is_file():
                    # A rolling name may now hold different bytes from an owned
                    # snapshot. Never attribute the new bytes to the old ID.
                    if requested_hash is None:
                        requested_hash = file_digest(payload)
                    if requested_hash == manifest["recipe"]["checkpoint_sha256"]:
                        exact.append(artifact_id)
            if self.checkpoint_path(artifact_id, verify=False) == payload:
                if (not reference.get("relative") and requested_hash is not None
                        and requested_hash != manifest["recipe"]["checkpoint_sha256"]):
                    continue
                candidates.append(artifact_id)
        matches = exact or candidates
        if len(matches) == 1:
            self.checkpoint_path(matches[0], verify=verify)
            return matches[0]
        # A resumed execution can inherit a logical epoch name for a shared
        # legacy payload. Its explicit pointer preserves the source identity
        # even though the new working alias was never in the old manifest.
        pointer = self.resolve_path(requested.parent / "checkpoint_artifacts.json")
        if pointer.is_file():
            record = json.loads(pointer.read_text())
            if record.get("schema_version") != 1 or not isinstance(record.get("checkpoints"), dict):
                raise ValueError(f"Invalid checkpoint pointers: {pointer}")
            pointed = set()
            for item in record["checkpoints"].values():
                role = item.get("role")
                name = f"epoch_{item.get('epoch')}.pt" if role == "epoch" else f"{role}.pt"
                artifact_id = item.get("artifact_id")
                if name != requested.name or not artifact_id or not item.get("path"):
                    continue
                if (self.resolve_path(item["path"]) == payload
                        and self.checkpoint_path(artifact_id, verify=False) == payload):
                    pointed.add(artifact_id)
            if len(pointed) == 1:
                artifact_id = pointed.pop()
                self.checkpoint_path(artifact_id, verify=verify)
                return artifact_id
        return None

    def publish_directory(self, source, kind, recipe, label="", parents=(), remove_source=False):
        """Publish a completed working product through the normal store contract.

        Source retirement is separate. Never recursively remove a caller's
        working directory, including on a verified cache hit.
        """
        if remove_source:
            raise ValueError("Directory retirement is unsupported. Preserve and review the working source.")
        source = Path(source).expanduser()
        if source.is_symlink():
            raise ValueError("Publish the actual product directory, not a symbolic link")
        source = source.resolve(strict=True)
        if not source.is_dir():
            raise ValueError("Expected a completed product directory")
        files = {}
        for path in sorted(source.rglob("*")):
            if path.is_symlink() or path == source / "manifest.json":
                raise ValueError(f"Cannot republish an artifact manifest or symlink: {path}")
            if path.is_file():
                files[str(path.relative_to(source))] = file_digest(path)
        with self.build(kind, recipe, label, parents) as (stage, artifact_id):
            if stage is not None:
                for relative, checksum in files.items():
                    destination = stage / relative
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source / relative, destination)
                    if file_digest(destination) != checksum:
                        raise ValueError(f"Product changed while being published: {relative}")
        published = self.read(kind, artifact_id)
        if published["files"] != files:
            raise ValueError("Existing artifact recipe has different payloads")
        return artifact_id

    def check_retirement(self, source, manifest):
        """Never retire a different source on a cache hit or remove durable inputs."""
        if (manifest.get("published_from") != str(source) or protected_source(source)
                or any(source.is_relative_to(Path(row["path"])) for row in self.inputs.values())
                or any(source.is_relative_to(self.root / name) for name in KINDS | {"catalog"})
                or self.root.is_relative_to(source)):
            raise ValueError("Cannot retire source without its own publication provenance")

    def publish_checkpoint(self, path, training_provenance, label="", remove_source=False,
                           provenance_files=(), before_retire=None):
        """Publish retained checkpoint bytes and their provenance atomically.

        New products own their weights. Re-registering a legacy reference keeps
        its ID and manifest intact and materializes its bytes separately. Use
        remove_source only for a retained, completed write, never rolling resume
        state. A retry after interruption is idempotent.
        """
        # A producer may deliberately rewrite a working filename which already
        # has a historical relocation. Publish the bytes it just wrote.
        direct = Path(path).expanduser()
        if remove_source and (not direct.is_file() or direct.resolve() != direct.absolute()):
            raise ValueError("Retire only a direct working file, never a missing name or link")
        source = (direct if direct.exists() else self.resolve_path(path)).resolve(strict=True)
        if remove_source and protected_source(source):
            raise ValueError("Cannot retire a package or published input")
        original = source.stat()
        checksum = file_digest(source)
        recipe = {"checkpoint_sha256": checksum, "training": training_provenance}
        with self.build("checkpoints", recipe, label,
                        parents=training_provenance.get("parents", ()),
                        published_from=source if remove_source else None) as (stage, artifact_id):
            if stage is not None:
                destination = stage / "checkpoint.pt"
                # A failed receipt must not leave a mutable hardlink to published bytes.
                shutil.copy2(source, destination)
                if file_digest(destination) != checksum:
                    raise ValueError("Checkpoint changed while being published")
                write_json(stage / "reference.json", {
                    "path": "checkpoint.pt", "relative": True,
                    "size": destination.stat().st_size, "original_name": source.name,
                })
                for record in provenance_files:
                    record = Path(record)
                    if record.is_file():
                        destination = stage / "provenance" / record.name
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(record, destination)
        payload = self.checkpoint_path(artifact_id, verify=False)
        if not payload.is_relative_to(self.root / "checkpoints"):
            payload = self.materialize_checkpoint(artifact_id)
        if remove_source and source != payload:
            self.check_retirement(source, self.read("checkpoints", artifact_id, verify=False))
            if file_digest(payload) != checksum:
                raise ValueError("Published checkpoint changed before retirement")
            if before_retire is not None:
                before_retire(artifact_id, payload)
            if (file_digest(source) != checksum or source.is_symlink()
                    or not os.path.samestat(original, source.stat())):
                raise ValueError("Working checkpoint changed before retirement")
            source.unlink()
        return artifact_id

    def materialize_checkpoint(self, artifact_id, copy_source=True):
        """Give a legacy checkpoint owned storage without editing its manifest.

        Identical registered bytes share one payload. The original name is kept
        until the caller verifies its migration and removes it. Retained source
        checkpoints must be immutable; rolling files should be published via
        publish_checkpoint, which takes a separate snapshot by default. Use
        copy_source=True when loading a legacy registration as a training input
        so later in-place source edits cannot affect its owned payload.
        """
        manifest = self.read("checkpoints", artifact_id, verify=False)
        checksum = manifest["recipe"]["checkpoint_sha256"]
        source = self.checkpoint_path(artifact_id)
        if source.is_relative_to(self.root / "checkpoints"):
            if copy_source and source.stat().st_nlink > 1:
                ref = json.loads((self.path("checkpoints", artifact_id) / "reference.json").read_text())
                if not ref.get("relative"):
                    original = Path(ref["path"])
                    if original.exists() and original != source and original.samefile(source):
                        raise ValueError("Owned snapshot still shares an inode with the original file")
            return source
        destination = self.root / "checkpoints" / "payloads" / checksum / "checkpoint.pt"
        with catalog_lock(self.root, "checkpoint-payload-" + checksum):
            if destination.exists():
                if file_digest(destination) != checksum:
                    raise ValueError(f"Corrupt owned checkpoint payload: {destination}")
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                working = self.root / ".working" / "publication"
                working.mkdir(parents=True, exist_ok=True)
                stage = Path(tempfile.mkdtemp(prefix="checkpoint-payload-", dir=working))
                try:
                    temporary = stage / "checkpoint.pt"
                    try:
                        if copy_source:
                            shutil.copy2(source, temporary)
                        else:
                            os.link(source, temporary)
                    except OSError:
                        shutil.copy2(source, temporary)
                    if file_digest(temporary) != checksum:
                        raise ValueError("Checkpoint changed while being materialized")
                    os.replace(temporary, destination)
                finally:
                    shutil.rmtree(stage)
        return destination

    def checkpoint_path(self, artifact_id, verify=True, resolve_location=None):
        manifest = self.read("checkpoints", artifact_id, verify=verify)
        folder = self.path("checkpoints", artifact_id)
        payload_hash = manifest["recipe"]["checkpoint_sha256"]
        reference_path = folder / "reference.json"
        if (not re.fullmatch("[0-9a-f]{64}", payload_hash) or reference_path.is_symlink()
                or file_digest(reference_path) != manifest["files"]["reference.json"]):
            raise ValueError("Invalid checkpoint reference or checksum")
        reference = json.loads(reference_path.read_text())
        selected = self.inputs.get(artifact_id)
        if reference.get("relative"):
            path = (folder / reference["path"]).resolve()
            if (not path.is_relative_to(folder) or manifest["files"].get(reference["path"]) != payload_hash
                    or (selected and Path(selected["path"]) != path)):
                raise ValueError("Checkpoint reference escapes or disagrees with its artifact")
        elif selected:
            path = Path(selected["path"])
        else:
            # Transfers and materialization retain immutable references and put
            # their verified payload under the declared digest, even after relocation.
            owned = folder.parent / "payloads" / payload_hash / "checkpoint.pt"
            if owned.is_file():
                if owned.resolve() != owned:
                    raise ValueError("Linked checkpoint payload")
                path = owned
            else:
                path = (resolve_location or self.resolve_path)(reference["path"])
        if verify and file_digest(path) != payload_hash:
            raise ValueError("Checkpoint bytes changed after registration")
        return path
