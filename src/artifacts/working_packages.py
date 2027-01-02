"""Check and preserve complete transport bundles on their original filesystem.

The source and publication area must be quiescent. A directory lock serializes
preservation jobs without writing any lock or staging file under .working.
Only the new durable destinations and the caller's Job output are written.
"""

from contextlib import contextmanager
import ctypes
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile

from .extraction_archive import direct, require, snapshot
from .inputs import registration
from .lifecycle import protected_source
from .packages import verify_package
from .store import ArtifactStore, canonical, digest, file_digest, write_json


OPERATION = "preserve_working_packages_v1"
MAP = "archive-map.json"


def inventory(source):
    # Publishing hard links changes ctime and nlink. The source entries,
    # bytes, identities, modification times and permissions must stay fixed.
    return {key: [kind, dev, ino, size, ns, mode]
            for key, (kind, dev, ino, _, size, ns, mode) in snapshot(source).items()}


def _directory(path, create=False):
    if create and not os.path.lexists(path):
        path.mkdir(mode=0o700)
    require(direct(path).is_dir() and path.stat().st_uid == os.geteuid(),
            "Expected a direct, owned directory")
    return path


@contextmanager
def locked(root):
    _directory(root)
    fd = os.open(root, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not protected_source(root) and not os.path.lexists(root / "catalog"),
                "Expected a catalog-free publication root")
        for name in ("checkpoints", "collections", "analyses", "checkpoints/payloads"):
            if os.path.lexists(root / name):
                _directory(root / name)
        yield
    finally:
        os.close(fd)


@contextmanager
def _new_directory(target):
    """Atomic no-replace promotion on Linux. Never enter a copy fallback."""
    _directory(target.parent)
    require(not os.path.lexists(target), "Destination already exists")
    rename = ctypes.CDLL(None, use_errno=True).renameat2
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".publish-") as temporary:
        stage = Path(temporary) / "content"
        stage.mkdir(mode=0o700)
        yield stage
        # AT_FDCWD, RENAME_NOREPLACE
        if rename(-100, bytes(stage), -100, bytes(target), 1) != 0:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))


def _check_existing(store, manifest):
    folder = store.path(manifest["kind"], manifest["id"])
    if not os.path.lexists(folder):
        return None
    entries = snapshot(folder)
    existing = store.read(manifest["kind"], manifest["id"])
    require({p for p, info in entries.items() if info[0] == "f"}
            == set(existing["files"]) | {"manifest.json"}, "Unexpected destination files")
    def science(m):
        return {k: v for k, v in m.items() if k != "created_at"}
    require(canonical(science(existing)) == canonical(science(manifest)),
            "Conflicting published version")
    return file_digest(folder / "manifest.json")


def _legacy_target(store, relative, checksum):
    target = store.root / relative
    require(relative == f"checkpoints/payloads/{checksum}/checkpoint.pt",
            "Unexpected portable checkpoint layout")
    if os.path.lexists(target.parent):
        _directory(target.parent)
        require(list(target.parent.iterdir()) == [target] and direct(target).is_file()
                and file_digest(target) == checksum, "Competing portable checkpoint")


def _inspect_package(store, source, directory, files, locations, claims):
    package = source / directory
    # Validate package identity, every declared size and SHA, coverage,
    # dependency lineage, internal catalog and generated inventories.
    verified = verify_package(package)
    ready = json.loads((package / "READY.json").read_text())
    package_id = verified["package_id"]
    require(ready["state"] == "ready" and ready["package_id"] == package_id,
            "Invalid ready receipt")
    record = json.loads((package / "package.json").read_text())
    portable = ArtifactStore(package / "artifacts")
    covered = set()
    for item in record["artifacts"]:
        kind, version = item["kind"], item["id"]
        require(kind in ("collections", "checkpoints") and version not in locations,
                "Unexpected or ambiguous package version")
        manifest = portable.read(kind, version, verify=False)
        existing = _check_existing(store, manifest)
        prefix = item["path"] + "/"
        signature = record["files"][prefix + "manifest.json"]["sha256"]
        covered.add(prefix + "manifest.json")
        for relative, checksum in manifest["files"].items():
            name = prefix + relative
            covered.add(name)
            canonical_path = name.removeprefix("artifacts/")
            files[f"{directory}/{name}"] = [checksum, canonical_path]
            claims[canonical_path] = checksum
        local = store.path(kind, version)
        packaged = portable.path(kind, version)
        if kind == "checkpoints":
            packaged = portable.checkpoint_path(version, verify=False)
            relative = packaged.relative_to(portable.root).as_posix()
            local = store.root / relative
            if not relative.startswith(f"checkpoints/{version}/"):
                checksum = manifest["recipe"]["checkpoint_sha256"]
                _legacy_target(store, relative, checksum)
                name = "artifacts/" + relative
                files[f"{directory}/{name}"] = [checksum, relative]
                claims[relative] = checksum
                covered.add(name)
        locations[version] = dict(versionId=version, kind=kind[:-1], packageId=package_id,
                                  source=str(packaged), destination=str(local),
                                  sourceManifestSha256=signature,
                                  destinationManifestSha256=existing or signature)
    for relative in set(record["files"]) - covered:
        require(re.fullmatch(r"provenance/[^/]+/[a-f0-9]{64}/manifest\.json", relative),
                "Unclassified package data")
    return package_id


def inspect_source(store, inventory_sha256):
    source = store.root / ".working/packages"
    entries = inventory(source)
    require(source.stat().st_dev == store.root.stat().st_dev
            and digest(entries) == inventory_sha256, "Source inventory changed")
    files, packages, locations, claims = {}, {}, {}, {}
    for name in sorted(entries):
        if not name.endswith("/package.json"):
            continue
        folder = name.removesuffix("/package.json")
        if f"{folder}/READY.json" not in entries:
            continue
        package_id = _inspect_package(store, source, folder, files, locations, claims)
        require(package_id not in packages, "Repeated package identity")
        packages[package_id] = folder
    require(packages and locations, "No ready checkpoint or collection packages")
    # Preserve sidecars, transport plans, dependency records, original manifests,
    # and any incomplete import receipts. An inbound payload is allowed only if
    # the identical file is covered by an authenticated ready artifact.
    for name, info in entries.items():
        if info[0] != "f" or name in files:
            continue
        match = re.fullmatch(r"\.incoming-[^/]+/artifacts/(.+)", name)
        target = match[1] if match and match[1] in claims else None
        if target is None:
            require(Path(name).suffix in {".json", ".tsv", ".txt", ".lock"}
                    and info[3] <= 64 * 2**20, "Unclassified transport file")
        sha = file_digest(source / name)
        if target:
            require(sha == claims[target], "Incoming file differs from ready version")
        files[name] = [sha, target]
    require(entries == inventory(source), "Changed during package verification")
    return dict(entries=entries, files=files, packages=packages,
                locations=[locations[k] for k in sorted(locations)])


def _install(store, plan):
    source = store.root / ".working/packages"
    for kind in ("checkpoints", "collections"):
        _directory(store.root / kind, create=True)
    _directory(store.root / "checkpoints/payloads", create=True)
    for name, (sha, dest) in plan["files"].items():
        if not dest or not dest.startswith("checkpoints/payloads/"):
            continue
        target = store.root / dest
        _legacy_target(store, dest, sha)
        if not target.exists():
            with _new_directory(target.parent) as stage:
                os.link(source / name, stage / target.name, follow_symlinks=False)
                require(file_digest(stage / target.name) == sha, "Changed legacy payload")
    for row in plan["locations"]:
        kind, version = row["kind"] + "s", row["versionId"]
        package = source / plan["packages"][row["packageId"]] / "artifacts"
        folder = package / kind / version
        target = store.path(kind, version)
        raw = direct(folder / "manifest.json").read_bytes()
        require(hashlib.sha256(raw).hexdigest() == row["sourceManifestSha256"],
                "Source manifest changed before publication")
        manifest = json.loads(raw)
        if os.path.lexists(target):
            require(_check_existing(store, manifest) == row["destinationManifestSha256"],
                    "Changed existing destination")
            continue
        with _new_directory(target) as stage:
            for name, checksum in {**manifest["files"],
                                   "manifest.json": row["sourceManifestSha256"]}.items():
                require(not Path(name).is_absolute() and ".." not in Path(name).parts,
                        "Invalid artifact file name")
                dest = stage / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                os.link(direct(folder / name), dest, follow_symlinks=False)
                require(direct(dest).is_file() and file_digest(dest) == checksum,
                        "Changed during link publication")


def _recipe(inventory_sha256, plan_sha256):
    return dict(operation=OPERATION, inventory_sha256=inventory_sha256, plan_sha256=plan_sha256)


def _evidence(plan):
    return {"records/" + name: sha for name, (sha, dest) in plan["files"].items() if not dest}


def _parents(plan):
    return [{"kind": r["kind"] + "s", "id": r["versionId"]} for r in plan["locations"]]


def publish(store, plan, inventory_sha256, plan_sha256):
    require(digest(plan) == plan_sha256, "Unexpected package plan")
    recipe = _recipe(inventory_sha256, plan_sha256)
    version = store.identity("analyses", recipe)
    target = store.path("analyses", version)
    source = store.root / ".working/packages"
    _directory(target.parent, create=True)
    if os.path.lexists(target):
        read_archive(store, version, inventory_sha256, plan_sha256)
    _install(store, plan)
    require(inventory(source) == plan["entries"], "Package changed during publication")
    if not os.path.lexists(target):
        with _new_directory(target) as stage:
            records = _evidence(plan)
            for name, sha in records.items():
                dest = stage / name
                dest.parent.mkdir(exist_ok=True, parents=True)
                # Preserve a snapshot of the small evidence files independently
                # of unfinished imports. No model or embedding bytes are copied.
                shutil.copyfile(direct(source / name.removeprefix("records/")), dest)
                require(file_digest(dest) == sha, "Transport evidence changed")
            (stage / MAP).write_text(canonical(plan))
            records[MAP] = file_digest(stage / MAP)
            write_json(stage / "manifest.json", dict(
                schema_version=1, id=version, kind="analyses", recipe=recipe,
                created_at=datetime.now(timezone.utc).isoformat(),
                label="Original checkpoint and collection package records",
                files=records, parents=_parents(plan)))
    return version


def read_archive(store, version, inventory_sha256, plan_sha256):
    folder = _directory(store.path("analyses", version))
    require(folder == store.root / "analyses" / version, "Wrong selected archive")
    entries = snapshot(folder)
    manifest = store.read("analyses", version)
    plan = json.loads((folder / MAP).read_text())
    require(digest(plan) == plan_sha256 and digest(plan["entries"]) == inventory_sha256
            and manifest["recipe"] == _recipe(inventory_sha256, plan_sha256)
            and manifest["parents"] == _parents(plan)
            and manifest["files"] == {**_evidence(plan), MAP: file_digest(folder / MAP)}
            and {p for p, v in entries.items() if v[0] == "f"}
            == set(manifest["files"]) | {"manifest.json"}, "Archive identity or proof mismatch")
    return plan


def verify_products(store, plan):
    """Rehash every canonical file and confirm coverage of the package proofs."""
    results = []
    verified = {}
    for kind in ("checkpoint", "collection"):
        ids = [r["versionId"] for r in plan["locations"] if r["kind"] == kind]
        if ids:
            results.extend(registration(store, "workstation", kind, ids, copy=True))
    paths = {r["versionId"]: r["locations"][0]["path"] for r in results}
    for row in plan["locations"]:
        kind, version = row["kind"] + "s", row["versionId"]
        folder = _directory(store.path(kind, version))
        require(file_digest(folder / "manifest.json") == row["destinationManifestSha256"]
                and row["destination"] == paths[version], "Unexpected canonical destination")
        manifest = store.read(kind, version, verify=False)
        for name, sha in manifest["files"].items():
            path = f"{kind}/{version}/{name}"
            direct(store.root / path)
            verified[path] = sha
        if kind == "checkpoints":
            path = Path(paths[version]).relative_to(store.root).as_posix()
            verified[path] = manifest["recipe"]["checkpoint_sha256"]
    for sha, dest in plan["files"].values():
        require(dest is None or verified.get(dest) == sha, "Unverified destination")
    return results
