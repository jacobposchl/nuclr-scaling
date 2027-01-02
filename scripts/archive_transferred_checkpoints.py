"""Restore missing checkpoint payloads or preserve unclassified transfers.

Run as a CPU module on a quiescent workstation. The first pass reads bytes
without deserializing them. Review the private plan before publication. All
source names survive both passes. Registration and retirement are separate.
"""

import argparse
import json
import os
from pathlib import Path
import re
import stat

from src.artifacts.inputs import registration
from src.artifacts.lifecycle import catalog_lock, protected_source
from src.artifacts.store import ArtifactStore, digest, file_digest


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def direct(path, *, folder=True):
    info = path.lstat()
    expected = stat.S_ISDIR if folder else stat.S_ISREG
    require(expected(info.st_mode) and path.resolve(strict=True) == path
            and info.st_uid == os.getuid(), "Expected a direct, owned path")
    return info


def inventory(source):
    root = direct(source)
    device = root.st_dev
    directories = {"": [device, root.st_ino]}
    files = {}
    for variant in source.iterdir():
        folder = direct(variant)
        directories[variant.name] = [folder.st_dev, folder.st_ino]
        require(re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", variant.name), "Unexpected folder")
        for path in variant.iterdir():
            info = direct(path, folder=False)
            require(re.fullmatch(r"epoch_[0-9]+\.pt", path.name) and info.st_dev == device
                    and 0 < info.st_size <= 2**31, "Unexpected checkpoint")
            files[path.relative_to(source).as_posix()] = [
                device, info.st_ino, info.st_size, info.st_mtime_ns]
    require(0 < len(files) <= 128 and sum(row[2] for row in files.values()) <= 16 * 2**30,
            "Unexpected inventory size")
    return {"directories": directories, "files": files}


def manifests(store):
    by_hash = {}
    for folder in (store.root / "checkpoints").iterdir():
        direct(folder)
        if folder.name == "payloads":
            continue
        direct(folder / "manifest.json", folder=False)
        manifest = store.read("checkpoints", folder.name, verify=False)
        sha = manifest["recipe"]["checkpoint_sha256"]
        require(re.fullmatch("[0-9a-f]{64}", sha), "Invalid checkpoint digest")
        by_hash.setdefault(sha, []).append(manifest)
    return by_hash


def provenance(name):
    # An epoch-like filename does not establish a dataset, epoch or run identity.
    return {"provenance": "unknown", "transferred_filename": name}


def payload(store, sha):
    return store.root / "checkpoints" / "payloads" / sha / "checkpoint.pt"


def check_target(store, sha, source):
    target = payload(store, sha)
    if os.path.lexists(target.parent):
        direct(target.parent)
        require(set(target.parent.iterdir()) <= {target}, "Unexpected payload directory")
    linked = os.path.lexists(target)
    if linked:
        direct(target, folder=False)
        require(target.samefile(source), "Competing checkpoint payload")
    require(direct(source, folder=False).st_nlink == (2 if linked else 1),
            "Unexpected hard links")
    return linked


def plan(store, source, inventory_sha256):
    current = inventory(source)
    require(digest(current) == inventory_sha256, "Source inventory changed")
    published = manifests(store)
    rows = []
    seen = set()
    for name, (_, _, size, _) in sorted(current["files"].items()):
        path = source / name
        sha = file_digest(path)
        require(sha not in seen, "Repeated transfer bytes require identity review")
        seen.add(sha)
        matches = published.get(sha, [])
        require(len(matches) <= 1, "Ambiguous checkpoint identity")
        new_id = store.identity("checkpoints", {
            "checkpoint_sha256": sha, "training": provenance(name)})
        version = matches[0]["id"] if matches else new_id
        linked = check_target(store, sha, path)
        if not matches:
            require(not linked, "Unclaimed payload requires review")
        row = dict(name=name, sha256=sha, size=size, versionId=version,
                   action="preserve_unknown" if version == new_id else "restore")
        if matches:
            folder = store.path("checkpoints", version)
            ref = folder / "reference.json"
            direct(ref, folder=False)
            require(matches[0]["files"] == {"reference.json": file_digest(ref)},
                    "Expected a single immutable external reference")
            original = json.loads(ref.read_text())
            require(not original.get("relative") and original["size"] == size,
                    "Reference size or type mismatch")
            if version == new_id:
                require(original["path"] == str(path), "Competing archive reference")
            else:
                old = Path(original["path"])
                require(old.is_absolute() and old.is_relative_to(store.root.parent)
                        and old.resolve(strict=False) == old, "Unexpected historical path")
                try:
                    old.lstat()
                except FileNotFoundError:
                    pass
                else:
                    raise ValueError("Existing checkpoint has a live or ambiguous source")
                row["manifestSha256"] = file_digest(folder / "manifest.json")
        locks = store.root / ".working" / "locks"
        for lock in (locks / f"checkpoint-payload-{sha}.lock",
                     locks / f"checkpoints-{version}.lock"):
            if os.path.lexists(lock):
                require(direct(lock, folder=False).st_nlink == 1, "Unexpected lock")
        rows.append(row)
    require(inventory(source) == current, "Source changed during audit")
    return rows


def publish(store, source, rows):
    for row in rows:
        version, sha, name = row["versionId"], row["sha256"], row["name"]
        path = source / name
        if row["action"] == "preserve_unknown":
            require(store.register_checkpoint(path, provenance(name),
                                             f"Unverified transfer {name}") == version,
                    "Registration identity changed")
        else:
            manifest = store.path("checkpoints", version) / "manifest.json"
            require(file_digest(manifest) == row["manifestSha256"], "Manifest changed")
        # Create the link exclusively before materialization. The general-purpose
        # fallback from a failed hard link to a full copy is unsafe on a tight disk.
        with catalog_lock(store.root, "checkpoint-payload-" + sha):
            target = payload(store, sha)
            if not check_target(store, sha, path):
                target.parent.parent.mkdir(mode=0o700, exist_ok=True)
                direct(target.parent.parent)
                target.parent.mkdir(mode=0o700, exist_ok=True)
                direct(target.parent)
                os.link(path, target, follow_symlinks=False)
            require(check_target(store, sha, path), "Missing owned payload")
        require(store.materialize_checkpoint(version, copy_source=False) == target,
                "Unexpected materialized path")
    results = registration(store, "workstation", "checkpoint",
                           [row["versionId"] for row in rows])
    for record, row in zip(results, rows, strict=True):
        target = payload(store, row["sha256"])
        require(record["locations"] == [{"host": "workstation", "path": str(target)}]
                and check_target(store, row["sha256"], source / row["name"]),
                "Unexpected registration location")
    return results


def archive(root, output, mode, inventory_sha256, plan_sha256=None):
    require(mode in ("check", "publish") and (mode == "publish") == bool(plan_sha256),
            "Publication requires the reviewed plan digest")
    direct(root)
    direct(output)
    require(root.name == "artifacts" and not protected_source(root)
            and not os.path.lexists(root / "catalog"), "Expected a catalog-free store")
    sources = [p for p in root.parent.iterdir() if re.fullmatch("transferr?ed_ckpts", p.name)]
    require(len(sources) == 1, "Expected one transfer folder")
    source = sources[0]
    require(direct(source).st_dev == direct(root / "checkpoints").st_dev,
            "Cannot hard-link across devices")
    require(not output.is_relative_to(root) and not output.is_relative_to(source)
            and not protected_source(output), "Unexpected output location")
    for name in ("archive.json", "registration.json"):
        require(not os.path.lexists(output / name), "Expected fresh output")
    for directory in (root / ".working", root / ".working/locks",
                      root / ".working/publication", root / "checkpoints/payloads"):
        if os.path.lexists(directory):
            direct(directory)
            if directory.name == "publication":
                require(not any(directory.iterdir()), "Pending publication requires review")
    store = ArtifactStore(root)
    rows = plan(store, source, inventory_sha256)
    checksum = digest(rows)
    if mode == "publish":
        require(checksum == plan_sha256, "Reviewed plan changed")
        records = publish(store, source, rows)
        require(digest(inventory(source)) == inventory_sha256, "Source inventory changed")
        with (output / "registration.json").open("x") as stream:
            json.dump(records, stream, allow_nan=False)
    summary = dict(mode=mode, job_id=os.environ.get("EDEN_JOB_ID"), count=len(rows),
                   matched=sum(row["action"] == "restore" for row in rows),
                   inventory_sha256=inventory_sha256, plan_sha256=checksum)
    with (output / "archive.json").open("x") as stream:
        json.dump(dict(summary, files=rows), stream, allow_nan=False)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--inventory-sha256", required=True)
    parser.add_argument("--mode", choices=("check", "publish"), required=True)
    parser.add_argument("--plan-sha256")
    args = parser.parse_args()
    print(json.dumps(archive(args.store, Path(os.environ["EDEN_OUTPUT_DIR"]), args.mode,
                             args.inventory_sha256, args.plan_sha256)))


if __name__ == "__main__":
    main()
