"""Archive one reviewed, quiescent workstation .working tree, except packages.

Use check to inspect a private inventory, then publish with that plan digest.
Verify using the registered analysis handoff. No source retirement, database
access or weight deserialization. The analysis keeps the original relative
tree below records/, with links and payload references in archive-map.json.
"""

import argparse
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
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.artifacts import extraction_archive, lifecycle
from src.artifacts.inputs import add_input_args, parse_handoff, registration
from src.artifacts.store import ArtifactStore, canonical, digest, file_digest, write_json


OPERATION = "working_runs_archive_v1"
MAP = "archive-map.json"
RECEIPT = "checkpoint_artifacts.json"
SHARDS = {"embeddings.h5", "windows.json", "units.json"}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def direct(path, directory=False):
    info = path.lstat()
    valid = stat.S_ISDIR if directory else stat.S_ISREG
    require(valid(info.st_mode) and info.st_uid == os.geteuid()
            and path.resolve(strict=True) == path, f"Expected a direct owned path: {path}")
    return info


def inventory(source):
    """Hash the relative lstat inventory independently of later payload links."""
    device = direct(source, True).st_dev
    entries, links, seen = {}, {}, set()
    pending = [source]
    while pending:
        folder = pending.pop()
        with os.scandir(folder) as children:
            for child in children:
                if folder == source and child.name == "packages":
                    continue
                path = Path(child.path)
                rel = path.relative_to(source).as_posix()
                info = child.stat(follow_symlinks=False)
                require(info.st_uid == os.geteuid() and info.st_dev == device,
                        "Unexpected owner or mount")
                mode = info.st_mode
                target = None
                if stat.S_ISDIR(mode):
                    kind = "d"
                    pending.append(path)
                elif stat.S_ISLNK(mode):
                    kind = "l"
                    target = os.readlink(path)
                else:
                    require(stat.S_ISREG(mode) and info.st_ino not in seen,
                            "Special file or unreviewed interior hard link")
                    kind = "f"
                    seen.add(info.st_ino)
                    links[rel] = info.st_nlink
                entries[rel] = [kind, device, info.st_ino, info.st_size, info.st_mtime_ns,
                                mode, info.st_uid, info.st_gid, target]
    return entries, links


def source_digest(path, row):
    """Reject a changed inode or symlink before reading any source bytes."""
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
        before = os.fstat(stream.fileno())
        require(stat.S_ISREG(before.st_mode) and
                [before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns] == row[1:5],
                "Source replaced before hashing")
        result = hashlib.sha256()
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
        require(os.fstat(stream.fileno()).st_ctime_ns == before.st_ctime_ns,
                "Source changed during hashing")
        return result.hexdigest()


def reference(store, kind, version, path):
    direct(path)
    return {"kind": kind, "version_id": version,
            "path": path.relative_to(store.root).as_posix()}


def owned(store, checksum):
    return store.root / "checkpoints/payloads" / checksum / "checkpoint.pt"


def last_recipe(name, checksum, best, training):
    # Run identity and seed apply across a run. The best epoch and train step do not.
    facts = {"family": "ZEN", "run_id": training["run_id"], "checkpoint_role": "last",
             "paired_best_id": best, "source_relative": name}
    seed = (training.get("config") or {}).get("seed")
    if type(seed) is int and seed >= 0:
        facts["config"] = {"seed": seed}
    return {"checkpoint_sha256": checksum, "training": facts}


def checkpoint_index(store):
    result = {}
    for folder in (store.root / "checkpoints").iterdir():
        if not re.fullmatch(r"[a-f0-9]{64}", folder.name):
            continue
        path = folder / "checkpoint.pt"
        if os.path.lexists(path):
            info = direct(path)
            key = (info.st_dev, info.st_ino)
            require(key not in result, "Ambiguous published checkpoint inode")
            result[key] = folder.name
    return result


def collection_links(store, source, hashes, links):
    refs = {}
    manifests = {}
    for rel, count in links.items():
        if count == 1 or rel.endswith(".pt"):
            continue
        version, session, name = Path(rel).parts[-3:]
        require(count == 2 and name in SHARDS and re.fullmatch(r"session-\d+", session),
                "Unexpected shared record")
        path = store.path("collections", version) / session / name
        refs[rel] = reference(store, "collections", version, path)
        if version not in manifests:
            manifests[version] = store.read("collections", version, verify=False)
        require(path.samefile(source / rel)
                and manifests[version]["files"][f"{session}/{name}"] == hashes[rel],
                "Unverified collection link")
    return refs


def checkpoint_links(store, source, hashes, links, vc_id, vc_sha):
    index = checkpoint_index(store)
    vc_folder = store.path("checkpoints", vc_id)
    direct(vc_folder / "reference.json")
    vc_ref = json.loads((vc_folder / "reference.json").read_text())
    vc = Path(vc_ref["path"])
    vc_rel = vc.relative_to(source).as_posix()
    require(not vc_ref.get("relative") and vc.name == "last.pt"
            and hashes[vc_rel] == vc_sha and direct(vc).st_size == vc_ref["size"],
            "Registered last checkpoint disagrees with source")
    require(store.read("checkpoints", vc_id)["recipe"]["checkpoint_sha256"] == vc_sha,
            "Registered last checkpoint digest mismatch")
    refs, comparisons, new = {}, {}, {}
    weights = {key for key in links if key.endswith(".pt")}
    bests = {key for key in weights if Path(key).name == "best.pt"}
    lasts = {key for key in weights if Path(key).name == "last.pt"}
    paired = {str(Path(key).with_name("last.pt")) for key in bests}
    require(weights == bests | lasts and paired == lasts - {vc_rel}, "Unpaired or unknown weights")
    for name in sorted(bests):
        path = source / name
        info = direct(path)
        version = index.get((info.st_dev, info.st_ino))
        require(version and info.st_nlink == 2, "Missing paired published best")
        manifest = store.read("checkpoints", version, verify=False)
        training = manifest["recipe"]["training"]
        target = store.checkpoint_path(version, verify=False)
        require(target == store.path("checkpoints", version) / "checkpoint.pt"
                and target.samefile(path) and hashes[name] == manifest["recipe"]["checkpoint_sha256"]
                and training["family"] == "ZEN" and training["checkpoint_role"] == "best"
                and path.parent.parent.name == "checkpoints" and training["run_id"] == path.parent.name,
                "Unverified ZEN best checkpoint")
        refs[name] = reference(store, "checkpoints", version, target)
        last = str(Path(name).with_name("last.pt"))
        identical = hashes[name] == hashes[last]
        comparisons[last] = {"best": name, "identical": identical}
        if identical:
            refs[last] = refs[name]
        else:
            recipe = last_recipe(last, hashes[last], version, training)
            new[last] = {"recipe": recipe, "parents": manifest["parents"]}
    for name in sorted(lasts):
        path = source / name
        if name not in refs:
            version = vc_id if name == vc_rel else store.identity("checkpoints", new[name]["recipe"])
            target = owned(store, hashes[name])
            refs[name] = {"kind": "checkpoints", "version_id": version,
                          "path": target.relative_to(store.root).as_posix()}
        else:
            target = store.root / refs[name]["path"]
        if os.path.lexists(target):
            direct(target)
            require(file_digest(target) == hashes[name], "Competing checkpoint payload")
        require(links[name] == (2 if target.exists() and path.samefile(target) else 1),
                "Unexpected last checkpoint links")
    return refs, comparisons, new


def pointer_aliases(store, records, names, retired):
    """Bind every epoch to its receipt, published ID and independently verified bytes."""
    aliases = {}
    for name in names:
        pointer = records / name
        direct(pointer)
        doc = json.loads(pointer.read_text())
        for row in doc["checkpoints"].values():
            role, epoch, version = row["role"], row["epoch"], row["artifact_id"]
            require(role in {"best", "epoch"} and type(epoch) is int and epoch > 0, "Invalid receipt")
            target = store.checkpoint_path(version)
            require(target == Path(row["path"]), "Receipt target mismatch")
            if role == "epoch":
                rel = str(Path(name).with_name(f"epoch_{epoch}.pt"))
                require(rel not in aliases and lifecycle.epoch_payload(store.root, pointer, epoch) == target,
                        "Ambiguous or unverified epoch")
                if retired:
                    logical = store.root / ".working" / rel
                    require(lifecycle.resolve_path(logical, store.root) == target, "Lost epoch alias")
                aliases[rel] = reference(store, "checkpoints", version, target)
    require(aliases, "Expected retained epoch receipts")
    return aliases


def inspect_source(store, expected, vc_id, vc_sha):
    source = store.root / ".working"
    entries, links = inventory(source)
    require(digest(entries) == expected, "Source inventory changed")
    hashes = {name: source_digest(source / name, entries[name]) for name in links}
    shards = collection_links(store, source, hashes, links)
    refs, comparisons, new = checkpoint_links(store, source, hashes, links, vc_id, vc_sha)
    names = sorted(n for n in links if Path(n).name == RECEIPT)
    aliases = pointer_aliases(store, source, names, False)
    require(inventory(source) == (entries, links), "Source changed during verification")
    return dict(entries=entries, sha256=hashes, references=refs | shards, aliases=aliases,
                comparisons=comparisons, vc_id=vc_id, vc_sha256=vc_sha, new_checkpoints=new)


def parents(plan):
    unique = {(row["kind"], row["version_id"])
              for group in ("references", "aliases") for row in plan[group].values()}
    return [{"kind": kind, "id": version} for kind, version in sorted(unique)]


def prepare_folder(folder):
    folder.mkdir(mode=0o700, exist_ok=True)
    direct(folder, True)


def rename_new(source, destination):
    """Linux RENAME_NOREPLACE also protects competing empty directories."""
    rename = ctypes.CDLL(None, use_errno=True).renameat2
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    if rename(-100, os.fsencode(source), -100, os.fsencode(destination), 1):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(destination))


def publish_version(store, output, kind, recipe, label, lineage, populate):
    """Use atomic store-format publication without creating locks or stages in .working."""
    version = store.identity(kind, recipe)
    dest = store.path(kind, version)
    prepare_folder(dest.parent)
    if not os.path.lexists(dest):
        stage = Path(tempfile.mkdtemp(prefix="run-archive-", dir=output))
        files = populate(stage)
        manifest = dict(schema_version=1, kind=kind, id=version, label=label,
                        created_at=datetime.now(timezone.utc).isoformat(),
                        recipe=recipe, parents=lineage, files=files)
        write_json(stage / "manifest.json", manifest)
        require(not os.path.lexists(dest), "Concurrent publication")
        # A failed publication keeps its private stage in Job output for diagnosis.
        rename_new(stage, dest)
    direct(dest, True)
    manifest = store.read(kind, version, verify=False)
    require(manifest["parents"] == lineage and manifest["recipe"] == recipe,
            "Conflicting publication")
    return version


def publish(store, output, plan, recipe):
    source = store.root / ".working"
    refs = plan["references"]
    new = plan["new_checkpoints"]
    for name in sorted(set(new) | {n for n in refs if refs[n]["version_id"] == plan["vc_id"]}):
        target = owned(store, plan["sha256"][name])
        prepare_folder(target.parent.parent)
        prepare_folder(target.parent)
        require(set(target.parent.iterdir()) <= {target}, "Unexpected checkpoint folder")
        if not os.path.lexists(target):
            direct(source / name)
            os.link(source / name, target, follow_symlinks=False)
        direct(target)
        require(file_digest(target) == plan["sha256"][name], "Owned checkpoint mismatch")
        if name in new:
            def reference_file(stage):
                write_json(stage / "reference.json", {"path": str(target), "size": target.stat().st_size})
                return {"reference.json": file_digest(stage / "reference.json")}

            record = new[name]
            version = publish_version(store, output, "checkpoints", record["recipe"],
                                      f"ZEN {Path(name).parent.name} last", record["parents"], reference_file)
            require(version == refs[name]["version_id"], "Checkpoint identity changed")

    def copy_records(stage):
        files = {}
        for name, fields in plan["entries"].items():
            target = stage / "records" / name
            if fields[0] == "d":
                target.mkdir(parents=True, exist_ok=True)
            elif fields[0] == "f" and name not in refs:
                direct(source / name)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source / name, target, follow_symlinks=False)
                direct(target)
                checksum = file_digest(target)
                require(checksum == plan["sha256"][name], "Changed record during copy")
                files["records/" + name] = checksum
        (stage / MAP).write_text(canonical(plan) + "\n")
        files[MAP] = file_digest(stage / MAP)
        require(inventory(source)[0] == plan["entries"], "Source changed during publication")
        return files

    return publish_version(store, output, "analyses", recipe, "Working run archive",
                           parents(plan), copy_records)


def verify_archive(store, version, recipe, retired, absent, state_sha256=None):
    require(state_sha256 is None or retired, "Shared metadata requires a retired archive")
    proof = extraction_archive.metadata_proof(store.root, state_sha256)
    folder = store.path("analyses", version)
    require(folder == store.root / "analyses" / version, "Expected a local registered archive")
    direct(folder / MAP)
    manifest = store.read("analyses", version, verify=False)
    plan = json.loads((folder / MAP).read_text())
    require(manifest["recipe"] == recipe and manifest["parents"] == parents(plan)
            and digest(plan) == recipe["plan_sha256"]
            and digest(plan["entries"]) == recipe["inventory_sha256"], "Archive map mismatch")
    hashes, refs = plan["sha256"], plan["references"]
    expected = {"records/" + name: checksum for name, checksum in hashes.items() if name not in refs}
    expected[MAP] = file_digest(folder / MAP)
    require(expected == manifest["files"], "Archive manifest differs from mapped records")
    records = folder / "records"
    require(set(folder.iterdir()) == {records, folder / MAP, folder / "manifest.json"}
            and not os.path.lexists(records / "packages"), "Unexpected archive members")
    snapshot, counts = inventory(records)
    actual_dirs = {k for k, v in snapshot.items() if v[0] == "d"}
    require(all(row[0] != "l" for row in snapshot.values())
            and actual_dirs == {k for k, v in plan["entries"].items() if v[0] == "d"}
            and set(counts) == hashes.keys() - refs.keys()
            and all(count == 1 for count in counts.values()), "Unexpected archive topology")
    for name in counts:
        require(file_digest(records / name) == hashes[name], "Corrupt archived record")
    collections = {}
    for name, row in refs.items():
        path = store.root / row["path"]
        version_id = row["version_id"]
        info = direct(path)
        if row["kind"] == "collections":
            if version_id not in collections:
                collections[version_id] = store.read("collections", version_id, verify=False)
            local = path.relative_to(store.path("collections", version_id)).as_posix()
            require(collections[version_id]["files"][local] == hashes[name],
                    "Changed collection reference")
        else:
            require(row["kind"] == "checkpoints" and store.checkpoint_path(version_id, verify=False) == path
                    and store.read("checkpoints", version_id, verify=False)["recipe"]["checkpoint_sha256"]
                    == hashes[name], "Changed checkpoint reference")
        require(file_digest(path) == hashes[name], "Changed published bytes")
        if retired and row["kind"] == "collections" and row["path"] in proof:
            source = plan["entries"][name]
            require((info.st_uid, info.st_gid) == tuple(source[6:8]), "Changed metadata ownership")
            original = ["f", source[1], source[2], 1, source[3], source[4], stat.S_IMODE(source[5])]
            actual = ["f", info.st_dev, info.st_ino, info.st_nlink, info.st_size,
                      info.st_mtime_ns, stat.S_IMODE(info.st_mode)]
            extraction_archive.verify_shared_metadata(row["path"], actual, original, proof)
        elif retired:
            require(info.st_nlink == 1, "Unexpected surviving payload links")
        elif absent:
            require(info.st_nlink in (1, 2), "Unexpected held payload links")
    names = sorted(n for n in counts if Path(n).name == RECEIPT)
    require(pointer_aliases(store, records, names, retired or absent) == plan["aliases"],
            "Changed epoch selection")
    return plan


def save(path, data):
    with path.open("x") as stream:
        stream.write(canonical(data) + "\n")


def require_retirement(root, state_sha256):
    working = root / ".working"
    if os.path.lexists(working):
        require(state_sha256 is not None, "Working tree still present")
        direct(working, directory=True)
        require(not any(working.iterdir()), "Working tree is not empty")


def archive(store, output, mode, inventory_sha, vc_id, vc_sha, plan_sha=None,
            retired=False, absent=False, state_sha256=None):
    require(state_sha256 is None or (mode == "verify" and retired),
            "--state-sha256 requires --mode verify --require-retired")
    require(mode in ("check", "publish", "verify") and bool(plan_sha) == (mode != "check"),
            "Publish and verify require a reviewed plan")
    require((mode == "verify") == bool(store.inputs) and not (retired and absent)
            and (not (retired or absent) or mode == "verify"),
            "Verify requires a single registered handoff")
    root = store.root
    direct(root, True)
    require(root.name == "artifacts" and not lifecycle.protected_source(root)
            and not os.path.lexists(root / "catalog"), "Expected a catalog-free artifact root")
    direct(root / "checkpoints", True)
    for child in ("collections", "analyses", "checkpoints/payloads"):
        if os.path.lexists(root / child):
            direct(root / child, True)
    require(direct(output, True).st_dev == root.stat().st_dev
            and not output.is_relative_to(root) and not root.is_relative_to(output)
            and not lifecycle.protected_source(output), "Expected independent output on the same device")
    for filename in (MAP, "archive-summary.json", "registration.json", "vc-registration.json"):
        require(not os.path.lexists(output / filename), "Expected fresh output")
    recipe = dict(operation=OPERATION, inventory_sha256=inventory_sha, plan_sha256=plan_sha)
    if retired or absent:
        require_retirement(root, state_sha256)
    else:
        plan = inspect_source(store, inventory_sha, vc_id, vc_sha)
        actual = digest(plan)
        require(mode == "check" or plan_sha == actual, "Reviewed plan changed")
        recipe["plan_sha256"] = actual
    version = store.identity("analyses", recipe)
    if mode == "publish":
        require(publish(store, output, plan, recipe) == version, "Archive identity changed")
    if mode == "verify":
        require(set(store.inputs) == {version} and store.inputs[version]["kind"] == "analysis"
                and "parentsSha256" in store.inputs[version], "Wrong analysis handoff")
    if mode != "check":
        plan = verify_archive(store, version, recipe, retired, absent, state_sha256)
        if state_sha256 is not None:
            require_retirement(root, state_sha256)
        require(plan["vc_id"] == vc_id and plan["vc_sha256"] == vc_sha, "VC handoff mismatch")
        rows = registration(store, "workstation", "analysis", [version])
        ids = sorted(plan["references"][k]["version_id"] for k in plan["new_checkpoints"])
        if ids:
            rows += registration(store, "workstation", "checkpoint", ids)
        vc = registration(store, "workstation", "checkpoint", [vc_id], copy=True)
        require(vc[0]["locations"] == [{"host": "workstation", "path": str(owned(store, vc_sha))}],
                "VC checkpoint did not resolve to its durable location")
        save(output / "registration.json", rows)
        save(output / "vc-registration.json", vc)
    save(output / MAP, plan)
    summary = dict(state="passed", mode=mode, job_id=os.getenv("EDEN_JOB_ID"),
                   archive_id=version, require_retired=retired, require_absent=absent, **recipe,
                   files=len(plan["sha256"]), references=len(plan["references"]),
                   symlinks=sum(r[0] == "l" for r in plan["entries"].values()),
                   comparisons=len(plan["comparisons"]), aliases=len(plan["aliases"]),
                   identical=sum(x["identical"] for x in plan["comparisons"].values()),
                   new_checkpoints=len(plan["new_checkpoints"]))
    if state_sha256 is not None:
        summary["state_sha256"] = state_sha256
    save(output / "archive-summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_input_args(parser, require_host=True)
    parser.add_argument("--mode", choices=("check", "publish", "verify"), required=True)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--inventory-sha256", required=True)
    parser.add_argument("--vc-id", required=True)
    parser.add_argument("--vc-sha256", required=True)
    parser.add_argument("--plan-sha256")
    parser.add_argument("--state-sha256", help="Pinned state of shared collection metadata after retirement")
    state = parser.add_mutually_exclusive_group()
    state.add_argument("--require-retired", action="store_true")
    state.add_argument("--require-absent", action="store_true")
    args = parser.parse_args()
    if (args.host != "workstation" or os.environ.get("CUDA_VISIBLE_DEVICES") != ""
            or os.environ.get("WANDB_MODE") != "disabled"):
        parser.error("Use CPU-only workstation validation")
    direct(args.store, True)
    store = ArtifactStore(args.store, inputs=parse_handoff(args.eden_inputs, args.host))
    fd = os.open(store.root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = archive(store, Path(os.environ["EDEN_OUTPUT_DIR"]), args.mode,
                         args.inventory_sha256, args.vc_id, args.vc_sha256,
                         args.plan_sha256, args.require_retired, args.require_absent, args.state_sha256)
        print(canonical(result))
    finally:
        os.close(fd)


if __name__ == "__main__":
    main()
