"""Preserve a reviewed legacy catalog as one private immutable analysis.

Check emits a metadata and byte pin. Publish accepts both pins. Verify consumes
an explicit registry handoff with or without the original catalog. Symlinks are
recorded as text, never followed or installed. No deletion or location writes.
"""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.archive_working_runs import direct, require, source_digest
from src.artifacts import lifecycle
from src.artifacts.inputs import add_input_args, parse_handoff, registration
from src.artifacts.store import ArtifactStore, canonical, digest, file_digest


OPERATION = "catalog_history_v1"
MAP = "catalog-plan.json"
SUMMARY = "archive-summary.json"
WORK_LOG = "working-inventory.jsonl.gz"
WORK_SUMMARY = "working-summary.json"


def save(path, data):
    with path.open("x") as stream:
        stream.write(canonical(data) + "\n")


def fields(path, info):
    kind = {stat.S_IFDIR: "d", stat.S_IFREG: "f", stat.S_IFLNK: "l"}.get(
        stat.S_IFMT(info.st_mode), "special")
    return [kind, info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns,
            info.st_mode, info.st_uid, info.st_gid, info.st_nlink,
            os.readlink(path) if kind == "l" else None]


def inventory(source, changes=None):
    """Include the root, empty directories and link text in the proof."""
    root = direct(source, True)
    entries = {".": fields(source, root)}
    if changes is not None:
        changes["."] = root.st_ctime_ns
    pending = [source]
    while pending:
        folder = pending.pop()
        direct(folder, True)
        with os.scandir(folder) as children:
            for child in children:
                path = Path(child.path)
                info = child.stat(follow_symlinks=False)
                item = fields(path, info)
                require(info.st_dev == root.st_dev and info.st_uid == os.geteuid()
                        and (item[0] == "d" or (item[0] in ("f", "l") and info.st_nlink == 1)),
                        "Unexpected mount, owner, hard link or special file")
                name = path.relative_to(source).as_posix()
                entries[name] = item
                if changes is not None:
                    changes[name] = info.st_ctime_ns
                if item[0] == "d":
                    pending.append(path)
    return entries


def portable(item, device):
    # VAST can have a different device number on each worker. Prove a single
    # mount locally and use its root as the device identity across inspections.
    require(item[1] == device, "Unexpected catalog device")
    return [item[0], "root", *item[2:]]


def pinned(entries):
    return {name: portable(item, entries["."][1]) for name, item in entries.items()}


def snapshot(source, changes):
    entries = inventory(source, changes)
    require(entries.get("locations.json", [None])[0] == "f", "Missing location history")
    checksums = {}
    for name, row in entries.items():
        if row[0] == "f":
            direct(source / name)
            checksums[name] = source_digest(source / name, row)
    require(inventory(source) == entries, "Catalog changed during inspection")
    return {"entries": pinned(entries), "sha256": checksums}


def location_history(folder, root):
    """Resolve chains for inspection only. Never use old names as output paths."""
    locations = lifecycle._compiled_locations(str(folder / "locations.json"), str(root.parent),
                                              file_digest(folder / "locations.json"))
    return {str(src): str(lifecycle._resolve_locations(src, root.parent, locations)) for src in locations}


def publish(store, output, plan, recipe):
    source = store.root / "catalog"
    device = direct(source, True).st_dev

    def populate(stage):
        records = stage / "records"
        for name, row in sorted(plan["entries"].items()):
            dest = records / name
            if row[0] == "d":
                dest.mkdir(mode=0o700)
            elif row[0] == "f":
                src = source / name
                require(portable(fields(src, direct(src)), device) == row, "Record identity changed")
                fd = os.open(src, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
                with os.fdopen(fd, "rb") as stream, dest.open("xb") as target:
                    require(portable(fields(src, os.fstat(fd)), device) == row, "Record replaced")
                    shutil.copyfileobj(stream, target, 1024 * 1024)
                require(file_digest(dest) == plan["sha256"][name], "Record changed during copy")
        save(stage / MAP, plan)
        require(pinned(inventory(source)) == plan["entries"], "Catalog changed during publication")
        return {MAP: file_digest(stage / MAP),
                **{"records/" + name: value for name, value in plan["sha256"].items()}}

    version = store.identity("analyses", recipe)
    target = store.path("analyses", version)
    if os.path.lexists(target):
        # A completed retry is checked by consume() before issuing any receipt.
        direct(target, True)
        require(os.path.lexists(target / "manifest.json"), "Incomplete archive requires review")
        return version
    # The store recognizes only complete manifests. Reserve the full ID with
    # mkdir (no replacement), keep every record private and publish last.
    target.mkdir(mode=0o700)
    identity = direct(target, True)
    require(not identity.st_mode & 0o077, "Expected a private destination")
    save(output / "publication-intent.json", dict(archive_id=version, inode=identity.st_ino))
    files = populate(target)
    manifest = dict(schema_version=1, kind="analyses", id=version,
                    label="Historical catalog records", created_at=datetime.now(timezone.utc).isoformat(),
                    recipe=recipe, parents=[], files=files)
    require(os.path.samestat(identity, direct(target, True)), "Archive directory replaced")
    install_manifest(output, target, manifest, identity)
    return version


def consume(store, version, recipe):
    folder = store.path("analyses", version)
    require(folder == store.root / "analyses" / version, "Expected a local analysis")
    require(not direct(folder, True).st_mode & 0o077, "Expected a private archive")
    actual = inventory(folder)
    require(set(row[0] for row in actual.values()) == {"d", "f"}, "Unexpected archive links")
    manifest = store.read("analyses", version, verify=False)
    plan = json.loads((folder / MAP).read_text())
    require(manifest["recipe"] == recipe and manifest["parents"] == []
            and digest(plan) == recipe["plan_sha256"]
            and digest(plan["entries"]) == recipe["inventory_sha256"], "Wrong archive proof")
    expected = {"manifest.json", MAP, "."}
    files = {MAP: file_digest(folder / MAP)}
    for name, row in plan["entries"].items():
        if row[0] != "l":
            child = (Path("records") / name).as_posix()
            expected.add(child)
            require(child in actual and actual[child][0] == row[0], "Wrong member type")
            if row[0] == "f":
                files[child] = plan["sha256"][name]
    require(expected == set(actual) and files == manifest["files"], "Archive member mismatch")
    # Registration rehashes every declared file and verifies selected lineage.
    return plan


def install_manifest(output, target, manifest, identity):
    """Publish complete bytes with link(2)'s no-overwrite guarantee on shared storage."""
    fd = os.open(target, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        require(os.path.samestat(os.fstat(fd), identity), "Destination changed before publication")
        with tempfile.TemporaryDirectory(dir=output) as temporary:
            staged = Path(temporary) / "complete.json"
            save(staged, manifest)
            check = direct(staged)
            require(check.st_dev == identity.st_dev and check.st_nlink == 1, "Invalid manifest stage")
            os.link(staged, "manifest.json", dst_dir_fd=fd, follow_symlinks=False)
        # Account for delayed attribute visibility on network filesystems.
        for attempt in range(30):
            info = os.stat("manifest.json", dir_fd=fd, follow_symlinks=False)
            require(os.path.samestat(info, check), "Manifest replaced during publication")
            if info.st_nlink == 1:
                return
            time.sleep(0.1)
        raise ValueError("Staged manifest still has another link")
    finally:
        os.close(fd)


def probe_publication(output):
    with tempfile.TemporaryDirectory(dir=output) as temporary:
        target = Path(temporary) / "trial"
        target.mkdir(mode=0o700)
        record = target / "records"
        record.mkdir(mode=0o700)
        save(record / "sample.json", {})
        manifest = dict(files={"records/sample.json": file_digest(record / "sample.json")})
        identity = direct(target, True)
        require(not identity.st_mode & 0o077, "Publication probe not private")
        install_manifest(output, target, manifest, identity)
        try:
            install_manifest(output, target, {}, identity)
        except FileExistsError:
            pass
        else:
            raise ValueError("Could replace an existing manifest")
        require(direct(target / "manifest.json").st_nlink == 1
                and json.loads((target / "manifest.json").read_text()) == manifest, "Publication probe failed")


def checkpoint_index(store):
    """Only consider a payload declared by a validated local checkpoint manifest."""
    matches = defaultdict(list)
    for folder in sorted((store.root / "checkpoints").glob("?" * 64)):
        direct(folder, True)
        direct(folder / "manifest.json")
        version = folder.name
        manifest = store.read("checkpoints", version, verify=False)
        checksum = manifest["recipe"]["checkpoint_sha256"]
        payload = store.checkpoint_path(version, verify=False, resolve_location=lambda p: Path(p))
        require(payload.is_relative_to(store.root / "checkpoints"), "Nonlocal checkpoint")
        info = direct(payload)
        matches[info.st_size].append((checksum, version, payload, fields(payload, info)))
    return matches


def inspect_working(store, output, locations):
    """Separate, advisory report. No working state enters the archive identity.

    Walk once without following symlinks. Sort before assigning shared blocks.
    Large mutable caches are counted but not read. Compare model bytes only
    when a published checkpoint of the same size exists. A match does not
    prove an old resume name, package, job or a lock is safe to retire.
    """
    root = store.root / ".working"
    device = direct(root, True).st_dev
    aliases = {v for v in locations.values() if Path(v).is_relative_to(root)}
    groups = defaultdict(Counter)
    seen, verified = set(), set()
    receipts = {}
    published = checkpoint_index(store)
    checksum = hashlib.sha256()
    coverage = Counter()
    defects = Counter()

    def details(path, name, row, stats):
        result = {}
        if str(path) in aliases:
            result["legacy_target"] = True
            stats["legacy_targets"] += 1
        if row[0] != "f":
            return result
        if name.startswith("cache/uv/"):
            stats["cache_not_read"] += 1
            return result
        if path.name == "checkpoint_artifacts.json":
            stats["trainer_receipts"] += 1
            if row[3] <= 1024 * 1024:
                receipts[path] = row
        if path.name in {"last.pt", "latest.pt", "best.pt"}:
            stats[path.name] += 1
        if path.suffix in {".pt", ".ckpt"}:
            stats["weights"] += 1
            stats["weight_bytes"] += row[3]
            if published.get(row[3]):
                value = result["sha256"] = source_digest(path, row)
                for expected, version, payload, info in published[row[3]]:
                    if value != expected:
                        continue
                    if payload not in verified:
                        require(fields(payload, direct(payload)) == info
                                and source_digest(payload, info) == value, "Stale published weight")
                        verified.add(payload)
                    linked = row[1:3] == info[1:3]
                    result["same_bytes"] = dict(version_id=version,
                                                 path=payload.relative_to(store.root).as_posix(),
                                                 same_inode=linked)
                    stats["shared_weights" if linked else "matching_weights"] += 1
                    if not linked and row[8] == 1:
                        stats["independent_match_bytes"] += row[3]
                    break
        elif path.suffix in {".json", ".yaml", ".yml", ".toml", ".tsv", ".csv", ".sh", ".py"}:
            if row[3] <= 1024 * 1024:
                fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
                with os.fdopen(fd, "rb") as src:
                    require(fields(path, os.fstat(fd)) == row, "Metadata changed")
                    data = src.read(1024 * 1024 + 1)
                if b"catalog/" in data or b"catalog\\" in data:
                    result["catalog_reference"] = True
                    stats["catalog_references"] += 1
                if b"resume" in data and b".pt" in data:
                    result["resume_candidate"] = True
                    stats["resume_candidates"] += 1
                stats["text_checked"] += 1
            else:
                stats["large_text_not_read"] += 1
        return result

    def visit(path, stream):
        name = path.relative_to(root).as_posix()
        stats = groups[name.split("/")[0]]
        try:
            info = path.lstat()
            row = fields(path, info)
            stats[row[0]] += 1
            key = (row[1], row[2])
            if row[0] == "d" or row[8] == 1 or key not in seen:
                stats["allocated_bytes"] += info.st_blocks * 512
                if row[0] != "d" and row[8] > 1:
                    seen.add(key)
            if row[0] == "f":
                stats["logical_bytes"] += row[3]
            extra = {}
            safe = row[1] == device and row[6] == os.geteuid() and row[0] != "special"
            if safe and row[0] == "d":
                direct(path, True)
                with os.scandir(path) as entries:
                    names = sorted(entry.name for entry in entries)
                for child in names:
                    visit(path / child, stream)
            elif safe:
                if row[0] == "f" and not name.startswith("cache/uv/"):
                    direct(path)
                extra = details(path, name, row, stats)
            if not safe or fields(path, path.lstat()) != row:
                defects[name.split("/")[0]] += 1
                extra["unresolved"] = True
            line = canonical([name, row, info.st_blocks, extra]) + "\n"
        except (FileNotFoundError, PermissionError, NotADirectoryError):
            defects[name.split("/")[0]] += 1
            line = canonical([name, None, None, {"unresolved": True}]) + "\n"
        checksum.update(line.encode())
        stream.write(line.encode())

    with (output / WORK_LOG).open("xb") as target:
        with gzip.GzipFile(fileobj=target, mode="wb", compresslevel=2, mtime=0) as stream:
            visit(root, stream)
    for src, dest in locations.items():
        if src.endswith(".pt"):
            if Path(src).is_relative_to(root / "pretraining"):
                receipt = Path(src).parent / "checkpoint_artifacts.json"
                match = re.fullmatch(r"epoch_(\d+)\.pt", Path(src).name)
                if not match or receipt not in receipts:
                    coverage["missing_receipt"] += 1
                elif fields(receipt, direct(receipt)) != receipts[receipt]:
                    coverage["changed_receipt"] += 1
                elif lifecycle.epoch_payload(store.root, receipt, int(match[1])) == Path(dest):
                    coverage["receipt_present"] += 1
                else:
                    coverage["mismatch"] += 1
            elif Path(dest).is_relative_to(root / "legacy-resume"):
                coverage["legacy_resume"] += 1
            else:
                coverage["payload"] += 1
    save(output / WORK_SUMMARY, dict(categories=groups, unstable_or_skipped=defects,
                                    mapped_checkpoints=coverage, inventory_sha256=checksum.hexdigest(),
                                    gzip_sha256=file_digest(output / WORK_LOG)))


def held_path(root, version):
    require(re.fullmatch("[a-f0-9]{64}", version), "Invalid archive ID")
    wrapper = root / (".catalog-" + version + ".held")
    info = direct(wrapper, True)
    require(info.st_dev == root.stat().st_dev and not info.st_mode & 0o077,
            "Unexpected held wrapper")
    items = list(wrapper.iterdir())
    require(len(items) == 1 and re.fullmatch("[0-9a-f]{32}", items[0].name),
            "Expected a single held catalog")
    direct(items[0], True)
    return items[0]


@contextmanager
def locked(folder, operation):
    expected = direct(folder, True)
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, operation | fcntl.LOCK_NB)
        require(os.path.samestat(os.fstat(fd), expected), "Lock target changed")
        yield
        require(os.path.samestat(direct(folder, True), expected), "Lock target changed")
    finally:
        os.close(fd)


def archive(store, output, host, mode, inventory_sha=None, plan_sha=None, retired=False,
            working=False, lookup=None, held=False):
    require(mode in {"check", "publish", "verify"} and host in {"betty", "workstation"},
            "Invalid archive request")
    require((mode == "verify") == bool(store.inputs) and (not working or mode == "check")
            and (not held or retired) and (not (retired or lookup) or mode == "verify"), "Unexpected arguments for mode")
    root = store.root
    source = root / "catalog"
    require(root.name == "artifacts" and not lifecycle.protected_source(root), "Expected store root")
    require(direct(output, True).st_dev == direct(root, True).st_dev
            and not output.is_relative_to(root) and not root.is_relative_to(output)
            and not lifecycle.protected_source(output), "Expected independent, local Job output")
    direct(root / "analyses", True)
    for name in (MAP, SUMMARY, WORK_SUMMARY, WORK_LOG, "lookup.json", "registration.json",
                 "publication-intent.json"):
        require(not os.path.lexists(output / name), "Use fresh Job output")
    if not retired:
        require(direct(source, True).st_dev == root.stat().st_dev, "Unexpected catalog mount")
    if mode == "check":
        require(inventory_sha is None and plan_sha is None, "Check computes both pins")
        probe_publication(output)
    else:
        require(all(isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value)
                    for value in (inventory_sha, plan_sha)), "Both reviewed pins are required")
    changes = {}
    if retired:
        require(not os.path.lexists(source), "Original catalog still present")
    else:
        plan = snapshot(source, changes)
        actual = digest(plan["entries"]), digest(plan)
        if mode == "check":
            inventory_sha, plan_sha = actual
        else:
            require(actual == (inventory_sha, plan_sha), "Unreviewed catalog change")
    recipe = dict(operation=OPERATION, inventory_sha256=inventory_sha, plan_sha256=plan_sha)
    version = store.identity("analyses", recipe)
    if mode == "verify":
        require(set(store.inputs) == {version} and store.inputs[version]["kind"] == "analysis"
                and "parentsSha256" in store.inputs[version], "Wrong archive handoff")
    if held:
        sibling = held_path(root, version)
        require(direct(sibling, True).st_dev == root.stat().st_dev, "Unexpected held mount")
        held_plan = snapshot(sibling, changes)
        require(digest(held_plan) == plan_sha and digest(held_plan["entries"]) == inventory_sha,
                "Held catalog differs from reviewed source")
    if mode == "publish":
        require(publish(store, output, plan, recipe) == version, "Wrong archive identity")
    folder = source
    if mode != "check":
        plan = consume(store, version, recipe)
        rows = registration(store, host, "analysis", [version])
        folder = store.path("analyses", version) / "records"
    locations = location_history(folder, root)
    if working:
        inspect_working(store, output, locations)
    if lookup:
        # Evidence only, explicitly selected via a verified historical version.
        old = Path(lookup)
        require(old.is_absolute() and ".." not in old.parts
                and any(str(p) in locations for p in (old, *old.parents)), "Unknown historical path")
        original = lifecycle._compiled_locations(str(folder / "locations.json"), str(root.parent),
                                                 file_digest(folder / "locations.json"))
        target = lifecycle._resolve_locations(old, root.parent, original)
        if target.is_relative_to(source):
            target = folder / target.relative_to(source)
        save(output / "lookup.json", dict(archive_id=version, old=str(old), resolved=str(target)))
    if retired:
        require(not os.path.lexists(source), "Catalog returned during verification")
    if held:
        require(held_path(root, version) == sibling, "Held directory changed")
    if changes:
        after = {}
        require(pinned(inventory(sibling if held else source, after)) == plan["entries"]
                and changes == after, "Catalog changed during verification")
    if mode != "check":
        save(output / "registration.json", rows)
    save(output / MAP, plan)
    entries = plan["entries"].values()
    summary = dict(state="passed", mode=mode, job_id=os.getenv("EDEN_JOB_ID"),
                   archive_id=version, require_retired=retired, inspect_held=held,
                   source_ctime_sha256=digest(changes) if changes else None, **recipe,
                   files=len(plan["sha256"]), bytes=sum(r[3] for r in entries if r[0] == "f"),
                   directories=sum(r[0] == "d" for r in entries), links=sum(r[0] == "l" for r in entries),
                   historical_locations=len(locations))
    save(output / SUMMARY, summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_input_args(parser, require_host=True)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--mode", required=True, choices=("check", "publish", "verify"))
    parser.add_argument("--inventory-sha256")
    parser.add_argument("--plan-sha256")
    parser.add_argument("--require-retired", action="store_true")
    parser.add_argument("--inspect-held", action="store_true", help="Rehash the exact held catalog")
    parser.add_argument("--inspect-working", action="store_true", help="Check only, independent report")
    parser.add_argument("--lookup-path", help="Verify only, report a historical mapping without following it")
    args = parser.parse_args()
    if os.getenv("CUDA_VISIBLE_DEVICES") != "" or os.getenv("WANDB_MODE") != "disabled":
        parser.error("Use a CPU-only validation Job")
    os.umask(0o077)
    direct(args.store, True)
    store = ArtifactStore(args.store, inputs=parse_handoff(args.eden_inputs, args.host))
    # A read-only catalog check can run beside a permanent inventory.
    target = store.root / "catalog" if args.mode == "check" else store.root
    operation = fcntl.LOCK_SH if args.mode == "check" else fcntl.LOCK_EX

    def run():
        result = archive(store, Path(os.environ["EDEN_OUTPUT_DIR"]), args.host, args.mode,
                         args.inventory_sha256, args.plan_sha256, args.require_retired,
                         args.inspect_working, args.lookup_path, args.inspect_held)
        print(canonical(result))

    with locked(target, operation):
        if args.inspect_held:
            if args.mode != "verify" or not args.require_retired or len(store.inputs) != 1:
                parser.error("--inspect-held needs retired verification and a single handoff")
            with locked(held_path(store.root, next(iter(store.inputs))), fcntl.LOCK_EX):
                run()
        else:
            run()


if __name__ == "__main__":
    main()
