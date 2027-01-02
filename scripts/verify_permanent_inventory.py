"""Verify permanent NuCLR versions without a catalog, unpickling or store writes.

The pin is digest(sorted([singular kind, version ID, manifest file SHA256] ...)).
A fresh Eden output directory receives one JSON line per attempted version and
a final inventory.json summary. Only mode verify reads all declared content.
Use --only-id for targeted retries against exactly the same inventory. Recheck
compares file identities to a previously completed verification, never as a
substitute for the original hash pass. To compare different workers on a
shared mount, supply both its reviewed baseline device and store inode.
All files must remain on one local device. Only the device field is mapped.
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.artifacts.inputs import HOSTS, KINDS
from src.artifacts.store import canonical, digest


HEX = re.compile("[0-9a-f]{64}")
MAX_MANIFEST = 8 << 20
MAX_LINE = 256 << 10
MAX_IDS = 10000
MAX_RECEIPT = 32 << 20
DIRECT = os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "Duplicate JSON keys")
    return result


def identity(s):
    return (s.st_dev, s.st_ino, s.st_mode, s.st_uid, s.st_gid, s.st_nlink,
            s.st_size, s.st_mtime_ns, s.st_ctime_ns)


@contextmanager
def directory(path, parent=None):
    fd = os.open(path, DIRECT, dir_fd=parent)
    try:
        if parent is not None:
            require(os.fstat(fd).st_dev == os.fstat(parent).st_dev, "Unexpected nested mount")
        yield fd
    finally:
        os.close(fd)


def regular(parent, name, *, expected=None, limit=None, verify=False):
    """Open direct children only. Never traverse a symlink or block on a pipe."""
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(name, flags, dir_fd=parent), "rb") as stream:
        before = os.fstat(stream.fileno())
        require(stat.S_ISREG(before.st_mode) and before.st_dev == os.fstat(parent).st_dev,
                "Nonregular or cross-device file")
        data = None
        if limit is not None:
            require(0 < before.st_size <= limit, "Metadata file outside size bounds")
            data = stream.read(limit + 1)
            require(len(data) == before.st_size, "Short or changed metadata")
            actual = hashlib.sha256(data).hexdigest()
        elif verify:
            h = hashlib.sha256()
            while chunk := stream.read(min(before.st_size + 1, 4 << 20)):
                h.update(chunk)
            actual = h.hexdigest()
        if expected is not None and (verify or limit is not None):
            require(actual == expected, f"SHA256 mismatch for {name}")
        require(identity(before) == identity(os.fstat(stream.fileno())), "Changed during read")
    return identity(before), data


def index(root):
    versions = {}
    for kind, plural in KINDS.items():
        with directory(plural, root) as base:
            for version in os.listdir(base):
                if ((kind == "checkpoint" and version == "payloads")
                        or (kind == "analysis" and re.fullmatch(r"\.([0-9a-f]{64}\.lock|partial-[\w-]+)", version))):
                    with directory(version, base):
                        continue
                require(HEX.fullmatch(version) and version not in versions, "Unexpected or duplicate version")
                with directory(version, base) as folder:
                    _, raw = regular(folder, "manifest.json", limit=MAX_MANIFEST)
                versions[version] = (kind, hashlib.sha256(raw).hexdigest())
                require(len(versions) <= MAX_IDS, "Inventory too large")
    require(versions, "No published versions")
    return versions


def pin(versions):
    return digest(sorted([kind, version, sha] for version, (kind, sha) in versions.items()))


def validate(manifest, version, kind, versions):
    plural = KINDS[kind]
    require(manifest["id"] == version and manifest["kind"] == plural
            and type(manifest["schema_version"]) is int and manifest["schema_version"] == 1
            and digest({k: manifest[k] for k in ("kind", "schema_version", "recipe")}) == version,
            "Invalid manifest identity")
    parents = manifest["parents"]
    require(isinstance(parents, list), "Invalid lineage")
    for parent in parents:
        pid = parent["id"]
        require(pid != version and pid in versions and KINDS[versions[pid][0]] == parent["kind"],
                "Missing or inconsistent parent")
    files = manifest["files"]
    require(isinstance(files, dict) and 0 < len(files) <= 100000 and "manifest.json" not in files,
            "Invalid declared file table")
    for name, sha in files.items():
        require(not re.search(r"[\x00-\x1f\x7f\\]", name) and len(name.split("/")) <= 48
                and not {"", ".", ".."}.intersection(name.split("/")) and HEX.fullmatch(sha),
                "Unsafe path or invalid file digest")


def payloads(folder, manifest, verify):
    files = manifest["files"]
    folders = {name[:i] for name in files for i, char in enumerate(name) if char == "/"}
    # Archived historical trees preserve empty directories but never install
    # links. Admit only the precise extra directories named by the pinned plan.
    if manifest["kind"] == "analyses" and manifest["recipe"].get("operation") == "catalog_history_v1":
        _, raw = regular(folder, "catalog-plan.json", expected=files["catalog-plan.json"], limit=MAX_MANIFEST)
        plan = json.loads(raw, object_pairs_hook=unique)
        require(digest(plan) == manifest["recipe"]["plan_sha256"]
                and digest(plan["entries"]) == manifest["recipe"]["inventory_sha256"], "Catalog plan mismatch")
        for name, row in plan["entries"].items():
            if row[0] == "d":
                require(name == "." or not {"", ".", ".."}.intersection(name.split("/")),
                        "Invalid archive directory")
                folders.add("records" if name == "." else "records/" + name)
    states = {}
    reference = None

    def visit(fd, prefix):
        nonlocal reference
        before = identity(os.fstat(fd))
        for name in os.listdir(fd):
            key = prefix + name
            if key == "manifest.json":
                continue
            if key in files:
                limit = 1 << 20 if key == "reference.json" and manifest["kind"] == "checkpoints" else None
                states[key], raw = regular(fd, name, expected=files[key], limit=limit, verify=verify)
                if limit:
                    reference = json.loads(raw, object_pairs_hook=unique)
            else:
                require(key in folders, f"Undeclared entry {key}")
                folders.remove(key)
                with directory(name, fd) as child:
                    visit(child, key + "/")
        require(identity(os.fstat(fd)) == before, "Folder changed during verification")

    visit(folder, "")
    require(not folders and states.keys() == files.keys(), "Missing declared file or directory")
    return states, reference


def checkpoint(base, folder, manifest, reference, states, verify):
    """Only owned weights. An old absolute reference is historical metadata."""
    sha = manifest["recipe"]["checkpoint_sha256"]
    require(reference and HEX.fullmatch(sha), "Missing checkpoint metadata")
    if reference.get("relative"):
        name = reference["path"]
        require(reference["relative"] is True and name == "checkpoint.pt"
                and manifest["files"].get(name) == sha, "Invalid owned checkpoint")
        path = folder / name
        state = states[name]
    else:
        path = folder.parent / "payloads" / sha / "checkpoint.pt"
        with directory("payloads", base) as shared, directory(sha, shared) as owned:
            require(os.listdir(owned) == ["checkpoint.pt"], "Unexpected shared payload contents")
            state, _ = regular(owned, "checkpoint.pt", expected=sha, verify=verify)
    require(type(reference["size"]) is int and reference["size"] == state[6] > 0,
            "Checkpoint size mismatch")
    return path, state


def metadata(kind, manifest, raw_hash, total, weight):
    facts = dict(kind=kind, project="nuclr-scaling", manifestSha256=raw_hash,
                 filesSha256=digest(manifest["files"]), parents=manifest["parents"],
                 manifestSchemaVersion=1, label=manifest["label"], createdAt=manifest["created_at"],
                 declaredFileCount=len(manifest["files"]), declaredBytes=total)
    if kind == "checkpoint":
        facts.update(checkpointSha256=manifest["recipe"]["checkpoint_sha256"], checkpointBytes=weight[6])
        training = manifest["recipe"].get("training") or {}
        for key, value in (("runId", training.get("run_id")), ("family", training.get("family")),
                           ("checkpointRole", training.get("checkpoint_role"))):
            if isinstance(value, str) and value and len(value) <= 160 and "/" not in value and "\\" not in value:
                facts[key] = value
        for key, value in (("epoch", training.get("completed_epochs", training.get("epoch"))),
                           ("step", training.get("train_step")),
                           ("seed", (training.get("config") or {}).get("seed"))):
            if type(value) is int and value >= 0:
                facts[key] = value
    return facts


def bound_state(manifest, files, weight, device):
    def bind(row):
        return (device, *row[1:])
    return digest([bind(manifest), {k: bind(v) for k, v in files.items()}, bind(weight) if weight else None])


def inspect_version(fd, root, host, versions, version, verify, device):
    kind, sha = versions[version]
    plural = KINDS[kind]
    path = root / plural / version
    with directory(plural, fd) as base, directory(version, base) as folder:
        state, raw = regular(folder, "manifest.json", expected=sha, limit=MAX_MANIFEST)
        manifest = json.loads(raw, object_pairs_hook=unique)
        validate(manifest, version, kind, versions)
        states, reference = payloads(folder, manifest, verify)
        weight = None
        extra = 0
        if kind == "checkpoint":
            path, weight = checkpoint(base, path, manifest, reference, states, verify)
            if not reference.get("relative"):
                extra = weight[6]
        require(identity(os.stat("manifest.json", dir_fd=folder, follow_symlinks=False)) == state
                and identity(os.fstat(folder)) == identity(os.stat(version, dir_fd=base, follow_symlinks=False)),
                "Version changed")
    total = sum(s[6] for s in states.values())
    return dict(versionId=version, stateSha256=bound_state(state, states, weight, device),
                metadata=metadata(kind, manifest, sha, total, weight), bytes=total + extra,
                locations=[dict(host=host, path=str(path))])


def run(root, output, host, job, inventory_sha, workers, only=(), expected_state=None, absent=False,
        baseline_device=None, root_inode=None):
    for path in (root, output):
        require(path.is_absolute() and path.resolve(strict=True) == path and path.is_dir(),
                "Require direct absolute directories")
    require(not root.is_relative_to(output) and not output.is_relative_to(root), "Separate output required")
    require(host in HOSTS and HEX.fullmatch(inventory_sha) and 1 <= workers <= 16, "Invalid inventory options")
    require(not only or (len(set(only)) == len(only) <= 256 and expected_state is None),
            "Invalid retry selection")
    verify = expected_state is None
    require(verify or HEX.fullmatch(expected_state), "Invalid verified state")
    path = output / "inventory.jsonl"
    final = output / "inventory.json"
    require(not os.path.lexists(final), "Existing inventory summary")
    with directory(root) as fd:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not absent or not os.path.lexists(root / "catalog"), "Catalog still present")
        original = os.fstat(fd)
        device = original.st_dev
        if baseline_device is not None or root_inode is not None:
            require(type(baseline_device) is int and baseline_device > 0 and original.st_ino == root_inode,
                    "Both a reviewed device and matching root inode are required")
            require(not verify or only, "Do not normalize the initial verification")
            device = baseline_device
        versions = index(fd)
        require(pin(versions) == inventory_sha and set(only) <= versions.keys(), "Inventory pin mismatch")
        selected = sorted(only or versions)
        mode = "verify" if verify else "recheck"
        header = dict(schema=1, job=job, mode=mode, host=host, root=str(root),
                      inventorySha256=inventory_sha, total=len(versions), selected=len(selected),
                      requireAbsent=absent, observedDevice=original.st_dev,
                      stateDevice=device, rootInode=original.st_ino)
        states, rejected, counts = {}, [], Counter()
        h = hashlib.sha256()
        size = 0
        with path.open("xb") as stream:
            def write(row):
                nonlocal size
                line = (canonical(row) + "\n").encode()
                require(len(line) <= MAX_LINE and size + len(line) <= MAX_RECEIPT, "Receipt too large")
                stream.write(line)
                stream.flush()
                h.update(line)
                size += len(line)

            write(header)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                tasks = {pool.submit(inspect_version, fd, root, host, versions, v, verify, device): v
                         for v in selected}
                for n, task in enumerate(as_completed(tasks), 1):
                    version = tasks[task]
                    try:
                        result = task.result()
                    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
                        rejected.append(version)
                        write(dict(versionId=version, error=type(exc).__name__, reason=str(exc)[:256]))
                    else:
                        write(result)
                        states[version] = result["stateSha256"]
                        counts["bytes"] += result["bytes"]
                        counts["files"] += result["metadata"]["declaredFileCount"]
                        counts[result["metadata"]["kind"]] += 1
                    if n % 50 == 0:
                        print(f"Checked {n}/{len(selected)} versions, {len(rejected)} rejected", flush=True)
            os.fsync(stream.fileno())
        require(versions == index(fd) and os.path.samestat(root.lstat(), os.fstat(fd)), "Inventory changed")
        require(not absent or not os.path.lexists(root / "catalog"), "Catalog reappeared")
        state = digest(states)
        passed = not rejected and (verify or state == expected_state)
        report = dict(**header, status="passed" if passed else "rejected", counts=dict(counts),
                      rejected=sorted(rejected), stateSha256=state, receiptSha256=h.hexdigest(), receiptBytes=size)
        with final.open("x") as stream:
            stream.write(canonical(report) + "\n")
        print(canonical(dict(report, rejected=len(rejected))), flush=True)
        require(passed, "Rejected versions or differing verified file state")
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", required=True, type=Path)
    parser.add_argument("--host", required=True, choices=HOSTS)
    parser.add_argument("--mode", required=True, choices=("verify", "recheck"))
    parser.add_argument("--inventory-sha256", required=True)
    parser.add_argument("--state-sha256")
    parser.add_argument("--baseline-device", type=int)
    parser.add_argument("--root-inode", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--only-id", action="append", default=[])
    parser.add_argument("--require-absent", action="store_true")
    args = parser.parse_args()
    if (os.environ.get("CUDA_VISIBLE_DEVICES") != "" or os.environ.get("WANDB_MODE") != "disabled"
            or args.workers > int(os.environ.get("OMP_NUM_THREADS", "1"))
            or not re.fullmatch("[0-9a-f]{32}", os.environ.get("EDEN_JOB_ID", ""))):
        parser.error("Use an Eden CPU job with tracking disabled and the requested worker capacity")
    if (args.mode == "recheck") != (args.state_sha256 is not None):
        parser.error("Supply --state-sha256 for recheck only")
    run(args.store, Path(os.environ["EDEN_OUTPUT_DIR"]), args.host, os.environ["EDEN_JOB_ID"],
        args.inventory_sha256, args.workers, args.only_id, args.state_sha256, args.require_absent,
        args.baseline_device, args.root_inode)


if __name__ == "__main__":
    main()
