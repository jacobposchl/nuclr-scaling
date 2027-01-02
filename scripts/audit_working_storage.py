"""Audit .working against pinned, local NuCLR versions without changing either tree.

A hard link proves shared storage, not recoverable bytes. Published payload
hashes come from pinned manifests. Compare the returned state digest to an
independent permanent verification before relying on those declarations.
A matching copy does not establish permission to remove a path or resume
state. Bind active paths separately with --protect. No retirement operations.
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import verify_permanent_inventory as permanent
from src.artifacts.store import canonical, digest


HEX = permanent.HEX
require = permanent.require
identity = permanent.identity
directory = permanent.directory
SHARDS = {"embeddings.h5", "layer_means.npz", "units.json", "windows.json"}
WEIGHTS = (".pt", ".ckpt", ".pth")
LIMIT = 2_000_000
REPORT = "working-summary.json"
DETAIL = "working-evidence.jsonl.gz"
WEIGHT_REPORT = "working-weights.json"


def components(path):
    parts = path.split("/")
    require(len(parts) <= 60 and not {"", ".", ".."}.intersection(parts)
            and "\0" not in path, "Expected direct relative paths")
    return parts


@contextmanager
def descend(base, parts):
    """Open one component at a time under the store, without resolving links."""
    fd = os.dup(base)
    try:
        device = os.fstat(fd).st_dev
        for part in parts:
            child = os.open(part, permanent.DIRECT, dir_fd=fd)
            os.close(fd)
            fd = child
            require(os.fstat(fd).st_dev == device, "Nested mount")
        yield fd
    finally:
        os.close(fd)


def state(s, device):
    """A portable local identity. Compare the device here, not across nodes."""
    require(s.st_dev == device, "Unexpected device")
    return identity(s)[1:]


def scan_working(fd, pool):
    """Split broad subtrees, including independent extraction requests, among workers."""
    root = os.fstat(fd)
    owner = os.geteuid()
    require(root.st_uid == owner, "Unexpected working root owner")
    rows = {".": (state(root, root.st_dev), root.st_blocks, None)}
    pending = []
    unstable = set()

    def visit(folder, prefix, found, split):
        before = identity(os.fstat(folder))
        with os.scandir(folder) as entries:
            for entry in entries:
                path = prefix + entry.name
                info = entry.stat(follow_symlinks=False)
                row = state(info, root.st_dev)
                target = os.readlink(entry.name, dir_fd=folder) if stat.S_ISLNK(info.st_mode) else None
                found[path] = (row, info.st_blocks, target)
                require(len(found) <= LIMIT, "Working inventory limit exceeded")
                if info.st_uid != owner:
                    unstable.add(path.split("/")[0])
                elif stat.S_ISDIR(info.st_mode):
                    if split and path.count("/") == 2:
                        pending.append(pool.submit(subtree, path, row))
                    else:
                        with directory(entry.name, folder) as child:
                            require(state(os.fstat(child), root.st_dev) == row, "Directory replaced")
                            visit(child, path + "/", found, split)
        require(identity(os.fstat(folder)) == before, "Working directory changed while scanning")

    def subtree(path, row):
        found = {}
        with descend(fd, components(path)) as folder:
            require(state(os.fstat(folder), root.st_dev) == row, "Working subtree changed")
            visit(folder, path + "/", found, False)
        return found

    visit(fd, "", rows, True)
    for task in pending:
        group = task.result()
        require(len(rows) + len(group) <= LIMIT, "Working inventory limit exceeded")
        rows.update(group)
    require(os.path.samestat(root, os.fstat(fd)), "Working root replaced")
    return rows, unstable


def manifest_files(folder, files, device):
    """One non-following stat per declaration, one open per containing directory."""
    tree = {}
    for relative in files:
        node = tree
        *parts, name = components(relative)
        for part in parts:
            node = node.setdefault(part, {})
        require(name not in node, "Conflicting manifest names")
        node[name] = relative
    records = {}

    def visit(fd, node):
        for name, entry in node.items():
            if isinstance(entry, dict):
                with directory(name, fd) as child:
                    visit(child, entry)
            else:
                info = os.stat(name, dir_fd=fd, follow_symlinks=False)
                require(stat.S_ISREG(info.st_mode) and info.st_dev == device, "Invalid declared file")
                records[entry] = identity(info)

    visit(folder, tree)
    return records


def inspect_version(fd, root, versions, version, device, candidates, sizes):
    """Match the permanent verifier's state format; read manifests and references only."""
    kind, raw_sha = versions[version]
    plural = permanent.KINDS[kind]
    base_path = root / plural / version
    anchors = []
    with directory(plural, fd) as group, directory(version, group) as folder:
        original = identity(os.fstat(folder))
        manifest_state, raw = permanent.regular(folder, "manifest.json", expected=raw_sha,
                                                limit=permanent.MAX_MANIFEST)
        manifest = json.loads(raw, object_pairs_hook=permanent.unique)
        permanent.validate(manifest, version, kind, versions)
        states = manifest_files(folder, manifest["files"], original[0])
        weight = None
        if kind == "checkpoint":
            _, raw = permanent.regular(folder, "reference.json",
                                       expected=manifest["files"]["reference.json"], limit=1 << 20)
            ref = json.loads(raw, object_pairs_hook=permanent.unique)
            path, weight = permanent.checkpoint(group, base_path, manifest, ref, states, False)
            name = path.relative_to(root).as_posix()
            anchors.append((name, version, manifest["recipe"]["checkpoint_sha256"], weight[1:]))
        for relative, info in states.items():
            if info[1] in candidates or (relative.rsplit("/", 1)[-1], info[6]) in sizes:
                path = f"{plural}/{version}/{relative}"
                anchors.append((path, version, manifest["files"][relative], info[1:]))
        require(identity(os.stat("manifest.json", dir_fd=folder, follow_symlinks=False)) == manifest_state
                and identity(os.fstat(folder)) == original
                and original == identity(os.stat(version, dir_fd=group, follow_symlinks=False)),
                "Permanent version changed")
    return permanent.bound_state(manifest_state, states, weight, device), anchors


def published(fd, root, versions, device, pool, rows):
    candidates = set()
    sizes = set()
    for path, (row, _, _) in rows.items():
        if not stat.S_ISREG(row[1]):
            continue
        if row[4] > 1:
            candidates.add(row[0])
        elif path.startswith("extraction/") and path.rsplit("/", 1)[-1] in SHARDS:
            sizes.add((path.rsplit("/", 1)[-1], row[5]))
    tasks = {version: pool.submit(inspect_version, fd, root, versions, version, device,
                                  candidates, sizes) for version in sorted(versions)}
    states = {}
    links = defaultdict(dict)
    similar = defaultdict(list)
    for version, task in tasks.items():
        states[version], entries = task.result()
        for path, owner, checksum, row in entries:
            if row[0] in candidates:
                seen = links[row[0]]
                if path in seen:
                    require(seen[path][2:] == (checksum, row), "Inconsistent shared payload evidence")
                    continue
                seen[path] = (path, owner, checksum, row)
            name = path.rsplit("/", 1)[-1]
            if name in SHARDS or (path.startswith("checkpoints/") and name == "checkpoint.pt"):
                category = "weight" if name == "checkpoint.pt" else name
                similar[category, row[5]].append((path, owner, checksum, row))
    return states, links, similar


def content_digest(base, path, expected):
    *parts, name = components(path)
    with descend(base, parts) as parent:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        with os.fdopen(fd, "rb") as stream:
            device = os.fstat(parent).st_dev
            require(state(os.fstat(fd), device) == expected, "Changed comparison file")
            checksum = hashlib.sha256()
            for chunk in iter(lambda: stream.read(4 << 20), b""):
                checksum.update(chunk)
            require(state(os.fstat(fd), device) == expected, "Content changed during comparison")
            return checksum.hexdigest()


def protected(name, prefixes):
    return any(name == p or name.startswith(p + "/") for p in prefixes)


def compare(fd, working, rows, links, similar, prefixes, pool, budget):
    """No content reads for shared inodes. Hash independent candidates on both sides."""
    tasks, results = {}, {}
    order = ("legacy-resume/", "extraction/", "pretraining/", "packages/")

    def priority(name):
        return next((i for i, k in enumerate(order) if name.startswith(k)), len(order))

    def match(name, info, options):
        sha = content_digest(working, name, info)
        for anchor in options:
            if anchor[2] == sha:
                require(content_digest(fd, anchor[0], anchor[3]) == sha, "Changed permanent copy")
                return ("same_bytes", anchor, sha)
        return ("no_match", None, sha)

    for path in sorted(rows, key=lambda p: (priority(p), p)):
        row = rows[path][0]
        if not stat.S_ISREG(row[1]) or row[2] != os.geteuid() or protected(path, prefixes):
            continue
        if row[0] in links:
            group = sorted(links[row[0]].values())
            anchor = group[0]
            require(all(item[3] == row and item[2] == anchor[2] for item in group),
                    "Shared file state or declared content differs")
            results[path] = ("same_inode", anchor, anchor[2])
            continue
        name = path.rsplit("/", 1)[-1]
        weight = name.endswith(WEIGHTS)
        if not weight and not (name in SHARDS and path.startswith("extraction/")):
            continue
        options = similar.get(("weight" if weight else name, row[5]), ())
        if not options and not (weight and path.startswith("legacy-resume/")):
            continue
        if row[4] > 1:
            results[path] = ("unresolved_links", None, None)
        elif row[5] > budget:
            results[path] = ("deferred", None, None)
        else:
            budget -= row[5]
            tasks[path] = pool.submit(match, path, row, options)
    results.update((key, task.result()) for key, task in tasks.items())
    return results


def evidence(rows, links, matches, prefixes):
    """Each group needs a permanent anchor and a complete inode account."""
    counts = Counter(row[0] for row, _, _ in rows.values() if stat.S_ISREG(row[1]))
    seen = set()
    excluded = {r[0] for path, (r, _, _) in rows.items()
                if stat.S_ISREG(r[1]) and protected(path, prefixes)}
    for path in sorted(rows):
        row, blocks, target = rows[path]
        top = path.split("/", 1)[0]
        inode = row[0]
        allocated = 0 if inode in seen else blocks * 512
        seen.add(inode)
        if stat.S_ISDIR(row[1]):
            kind = "directory"
        elif stat.S_ISLNK(row[1]):
            kind = "symlink"
        elif stat.S_ISREG(row[1]):
            kind = "file"
        else:
            kind = "special"
        match, reference, sha = matches.get(path, ("no_anchor", None, None))
        missing = row[4] - counts[inode] - len(links.get(inode, {})) if kind == "file" else None
        if missing is not None:
            require(missing >= 0, "More observed links than filesystem link count")
        status = "retain"
        if protected(path, prefixes) or inode in excluded:
            status = "protected"
        elif (top == "extraction" and kind == "file" and missing == 0 and reference
              and reference[0].startswith("collections/") and row[2] == os.geteuid()
              and reference[3][2] == os.geteuid()
              and path.rsplit("/", 1)[-1] in SHARDS
              and reference[0].rsplit("/", 1)[-1] == path.rsplit("/", 1)[-1]):
            # A candidate still needs Job/reference checks and a verified record archive.
            status = "review"
        anchor = None
        if reference:
            name, version, _, info = reference
            anchor = dict(versionId=version, path=name)
            if match != "same_inode":
                anchor["metadata"] = info
        yield dict(path=path, kind=kind, metadata=row, allocatedBlocks=blocks, target=target,
                   match=match, sha256=sha, anchor=anchor, unknownLinks=missing, decision=status), allocated


def emit(output, rows, links, matches, prefixes):
    groups, weights = defaultdict(Counter), []
    checksum = hashlib.sha256()
    names = hashlib.sha256()
    compressed = output / DETAIL
    size = 0
    with compressed.open("xb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, compresslevel=2) as stream:
        for record, allocated in evidence(rows, links, matches, prefixes):
            path = record["path"]
            row = record["metadata"]
            stats = groups[path.split("/", 1)[0]]
            stats[record["kind"]] += 1
            stats["allocatedBytes"] += allocated
            stats["latestChangeNs"] = max(stats["latestChangeNs"], row[7])
            stats[record["decision"]] += 1
            if record["kind"] == "file":
                stats["apparentBytes"] += row[5]
                stats[record["match"]] += 1
                if record["unknownLinks"]:
                    stats["unresolvedLinks"] += 1
                if record["match"] == "same_inode":
                    stats["permanentSharedBytes"] += allocated
                if record["decision"] == "review" and record["match"] == "same_bytes":
                    stats["independentCandidateBytes"] += allocated
                if path.endswith(WEIGHTS):
                    weights.append(record)
                    stats["weights"] += 1
                    stats["weightBytes"] += row[5]
                if path.rsplit("/", 1)[-1] in ("checkpoint_artifacts.json", "complete.json", "collections.json"):
                    stats["receipts"] += 1
            line = (canonical(record) + "\n").encode()
            size += len(line)
            require(len(line) <= 64 << 10 and size <= 1024 << 20 and raw.tell() <= 96 << 20,
                    "Evidence output limit exceeded")
            stream.write(line)
            checksum.update(line)
            names.update((canonical([path, row, record["target"]]) + "\n").encode())
    require(compressed.stat().st_size <= 96 << 20, "Compressed report too large")
    with compressed.open("rb") as stream:
        gzip_sha = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            gzip_sha.update(chunk)
    raw = (canonical(weights) + "\n").encode()
    require(len(raw) <= 8 << 20, "Weight evidence too large")
    with (output / WEIGHT_REPORT).open("xb") as stream:
        stream.write(raw)
    return dict(groups=groups, entries=len(rows), sourceSha256=names.hexdigest(),
                evidenceSha256=checksum.hexdigest(), evidenceBytes=size,
                compressedSha256=gzip_sha.hexdigest(), compressedBytes=compressed.stat().st_size,
                weightsSha256=hashlib.sha256(raw).hexdigest(), weightFiles=len(weights))


def run(root, output, host, job, pin, workers, *, baseline_device=None, root_inode=None,
        expected_state=None, protect=(), compare_gib=32):
    require(host in permanent.HOSTS and HEX.fullmatch(pin) and 1 <= workers <= 16
            and 0 <= compare_gib <= 128, "Invalid options")
    for path in (root, output):
        require(path.is_absolute() and path.resolve(strict=True) == path and path.is_dir(),
                "Require direct absolute directories")
    require(not output.is_relative_to(root) and not root.is_relative_to(output)
            and all(not os.path.lexists(output / name) for name in (REPORT, DETAIL, WEIGHT_REPORT)),
            "Expected separate fresh output")
    for path in protect:
        components(path)
    with directory(root) as fd, directory(".working", fd) as working:
        fcntl.flock(working, fcntl.LOCK_SH | fcntl.LOCK_NB)
        original = os.fstat(fd)
        device = original.st_dev
        if baseline_device is not None or root_inode is not None:
            require(type(baseline_device) is int and baseline_device > 0 and root_inode == original.st_ino,
                    "A matching store inode and device pin are required together")
            device = baseline_device
        versions = permanent.index(fd)
        require(permanent.pin(versions) == pin, "Permanent inventory changed")
        print(f"Checked {len(versions)} manifest identities", flush=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            rows, unstable = scan_working(working, pool)
            print(f"Scanned {len(rows)} working entries", flush=True)
            prefixes = sorted(set(protect) | unstable)
            states, links, similar = published(fd, root, versions, device, pool, rows)
            state_sha = digest(states)
            require(expected_state is None or state_sha == expected_state, "Permanent state differs")
            print(f"Located {len(links)} shared permanent inodes", flush=True)
            matches = compare(fd, working, rows, links, similar, prefixes, pool, compare_gib << 30)
        details = emit(output, rows, links, matches, prefixes)
        require(permanent.index(fd) == versions and os.path.samestat(root.lstat(), original)
                and state(os.fstat(working), original.st_dev) == rows["."][0]
                and os.path.samestat(os.fstat(working), (root / ".working").lstat()),
                "Store changed during audit")
        report = dict(schema=1, job=job, host=host, status="passed", root=str(root),
                      rootInode=original.st_ino, observedDevice=original.st_dev, stateDevice=device,
                      inventorySha256=pin, versions=len(versions), stateSha256=state_sha,
                      checkedBaseline=expected_state is not None, protected=prefixes,
                      fields=["ino", "mode", "uid", "gid", "nlink", "size", "mtime_ns", "ctime_ns"],
                      **details)
        data = (canonical(report) + "\n").encode()
        require(len(data) <= 512 << 10, "Summary limit exceeded")
        with (output / REPORT).open("xb") as stream:
            stream.write(data)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True, choices=permanent.HOSTS)
    parser.add_argument("--store", required=True, type=Path)
    parser.add_argument("--inventory-sha256", required=True)
    parser.add_argument("--state-sha256")
    parser.add_argument("--baseline-device", type=int)
    parser.add_argument("--root-inode", type=int)
    parser.add_argument("--protect", action="append", default=[], help="Active .working-relative prefix")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--compare-gib", type=int, default=32, help="Independent source hashing limit")
    args = parser.parse_args()
    if (os.environ.get("CUDA_VISIBLE_DEVICES") != "" or os.environ.get("WANDB_MODE") != "disabled"
            or args.workers > int(os.environ.get("OMP_NUM_THREADS", "1"))
            or not re.fullmatch("[0-9a-f]{32}", os.environ.get("EDEN_JOB_ID", ""))):
        parser.error("Use an Eden CPU Job with tracking disabled and adequate CPU capacity")
    os.umask(0o077)
    report = run(args.store, Path(os.environ["EDEN_OUTPUT_DIR"]), args.host, os.environ["EDEN_JOB_ID"],
                 args.inventory_sha256, args.workers, baseline_device=args.baseline_device,
                 root_inode=args.root_inode, expected_state=args.state_sha256, protect=args.protect,
                 compare_gib=args.compare_gib)
    print(canonical({key: report[key] for key in ("status", "entries", "sourceSha256", "stateSha256")}))


if __name__ == "__main__":
    main()
