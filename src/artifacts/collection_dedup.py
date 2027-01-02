"""Share immutable NuCLR session metadata without changing any published bytes.

Run on a quiescent Linux store. Hold the root directory lock throughout the
operation. The caller pins the full inventory of canonical collection manifests.
Each replacement is independently atomic. A stopped batch is never replayed
automatically. Keep the original plan and progress journal for reconciliation.
"""
from collections import Counter, defaultdict
from contextlib import contextmanager
import ctypes
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import stat
from typing import NamedTuple

from .store import ArtifactStore, canonical, digest, file_digest


SHARDS = ("units.json", "windows.json")
HEX = re.compile("[0-9a-f]{64}")
DIR = os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW
READ = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_NOATIME


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _unique(pairs):
    values = dict(pairs)
    require(len(values) == len(pairs), "Duplicate manifest field")
    return values


class Entry(NamedTuple):
    dev: int
    ino: int
    links: int
    mode: int
    uid: int
    gid: int
    size: int
    mtime_ns: int
    ctime_ns: int
    blocks: int
    sha256: str
    attributes: str

    @property
    def key(self):
        return self.dev, self.ino

    @property
    def readonly(self):
        return self.mode & 0o444

    def archive_row(self):
        return ["f", self.dev, self.ino, self.links, self.size, self.mtime_ns, self.mode]


def _fields(info):
    return (info.st_dev, info.st_ino, info.st_nlink, stat.S_IMODE(info.st_mode),
            info.st_uid, info.st_gid, info.st_size, info.st_mtime_ns, info.st_ctime_ns,
            info.st_blocks)


def _attr(fd):
    # Also covers POSIX ACLs. Never reproduce or expose the attribute values.
    attrs = sorted(os.listxattr(fd))
    return digest([(name, _sha(os.getxattr(fd, name))) for name in attrs]) if attrs else ""


def _identity(fd):
    info = os.fstat(fd)
    require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid(),
            "Expected owned canonical directory")
    return [info.st_dev, info.st_ino, info.st_uid, info.st_gid, stat.S_IMODE(info.st_mode),
            _attr(fd)]


@contextmanager
def _opened(name, flags, parent=None, mode=0o600):
    fd = os.open(name, flags, mode, dir_fd=parent)
    try:
        yield fd
    finally:
        os.close(fd)


def _check_name(parent, name, fd):
    observed = os.stat(name, dir_fd=parent, follow_symlinks=False)
    info = os.fstat(fd)
    require(stat.S_ISREG(observed.st_mode) and info.st_uid == os.geteuid()
            and _fields(info) == _fields(observed), "File changed or unexpected owner")
    return info


def _read(fd, capture):
    checksum = hashlib.sha256()
    chunks = []
    while block := os.read(fd, 1024 * 1024):
        checksum.update(block)
        if capture:
            chunks.append(block)
    return checksum.hexdigest(), b"".join(chunks)


def _inspect(parent, name, device, capture, expected=None):
    with _opened(name, READ, parent) as fd:
        before = _check_name(parent, name, fd)
        require(before.st_dev == device, "Unexpected mount in collection")
        checksum, data = _read(fd, capture)
        if expected is not None:
            require(checksum == expected, "Collection payload hash differs from manifest")
        row = Entry(*_fields(before), checksum, _attr(fd))
        require(_fields(_check_name(parent, name, fd)) == _fields(before),
                "Changed while hashing")
    return row, data


def _metadata(name, data):
    rows = json.loads(data.decode("utf-8"))
    require(isinstance(rows, list) and rows, "Empty session metadata")
    if name == "units.json":
        require(all(isinstance(row, dict) and "unit_uid" in row for row in rows),
                "Invalid unit metadata")
    else:
        require(all(isinstance(row, dict) and row["start"] < row["end"] for row in rows),
                "Invalid window metadata")


def _eligible(path, row, protect):
    if row.links != 1:
        return "already_linked"
    if row.attributes:
        return "extended_attributes"
    if row.mode & ~0o664 or not row.mode & 0o400:
        return "special_mode"
    if row.mode & 0o222 and not protect:
        return "writable"
    if row.gid not in {os.getegid(), *os.getgroups()}:
        return "unavailable_group"
    if not re.fullmatch(r"[a-f0-9]{64}/session-[0-9]+/(units|windows)\.json", path):
        return "other_layout"
    return None


def _is_metadata(path):
    return path.rsplit("/", 1)[-1] in SHARDS


def _canonical(root):
    root = Path(root)
    require(root.is_absolute() and root.name == "artifacts" and root.resolve(strict=True) == root,
            "Expected an absolute canonical artifact root")
    return root


def scan(root, manifest_sha256=None):
    """Read every entry via no-follow directory descriptors, including HDF5 bytes."""
    root = _canonical(root)
    store = ArtifactStore(root)
    directories, files, manifests = {}, {}, {}
    validated = set()
    with _opened(root, DIR) as base, _opened("collections", DIR, base) as parent:
        device = _identity(base)[0]

        def directory(fd, relative):
            ident = _identity(fd)
            require(ident[0] == device and relative not in directories,
                    "Unexpected collection mount or duplicate directory")
            directories[relative] = ident
            return sorted(os.listdir(fd))

        def visit(fd, prefix, contents):
            root_names = {name.split("/", 1)[0] for name in contents}
            if "/" not in prefix:
                root_names.add("manifest.json")
            require(set(directory(fd, prefix)) == root_names, "Collection inventory mismatch")
            subfolders = defaultdict(dict)
            for relative, expected in contents.items():
                name, sep, rest = relative.partition("/")
                if sep:
                    subfolders[name][rest] = expected
                    continue
                row, data = _inspect(fd, name, device, name in SHARDS, expected)
                files[prefix + "/" + name] = row
                if name in SHARDS and (name, expected) not in validated:
                    _metadata(name, data)
                    validated.add((name, expected))
            for name, subtree in subfolders.items():
                with _opened(name, DIR, fd) as sub:
                    visit(sub, prefix + "/" + name, subtree)

        versions = directory(parent, "")
        require(versions and all(HEX.fullmatch(v) for v in versions),
                "Only canonical published collection IDs are allowed")
        for version in versions:
            with _opened(version, DIR, parent) as folder:
                row, raw = _inspect(folder, "manifest.json", device, True)
                files[version + "/manifest.json"] = row
                manifests[version] = row.sha256
                m = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
                require(m["schema_version"] == 1 and m["kind"] == "collections"
                        and m["id"] == version == store.identity("collections", m["recipe"]),
                        "Collection identity mismatch")
                contents = m["files"]
                require(isinstance(contents, dict) and contents and "manifest.json" not in contents
                        and all(not {"", ".", ".."}.intersection(p.split("/"))
                                and "\\" not in p and HEX.fullmatch(h) for p, h in contents.items()),
                        "Invalid manifest paths or hashes")
                visit(folder, version, contents)
        require(sorted(os.listdir(parent)) == versions, "Collection IDs changed")
    pin = digest(manifests)
    require(manifest_sha256 is None or pin == manifest_sha256, "Unreviewed collection manifest set")
    return dict(directories=directories, files=files, manifest_sha256=pin)


def reader(root, version):
    """Use the project loader and fingerprint the full matrix and ordered records."""
    from .collections import load_unit_means

    matrix, rows = load_unit_means(ArtifactStore(root), [version])
    require(len(rows) == len(matrix) and rows, "Pooled reader returned no aligned rows")
    return dict(version=version, shape=list(matrix.shape), dtype=str(matrix.dtype),
                matrix_sha256=_sha(matrix.tobytes(order="C")), rows_sha256=digest(rows))


def plan_for(state, loader, protect):
    candidates = defaultdict(list)
    skipped = Counter()
    files = state["files"]
    for path, row in files.items():
        if not _is_metadata(path):
            continue
        reason = _eligible(path, row, protect)
        if reason:
            skipped[reason] += 1
            continue
        key = (path.rsplit("/", 1)[1], row.dev, row.uid, row.gid, row.readonly, row.size, row.sha256)
        candidates[key].append(path)
    groups = []
    for paths in candidates.values():
        if len(paths) == 1:
            skipped["unique"] += 1
        else:
            paths.sort(key=lambda p: (files[p].mtime_ns, p))
            groups.append(paths)
    return dict(schema_version=1, state=state, protect_shared=protect, loader=loader,
                groups=sorted(groups), skipped=dict(skipped), fields=list(Entry._fields))


def _summary(plan):
    groups = plan["groups"]
    files = plan["state"]["files"]
    return dict(groups=len(groups), links=sum(len(g) - 1 for g in groups),
                metadata_files=sum(map(_is_metadata, files)), files=len(files),
                replacements=sum(map(len, groups)),
                skipped=plan["skipped"], loader=plan["loader"],
                protected=sum(files[p].mode != files[p].readonly for g in groups for p in g),
                mtime_changes=sum(files[p].mtime_ns != files[g[0]].mtime_ns for g in groups for p in g),
                potential_bytes=sum(files[p].size for g in groups for p in g[1:]),
                potential_blocks_512=sum(files[p].blocks for g in groups for p in g[1:]))


def _aliases(state):
    by_inode = defaultdict(list)
    files = state["files"]
    for path, row in files.items():
        if row.links > 1:
            by_inode[row.key].append(path)
    verified = {}
    for paths in by_inode.values():
        first = files[paths[0]]
        name = paths[0].rsplit("/", 1)[-1]
        if (len(paths) == first.links and name in SHARDS
                and all(files[p] == first and p.endswith("/" + name)
                        and not _eligible(p, first._replace(links=1), False) for p in paths)):
            for p in paths:
                verified["collections/" + p] = first.archive_row()
    return verified


def verify_state(root, state_sha256):
    """Rehash the pinned canonical state for a quiescent archive verifier.

    Return only complete, read-only metadata alias groups, in snapshot format.
    The caller may already hold the artifact root lock.
    """
    state = scan(root)
    require(digest(state) == state_sha256, "Unexpected collection state")
    return _aliases(state)


@contextmanager
def _session(parent, path, directories):
    version, shard, _ = path.split("/")
    with _opened(version, DIR, parent) as folder, _opened(shard, DIR, folder) as session:
        require(_identity(folder) == directories[version]
                and _identity(session) == directories[version + "/" + shard],
                "Replaced collection or session directory")
        yield session


def _lease(fd):
    # A kernel read lease refuses open writers, even ones ignoring flock.
    fcntl.fcntl(fd, fcntl.F_SETLEASE, fcntl.F_RDLCK)


def _check_lease(fd):
    require(fcntl.fcntl(fd, fcntl.F_GETLEASE) == fcntl.F_RDLCK, "Writer requested access")


def _new_copy(folder, name, data, row):
    flags = os.O_WRONLY | os.O_NOFOLLOW | os.O_CREAT | os.O_EXCL
    with _opened(name, flags, folder) as fd:
        info = os.fstat(fd)
        try:
            require(info.st_nlink == 1 and info.st_uid == row.uid and not _attr(fd),
                    "Unexpected inherited ACL, owner or link")
            if info.st_gid != row.gid:
                os.fchown(fd, -1, row.gid)
            require(os.write(fd, data) == len(data), "Short metadata write")
            os.fchmod(fd, row.readonly)
            os.utime(fd, ns=(row.mtime_ns, row.mtime_ns))
            os.fsync(fd)
            return Entry(*_fields(os.fstat(fd)), row.sha256, "")
        except BaseException:
            if _same_key(folder, name, (info.st_dev, info.st_ino)):
                os.unlink(name, dir_fd=folder)
            raise


def _exchange(folder, a, b):
    # RENAME_EXCHANGE retains the displaced inode until its identity is proven.
    rename = ctypes.CDLL(None, use_errno=True).renameat2
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(folder, os.fsencode(a), folder, os.fsencode(b), 2):
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))


def _matches(fd, parent, name, expected):
    info = _check_name(parent, name, fd)
    require(_fields(info) == expected[:10] and not _attr(fd), "Changed metadata before exchange")
    _check_lease(fd)


def _preflight(parent, plan):
    # Probe *all* candidates before changing even the first one. Repeat the
    # lease and identity checks around each exchange to detect later writers.
    state = plan["state"]
    for group in plan["groups"]:
        for path in group:
            name = path.rsplit("/", 1)[1]
            with _session(parent, path, state["directories"]) as folder, _opened(name, READ, folder) as fd:
                _lease(fd)
                _matches(fd, folder, name, state["files"][path])


def _same_key(parent, name, key):
    info = os.stat(name, dir_fd=parent, follow_symlinks=False)
    return stat.S_ISREG(info.st_mode) and (info.st_dev, info.st_ino) == key


def _swap(folder, name, tmp, old_fd, old, new_fd, new):
    _matches(old_fd, folder, name, old)
    _matches(new_fd, folder, tmp, new)
    _exchange(folder, name, tmp)
    try:
        # Linux may update ctime on both sides of an exchange.
        for fd, entry, current in [(old_fd, old, tmp), (new_fd, new, name)]:
            observed = _check_name(folder, current, fd)
            _matches(fd, folder, current, entry._replace(ctime_ns=observed.st_ctime_ns))
    except BaseException:
        # Leave an unexpected displaced inode recoverable, never unlink it.
        if _same_key(folder, name, new.key):
            _exchange(folder, tmp, name)
        raise
    require(_same_key(folder, tmp, old.key), "Unexpected displaced inode")
    os.unlink(tmp, dir_fd=folder)
    require(os.fstat(old_fd).st_nlink == 0, "Original acquired another link")


def _replace_group(parent, group, state, tag, journal):
    files, dirs = state["files"], state["directories"]
    first = group[0]
    donor = files[first]
    name = first.rsplit("/", 1)[-1]
    with _session(parent, first, dirs) as anchor:
        current, data = _inspect(anchor, name, donor.dev, True, donor.sha256)
        require(current == donor, "Changed donor")
        shared = None
        for index, path in enumerate(group):
            row = files[path]
            require(path.endswith("/" + name) and not _eligible(path, row, True)
                    and (row.uid, row.gid, row.readonly, row.dev, row.sha256)
                    == (donor.uid, donor.gid, donor.readonly, donor.dev, donor.sha256),
                    "Unsafe candidate")
            tmp = ".nuclr-" + tag + "-" + _sha(path.encode())[:24]
            with _session(parent, path, dirs) as folder, _opened(name, READ, folder) as old_fd:
                _lease(old_fd)
                _matches(old_fd, folder, name, row)
                require(_read(old_fd, True) == (donor.sha256, data), "Changed original bytes")
                # One new read-only inode per content/access group. Never chmod a source.
                if index == 0:
                    shared = _new_copy(folder, tmp, data, donor)
                else:
                    require(_same_key(anchor, name, shared.key), "Changed group anchor")
                    os.link(name, tmp, src_dir_fd=anchor, dst_dir_fd=folder, follow_symlinks=False)
                try:
                    with _opened(tmp, READ, folder) as new_fd:
                        _lease(new_fd)
                        info = _check_name(folder, tmp, new_fd)
                        expected = shared._replace(links=index + 1, ctime_ns=info.st_ctime_ns)
                        require(expected.dev == donor.dev and expected.uid == donor.uid
                                and expected.gid == donor.gid and expected.size == donor.size
                                and expected.mode == donor.readonly and expected.mtime_ns == donor.mtime_ns
                                and _read(new_fd, True) == (donor.sha256, data), "Invalid staged bytes")
                        _matches(new_fd, folder, tmp, expected)
                        _swap(folder, name, tmp, old_fd, row, new_fd, expected)
                except BaseException:
                    # Remove only our own staged link. A foreign or displaced inode stays.
                    try:
                        if _same_key(folder, tmp, shared.key):
                            os.unlink(tmp, dir_fd=folder)
                    except FileNotFoundError:
                        pass
                    raise
                journal.write((canonical([path, shared.dev, shared.ino, index + 1]) + "\n").encode())
                os.fsync(folder)
        journal.flush()
    return shared.key


def _check_after(plan, final, installed):
    initial = plan["state"]
    require(initial["directories"] == final["directories"]
            and initial["manifest_sha256"] == final["manifest_sha256"]
            and initial["files"].keys() == final["files"].keys(), "Collection inventory drift")
    old, new = initial["files"], final["files"]
    changed = set()
    for group in plan["groups"]:
        row = new[group[0]]
        require(row.key == installed[group[0]] and row.links == len(group)
                and row.mtime_ns == old[group[0]].mtime_ns, "Unexpected group identity")
        for path in group:
            previous = old[path]
            require(new[path] == row and not row.attributes and row.sha256 == previous.sha256
                    and row.size == previous.size and row.dev == previous.dev
                    and row.uid == previous.uid and row.gid == previous.gid
                    and row.mode == previous.readonly, "Unexpected grouped file")
            changed.add(path)
    require(all(new[k] == row for k, row in old.items() if k not in changed),
            "Non-target file changed")
    return len(changed)


def _write_plan(output, plan):
    path = output / "plan.json.gz"
    body = canonical(plan).encode()
    with path.open("xb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=2, mtime=0) as stream:
            stream.write(body)
        os.fsync(raw.fileno())
    return _sha(body), file_digest(path)


def _interrupted(*_):
    raise RuntimeError("Unexpected writer during publication")


def run(root, output, mode, manifest_sha256, loader_id, *, protect=False,
        plan_sha256=None, state_sha256=None):
    root = _canonical(root)
    require(mode in {"check", "apply", "verify"} and (mode == "apply") == bool(plan_sha256)
            and (mode == "verify") == bool(state_sha256) and not (protect and mode == "verify")
            and HEX.fullmatch(manifest_sha256) and HEX.fullmatch(loader_id),
            "Expected a pinned check, apply or independent verification")
    require(output.resolve(strict=True) == output and output.is_dir()
            and not output.is_relative_to(root) and not root.is_relative_to(output)
            and not any(os.path.lexists(output / name)
                        for name in ("summary.json", "plan.json.gz", "outcomes.jsonl.gz")),
            "Use fresh separate Job output")
    with _opened(root, DIR) as base, _opened("collections", DIR, base) as parent:
        for fd in (base, parent):
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = scan(root, manifest_sha256)
        require(_identity(parent) == state["directories"][""] and
                loader_id + "/manifest.json" in state["files"], "Missing collection or substituted root")
        loader = reader(root, loader_id)
        plan = plan_for(state, loader, protect)
        summary = _summary(plan)
        if mode == "verify":
            require(digest(state) == state_sha256, "Unexpected final state")
            pin = compressed = None
        else:
            pin, compressed = _write_plan(output, plan)
        applied = 0
        if mode == "apply":
            require(pin == plan_sha256, "Plan changed, repeat review")
        if mode != "verify":
            old_handler = signal.signal(signal.SIGIO, _interrupted)
            try:
                _preflight(parent, plan)
                if mode == "apply":
                    with gzip.open(output / "outcomes.jsonl.gz", "xb", compresslevel=2) as journal:
                        installed = {group[0]: _replace_group(parent, group, state, pin[:16], journal)
                                     for group in plan["groups"]}
            finally:
                signal.signal(signal.SIGIO, old_handler)
        if mode == "apply":
            state = scan(root, manifest_sha256)
            applied = _check_after(plan, state, installed)
            require(reader(root, loader_id) == loader, "Pooled data or row order changed")
        aliases = _aliases(state)
        summary.update(state="passed", mode=mode, job_id=os.environ.get("EDEN_JOB_ID"),
                       manifest_sha256=manifest_sha256, plan_sha256=pin, plan_gzip_sha256=compressed,
                       state_sha256=digest(state), collections=sum(
                           p.endswith("/manifest.json") for p in state["files"]),
                       applied=applied, protect_shared=protect, shared_paths=len(aliases),
                       shared_inodes=len({tuple(row[1:3]) for row in aliases.values()}))
        with (output / "summary.json").open("x") as stream:
            stream.write(canonical(summary) + "\n")
        return summary
