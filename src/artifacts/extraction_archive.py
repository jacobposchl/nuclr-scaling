"""Preserve completed extraction runs without republishing the embedding payloads.

Each provenance file stays at its original relative name inside one immutable
analysis. The archive map records the exact source inventory and the destination
of each payload hard link. No operation here retires a source or edits SQLite.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import shutil
import stat

from .inputs import add_input_args, parse_handoff
from .store import ArtifactStore, canonical, digest, file_digest

OPERATION = "legacy_extraction_archive_v1"
MAP = "archive-map.json"
PAYLOADS = {"embeddings.h5", "units.json", "windows.json"}
CONFIGS = ("vb_cell_logistic_tuning", "vb_full_cell_covariance", "vb_pretrain_cell_covariance")


def require(test, message):
    if not test:
        raise ValueError(message)


def direct(path):
    require(path.resolve(strict=True) == path, "Linked or noncanonical archive path")
    return path


def snapshot(folder):
    """lstat every entry, refusing external trees, links and special files."""
    root = direct(folder).stat()
    require(stat.S_ISDIR(root.st_mode), "Expected a directory")
    rows = {}
    pending = [(folder, root)]
    while pending:
        path, info = pending.pop()
        relative = "" if path == folder else str(path.relative_to(folder))
        directory = stat.S_ISDIR(info.st_mode)
        require((directory or stat.S_ISREG(info.st_mode))
                and info.st_uid == os.geteuid() and info.st_dev == root.st_dev,
                "Unexpected owner, type or filesystem")
        rows[relative] = ["d" if directory else "f", info.st_dev, info.st_ino,
                          info.st_nlink, info.st_size, info.st_mtime_ns, stat.S_IMODE(info.st_mode)]
        if directory:
            with os.scandir(path) as children:
                pending.extend((Path(item.path), item.stat(follow_symlinks=False)) for item in children)
    return rows


def receipt(folder):
    rows = json.loads((folder / "collections.json").read_text())
    require(isinstance(rows, list) and rows and
            json.loads((folder / "completed.json").read_text())["collections"] == rows,
            "Missing or conflicting completion receipt")
    versions = [r["collection_id"] for r in rows]
    require(len(set(versions)) == len(rows) and all(re.fullmatch("[a-f0-9]{64}", v) for v in versions),
            "Ambiguous collection receipt")
    return rows


def inventory(store):
    source = store.root / "extraction_runs"
    rows = snapshot(source)
    runs, manifests = {}, {}
    for name, info in rows.items():
        if not name or "/" in name:
            continue
        require(info[0] == "d" and name not in (MAP, "manifest.json"), "Unexpected top-level entry")
        runs[name] = [r["collection_id"] for r in receipt(source / name)]
        for version in runs[name]:
            folder = store.path("collections", version)
            manifests[version] = file_digest(direct(folder / "manifest.json"))
    require(runs, "Empty extraction run inventory")
    return {"entries": rows, "runs": runs, "manifests": manifests}


def metadata_proof(root, state_sha256):
    """Resolve an optional pin against the full current collection inventory."""
    if state_sha256 is None:
        return {}
    require(re.fullmatch("[a-f0-9]{64}", state_sha256), "Invalid collection state digest")
    from .collection_dedup import verify_state
    return verify_state(root, state_sha256)


def verify_shared_metadata(key, actual, original, proof):
    """Only reviewed read-only copies may adopt the oldest identical file's inode and time."""
    require(re.fullmatch(r"collections/[a-f0-9]{64}/session-[0-9]+/(units|windows)\.json", key)
            and actual == proof[key] and actual[0] == original[0] == "f"
            and actual[1] == original[1] and actual[3] > 1 and actual[4] == original[4]
            and actual[5] <= original[5] and actual[6] == (original[6] & ~0o222),
            "Unverified shared collection metadata")


def link_map(store, plan, retired=False, state_sha256=None):
    """Match archived shards to their published files, including shared runs."""
    require(state_sha256 is None or retired, "Shared metadata requires a retired archive")
    proof = metadata_proof(store.root, state_sha256)
    entries = plan["entries"]
    require(set(plan["manifests"]) == {v for ids in plan["runs"].values() for v in ids},
            "Unlisted collection")
    by_version = {}
    for version, checksum in plan["manifests"].items():
        folder = store.path("collections", version)
        published = snapshot(folder)
        require(file_digest(folder / "manifest.json") == checksum, "Changed collection manifest")
        manifest = store.read("collections", version, verify=False)
        paths = set(manifest["files"])
        require("index.json" in paths and file_digest(folder / "index.json") == manifest["files"]["index.json"]
                and paths == {
            p for p, info in published.items() if info[0] == "f" and p != "manifest.json"
        }, "Collection inventory differs from manifest")
        by_version[version] = {}
        for path in paths - {"index.json"}:
            shard, sep, name = path.partition("/")
            require(sep and re.fullmatch(r"session-\d+", shard) and name in PAYLOADS,
                    "Unexpected collection layout")
            if state_sha256 is not None and name != "embeddings.h5":
                require(file_digest(direct(folder / path)) == manifest["files"][path],
                        "Changed collection metadata")
            by_version[version][path] = published[path]
    counts = Counter(v for ids in plan["runs"].values() for v in ids)
    links = {}
    for run, ids in plan["runs"].items():
        for version in ids:
            for path, actual in by_version[version].items():
                name = f"{run}/{version}/{path}"
                expected = entries[name].copy()
                require(expected[3] == counts[version] + 1, "Unexpected external link")
                if retired:
                    expected[3] = 1
                key = f"collections/{version}/{path}"
                if key in proof:
                    verify_shared_metadata(key, actual, expected, proof)
                else:
                    require(actual == expected, "Collection and extraction payload identities differ")
                links[name] = key
    require(links and all(name in links for name in entries if Path(name).name in PAYLOADS),
            "Unmatched extraction payload")
    return links


def original_hashes(source, entries, links):
    files = {p: info for p, info in entries.items() if info[0] == "f" and p not in links}
    counts = Counter(info[2] for info in files.values())
    require(all(info[3] == counts[info[2]] for info in files.values()), "External provenance link")
    return {p: file_digest(source / p) for p in files}


def copy_records(source, stage, entries, hashes):
    """Keep interior links between original receipts, never link a published copy to its source."""
    copies = {}
    for name, info in entries.items():
        if info[0] == "d":
            (stage / name).mkdir(parents=True, exist_ok=True)
    for name, checksum in hashes.items():
        target = stage / name
        inode = entries[name][2]
        if inode in copies:
            os.link(copies[inode], target)
        else:
            shutil.copy2(source / name, target, follow_symlinks=False)
            copies[inode] = target
        require(target.is_file() and not target.is_symlink() and file_digest(target) == checksum,
                "Provenance copy mismatch")


def inspect_source(store, expected):
    source = store.root / "extraction_runs"
    plan = inventory(store)
    require(digest(plan) == expected, "Extraction inventory mismatch")
    links = link_map(store, plan)
    hashes = original_hashes(source, plan["entries"], links)
    return plan, links, hashes


def parents(plan):
    return [{"kind": "collections", "id": version} for version in sorted(plan["manifests"])]


def publish(store, expected, plan, links, hashes):
    mapping = canonical({"inventory": plan, "links": links}) + "\n"
    source = store.root / "extraction_runs"
    recipe = {"operation": OPERATION, "inventory_sha256": expected,
              "provenance_sha256": digest(hashes), "links_sha256": digest(links)}
    version = store.identity("analyses", recipe)
    dest = store.path("analyses", version)
    for directory in (dest.parent, store.root / ".working", store.root / ".working/locks",
                      store.root / ".working/publication"):
        if os.path.lexists(directory):
            require(direct(directory).is_dir(), "Unexpected publication directory")
    lock = store.root / ".working/locks" / f"analyses-{version}.lock"
    require(not os.path.lexists(dest) and not os.path.lexists(lock), "Archive or lock already exists")
    with store.build("analyses", recipe, "Extraction run archive", parents(plan)) as (stage, actual):
        require(stage is not None and actual == version, "Archive collision")
        copy_records(source, stage, plan["entries"], hashes)
        (stage / MAP).write_text(mapping)
        verify_members(stage, plan, links, hashes, staged=True)
        require(inspect_source(store, expected) == (plan, links, hashes), "Source changed during copy")
    return version


def read_archive(store, version):
    folder = direct(store.path("analyses", version))
    record = store.read("analyses", version, verify=False)
    recipe = record["recipe"]
    require(recipe["operation"] == OPERATION, "Expected an extraction archive")
    manifest = record["files"].copy()
    path = direct(folder / MAP)
    require(file_digest(path) == manifest.pop(MAP) and digest(manifest) == recipe["provenance_sha256"],
            "Archive file map mismatch")
    mapping = json.loads(path.read_text())
    plan, links = mapping["inventory"], mapping["links"]
    require(digest(plan) == recipe["inventory_sha256"] and digest(links) == recipe["links_sha256"]
            and record["parents"] == parents(plan), "Archive inventory or parent mismatch")
    return folder, plan, links, manifest


def selected_archive(store):
    require(len(store.inputs) == 1, "Supply one registered extraction archive")
    version, row = next(iter(store.inputs.items()))
    require(row["kind"] == "analysis" and "parentsSha256" in row, "Archive handoff requires lineage")
    return version


def verify_copy(store, version, plan, links, hashes):
    folder, saved, targets, files = read_archive(store, version)
    require((saved, targets, files) == (plan, links, hashes), "Archive contents differ from source")
    verify_members(folder, plan, links, hashes)


def verify_members(folder, plan, links, hashes, staged=False):
    rows = snapshot(folder)
    extra = {MAP} if staged else {MAP, "manifest.json"}
    require(set(rows) == (set(plan["entries"]) - set(links)) | extra,
            "Unexpected archived members")
    copies = {}
    for name in hashes:
        actual = rows[name]
        original = plan["entries"][name]
        require(actual[0] == "f" and actual[3:] == original[3:]
                and actual[1:3] != original[1:3] and copies.setdefault(original[2], actual[2]) == actual[2],
                "Archive provenance topology changed")


def resolve_config(config, store, archive):
    """Pass the original collection list and exact archive identity to existing analyses."""
    folder, plan, _, hashes = archive
    member = config["archive_member"]
    run, sep, filename = member.partition("/")
    require(sep and run in plan["runs"] and filename == "collections.json", "Unknown archive member")
    for name in (member, f"{run}/completed.json"):
        require(file_digest(direct(folder / name)) == hashes[name], "Changed archive receipt")
    rows = receipt(folder / run)
    require([row["collection_id"] for row in rows] == plan["runs"][run], "Unexpected selection")
    epochs = set()
    for row in rows:
        version = row["collection_id"]
        epoch = row["epoch"]
        require(type(epoch) is int and epoch > 0 and epoch not in epochs, "Ambiguous epoch")
        epochs.add(epoch)
        manifest = direct(store.path("collections", version) / "manifest.json")
        require(file_digest(manifest) == plan["manifests"][version], "Changed embedding manifest")
        data = store.read("collections", version, verify=False)
        require(data["label"] == row["label"], "Unexpected embedding label")
    return dict(config, store=str(store.root), collections=str(folder / member),
                archive_id=selected_archive(store))


def analysis_config(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--store", type=Path)
    add_input_args(parser)
    args = parser.parse_args()
    data = json.loads(args.config.read_text())
    if "archive_member" not in data:
        require(not args.eden_inputs, "Legacy lists do not accept an archive handoff")
        if args.store:
            data["store"] = str(args.store)
        return data
    require(args.store is not None and "collections" not in data, "Specify --store and one archive member")
    store = ArtifactStore(direct(args.store), inputs=parse_handoff(args.eden_inputs, args.host))
    return resolve_config(data, store, read_archive(store, selected_archive(store)))
