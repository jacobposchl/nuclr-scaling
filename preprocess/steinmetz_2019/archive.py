"""Fetch the Figshare v2 ALF release and stream its nested tars to disk."""

import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tarfile
import tempfile
import zipfile

URL = "https://ndownloader.figshare.com/files/17387882"
ARCHIVE = "spikeAndBehavioralData.zip"
N_BYTES = 8_862_131_563
MD5 = "e7b684888dfdc350e5b6a4baf04221e0"
REQUIRED = {
    "spikes.times.npy", "spikes.clusters.npy", "clusters.probes.npy",
    "clusters.peakChannel.npy", "clusters.depths.npy", "channels.brainLocation.tsv",
}


def digest(path: Path, algorithm="sha256"):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, algorithm).hexdigest()


def fetch(raw: Path):
    """Reuse only a verified archive. Never append to the published ZIP."""
    raw.mkdir(parents=True, exist_ok=True)
    final = raw / ARCHIVE
    src = final if final.exists() else raw / (ARCHIVE + ".partial")
    if src.is_symlink():
        raise ValueError(f"Unexpected link at {src}")
    if not src.exists() or src.stat().st_size < N_BYTES:
        if src == final:
            raise ValueError(f"Incorrect size for existing {final}")
        print(f"Fetching {URL} into {src}", flush=True)
        subprocess.run([
            "curl", "--fail", "--silent", "--show-error", "--location",
            "--proto", "=https", "--proto-redir", "=https",
            "--retry", "4", "--connect-timeout", "30", "--speed-limit", "1024",
            "--speed-time", "120", "--continue-at", "-", "--output", str(src), URL
        ], check=True)
    if src.stat().st_size != N_BYTES or digest(src, "md5") != MD5:
        raise ValueError(f"Figshare size or MD5 mismatch for {src}")
    if src != final:
        src.rename(final)
    print(f"Verified {N_BYTES} bytes and Figshare MD5 {MD5}", flush=True)
    return final


def _unpack_one(stream, dest, name):
    """Copy only ordinary ALF files. Never follow links or paths from an archive."""
    dest.mkdir()
    files = {}
    with tarfile.open(fileobj=stream, mode="r|", bufsize=1024 * 1024) as session:
        for entry in session:
            if entry.isdir():
                continue
            parts = PurePosixPath(entry.name).parts
            if (not entry.isfile() or len(parts) not in (1, 2)
                    or (len(parts) == 2 and parts[0] != name)
                    or parts[-1] in ("..", "/") or "\\" in entry.name or ":" in entry.name):
                raise ValueError(f"Unexpected ALF member {entry.name!r}")
            target = dest / parts[-1]
            with session.extractfile(entry) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output, 1024 * 1024)
            if target.stat().st_size != entry.size:
                raise IOError(f"Incomplete file: {target}")
            files[target.name] = entry.size
    missing = REQUIRED.difference(files)
    if missing:
        raise ValueError(f"{name} missing {sorted(missing)}")
    return files


def extract(archive: Path, expected: set[str]):
    """One copy of the full release; no intermediate allData.tar or session tars."""
    final = archive.parent / "sessions"
    if final.exists():
        saved = json.loads((final / "inventory.json").read_text())
        if saved["md5"] != MD5 or set(saved["sessions"]) != expected:
            raise ValueError("Extraction inventory does not match this release")
        for session, files in saved["sessions"].items():
            seen = {p.name: p.stat().st_size for p in (final / session).iterdir()}
            if seen != files or not REQUIRED.issubset(seen):
                raise ValueError(f"Changed extraction at {session}")
        return final
    stage = Path(tempfile.mkdtemp(dir=archive.parent, prefix=".sessions-"))
    inventory = {}
    with zipfile.ZipFile(archive) as z, z.open("allData.tar") as stream:
        with tarfile.open(fileobj=stream, mode="r|", bufsize=1024 * 1024) as outer:
            for member in outer:
                if member.isdir():
                    continue
                name = PurePosixPath(member.name).stem
                if (not member.isfile() or name not in expected
                        or PurePosixPath(member.name).parts != (name + ".tar",)):
                    raise ValueError(f"Unexpected session archive {member.name!r}")
                with outer.extractfile(member) as inner:
                    inventory[name] = _unpack_one(inner, stage / name, name)
                print(f"Extracted {len(inventory)}/{len(expected)} {name}", flush=True)
        # Read any trailing tar padding, so ZipExtFile also checks its CRC.
        while stream.read(1024 * 1024):
            pass
    if set(inventory) != expected:
        raise ValueError(f"Missing sessions: {expected.difference(inventory)}")
    (stage / "inventory.json").write_text(json.dumps(
        {"md5": MD5, "sessions": inventory}, indent=2, sort_keys=True
    ) + "\n")
    stage.rename(final)
    return final
