"""Read small windows from the Allen and IBL HDF5 releases lazily.

Shared data are opened read-only. IDs include dataset and session namespaces;
local IDs and raw metadata remain available for joins. No filtering or session
split is silently inferred from the file's location.
"""

from dataclasses import dataclass
import json
import math
import mmap
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
import re
import signal
import sys
import time
import traceback
from types import SimpleNamespace
from urllib.parse import quote
from uuid import UUID

import h5py
import numpy as np

from src.artifacts.store import file_digest
from src.artifacts.lifecycle import resolve_path


def text(value):
    return value.decode() if isinstance(value, bytes) else str(value)


def namespace(*parts):
    return "/".join(quote(text(x), safe="") for x in parts)


@dataclass
class UnitTable:
    id: np.ndarray
    probe_id: np.ndarray

    def __len__(self):
        return len(self.id)

    def select_by_mask(self, mask):
        return UnitTable(self.id[mask], self.probe_id[mask])


@dataclass
class SpikeTable:
    timestamps: np.ndarray
    unit_index: np.ndarray

    def select_by_mask(self, mask):
        return SpikeTable(self.timestamps[mask], self.unit_index[mask])


def lower_bound(dataset, value):
    """Binary search sorted HDF5 timestamps; never materialize the full array."""
    left, right = 0, len(dataset)
    while left < right:
        middle = (left + right) // 2
        if dataset[middle] < value:
            left = middle + 1
        else:
            right = middle
    return left


def _read_window_index(source, origin, count):
    """Read only the small, optional table of offsets at origin + integer seconds."""
    try:
        index = source.get("spikes/timestamp_indices_1s")
        if (not isinstance(index, h5py.Dataset) or index.ndim != 1
                or not 2 <= len(index) <= 86_401 or index.dtype.kind not in "iu"
                or not math.isfinite(origin)):
            return None
        offsets = index[:]
    except (KeyError, OSError, RuntimeError):
        return None  # An unreadable auxiliary index does not invalidate the spikes.
    if offsets[0] != 0 or offsets[-1] > count or np.any(offsets[1:] < offsets[:-1]):
        return None
    return origin, offsets


def _indexed_window(ts, start, end, index):
    """Read a single padded slice, proving it contains both lower bounds."""
    origin, offsets = index
    a, b = float(start) - origin, float(end) - origin
    if not 0 <= a <= b <= len(offsets) - 1:
        return None
    n = len(ts)
    left = max(0, int(offsets[math.floor(a)]) - 1)
    right = min(n, int(offsets[math.ceil(b)]) + 1)
    # Never let a stale hint turn a small request into a recording-sized read.
    if right <= left or right - left > 1_000_000 or right - left == n:
        return None
    block = ts[left:right]
    # For sorted timestamps, the first guard must precede even the earliest
    # duplicate of start. The final guard may equal end (exclusive bound).
    if (left and not block[0] < start) or (right < n and block[-1] < end):
        return None
    # Reuse the exact numpy scalar comparisons of HDF5 reads. searchsorted
    # can promote a Python float differently when timestamps are float32.
    lo, hi = lower_bound(block, start), lower_bound(block, end)
    return left + lo, left + hi, block[lo:hi]


def _read_spikes(key, entry, times, indices):
    """Read a recording into its final arrays, with bounded index conversion."""
    path, desc, n, dtype, index_dtype = entry
    chunk = 1 << 20
    with h5py.File(path, "r") as source:
        ts, ids = source["spikes/timestamps"], source["spikes/unit_index"]
        if ts.shape != (n,) or ids.shape != (n,) or ts.dtype != dtype or ids.dtype != index_dtype:
            raise ValueError(f"Spike arrays changed while preloading {key}")
        for i in range(0, n, chunk):
            section = slice(i, min(n, i + chunk))
            ts.read_direct(times, source_sel=section, dest_sel=section)
        for i in range(0, n, chunk):
            section = slice(i, min(n, i + chunk))
            block = ids[section]
            maximum = int(block.max())
            if int(block.min()) < 0 or maximum >= desc["source_unit_count"] or maximum > 65535:
                raise ValueError(f"Invalid source unit index for uint16 cache: {key}")
            indices[section] = block
            del block


def _shared_spikes(plan, required):
    # Each view retains the anonymous mapping, including in subsequent forked
    # DataLoader workers. There is no file, /dev/shm name, or payload in a pipe.
    memory = mmap.mmap(-1, max(1, required), access=mmap.ACCESS_WRITE)
    cache = {}
    left, right = 0, required
    # Place wider timestamp dtypes first so even mixed sources stay aligned.
    for key, (_, desc, n, dtype, _) in sorted(plan.items(), key=lambda item: -item[1][3].itemsize):
        times = np.frombuffer(memory, dtype, n, left)
        left += times.nbytes
        right -= n * np.dtype(np.uint16).itemsize
        indices = np.frombuffer(memory, np.uint16, n, right)
        cache[key] = (desc, times, indices)
    assert left == right
    return cache


def _preload_reader(pipe, plan, cache):
    # Fork may follow GPU initialization. Do not call torch, CUDA, or the
    # trainer's inherited signal handlers. These reads use no BLAS operations.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    with pipe:
        while pipe.poll(300):
            key = pipe.recv()
            if key is None:
                return
            try:
                _read_spikes(key, plan[key], *cache[key][1:])
            except Exception:
                pipe.send(traceback.format_exc()[-3000:])
                return
            pipe.send(None)


def _parallel_preload(plan, cache, workers, progress, *, timeout=300):
    """Assign exclusive slices dynamically. One outstanding recording per child."""
    ctx = mp.get_context("fork")
    pending, children = {}, []
    jobs = iter(sorted(plan, key=lambda k: -plan[k][2] * (plan[k][3].itemsize + plan[k][4].itemsize)))

    def dispatch(pipe):
        key = next(jobs, None)
        pipe.send(key)
        if key is not None:
            pending[pipe] = key

    try:
        for _ in range(min(workers, len(plan))):
            parent, child = ctx.Pipe()
            process = ctx.Process(target=_preload_reader, args=(child, plan, cache), daemon=True)
            try:
                process.start()
            finally:
                child.close()
            children.append((process, parent))
            dispatch(parent)
        while pending:
            ready = wait(pending, timeout=timeout)
            if not ready:
                raise TimeoutError(f"No RAM preload progress in {timeout}s, reading {list(pending.values())}")
            for pipe in ready:
                key = pending.pop(pipe)
                try:
                    error = pipe.recv()
                except (EOFError, OSError) as exc:
                    raise RuntimeError(f"RAM preload reader exited while reading {key}") from exc
                if error:
                    raise RuntimeError(f"RAM preload failed for {key}: {error}")
                progress(key)
                dispatch(pipe)
        for process, _ in children:
            process.join(timeout=5)
            if process.exitcode != 0:
                raise RuntimeError(f"RAM preload reader {process.pid} failed to exit cleanly: {process.exitcode}")
    finally:
        for process, pipe in children:
            pipe.close()
            if process.is_alive():
                process.kill()
        for process, _ in children:
            process.join(timeout=5)
            if process.exitcode is not None:
                process.close()


class AllenRegistry:
    def __init__(self, path="configs/data_registry.json", root=None):
        self.config = json.loads(resolve_path(path).read_text())
        if self.config["schema_version"] != 1:
            raise ValueError("Unsupported dataset registry version")
        self.root = Path(root or self.config["root"]).expanduser().resolve()
        self._indexed_windows = os.environ.get("NUCLR_INDEXED_WINDOWS") == "1"
        self._indexed_sessions = set()
        self.verified_indexed_windows = 0
        self._ram_windows = {}
        self.verified_ram_windows = 0

    @property
    def indexed_session_count(self):
        """Number of distinct described sessions with a usable index table."""
        return len(self._indexed_sessions)

    def spec(self, dataset_id):
        return self.config["datasets"][dataset_id]

    def directory(self, dataset_id):
        return (self.root / self.spec(dataset_id)["directory"]).resolve()

    def sessions(self, dataset_id):
        directory = self.directory(dataset_id)
        sessions = [p.stem for folder in self.spec(dataset_id).get("subdirectories", ["."])
                    for p in (directory / folder).glob("*.h5")]
        if len(set(sessions)) != len(sessions):
            raise ValueError(f"Duplicate session IDs across source folders: {dataset_id}")
        overrides = self.spec(dataset_id).get("session_paths", {})
        for session_id in overrides:
            self.path(dataset_id, session_id)
        return sorted(set(sessions).union(overrides))

    def path(self, dataset_id, session_id):
        session_id = str(session_id)
        spec = self.spec(dataset_id)
        id_format = spec.get("session_id_format", "numeric")
        if id_format == "uuid":
            try:
                valid = str(UUID(session_id)) == session_id
            except ValueError:
                valid = False
            if not valid:
                raise ValueError("IBL session IDs must be canonical UUIDs")
        elif id_format == "steinmetz_probe":
            if not re.fullmatch(r"[a-z]+_[0-9]{8}_p[0-9]+", session_id):
                raise ValueError("Expected a Steinmetz probe ID like cori_20161214_p0")
        elif id_format == "numeric":
            if not session_id.isdigit():
                raise ValueError("Allen session IDs must be numeric")
        else:
            raise ValueError(f"Unsupported session ID format: {id_format}")
        # Resolve before touching the normal source. Never fall back to a known
        # damaged recording when its registered replacement is unavailable.
        overrides = spec.get("session_paths", {})
        if session_id in overrides:
            path = Path(overrides[session_id])
            if not path.is_absolute() or path.name != session_id + ".h5":
                raise ValueError(f"Invalid replacement path for {dataset_id}/{session_id}: {path}")
            if not path.is_file():
                raise FileNotFoundError(f"Missing registered replacement for {dataset_id}/{session_id}: {path}")
            return path
        directory = self.directory(dataset_id)
        if "subdirectories" not in spec:
            return directory / (session_id + ".h5")
        candidates = [directory / folder / (session_id + ".h5")
                      for folder in spec["subdirectories"]]
        matches = [path for path in candidates if path.is_file()]
        if not matches:
            raise FileNotFoundError(f"Missing {dataset_id} session: {session_id}")
        if len(matches) != 1:
            raise ValueError(f"Duplicate session across source folders: {session_id}")
        return matches[0]

    def fingerprint(self, dataset_id, sessions, mode="stat"):
        if mode not in ("stat", "sha256"):
            raise ValueError("fingerprint must be stat or sha256")
        files = []
        for session in sorted(sessions):
            path = self.path(dataset_id, session).resolve(strict=True)
            st = path.stat()
            record = {"session_id": session, "path": str(path), "size": st.st_size,
                      "mtime_ns": st.st_mtime_ns}
            if mode == "sha256":
                record["sha256"] = file_digest(path)
            cache = self.spec(dataset_id).get("stimulus_epochs_cache")
            if cache:
                sidecar = resolve_path(cache) / f"{session}.json"
                record["stimulus_epochs_sidecar_sha256"] = file_digest(sidecar)
            files.append(record)
        return {"dataset_id": dataset_id, "spec": self.spec(dataset_id),
                "fingerprint_mode": mode, "files": files}

    def stimulus_epochs(self, source, spec, session_id):
        """Read native epochs or a verified sidecar without modifying shared data."""
        if "stimulus_epochs" in source:
            return source["stimulus_epochs"]
        cache = spec.get("stimulus_epochs_cache")
        if not cache:
            raise ValueError(f"Missing stimulus_epochs for session {session_id}; provide verified metadata")
        from .allen_metadata import local_stimulus_digest, validate_epochs
        record = json.loads((resolve_path(cache) / f"{session_id}.json").read_text())
        if (str(record["session_id"]) != str(session_id)
                or text(source["session"].attrs["id"]) != str(session_id)
                or record["local_stimulus_sha256"] != local_stimulus_digest(source)):
            raise ValueError(f"Stimulus sidecar does not match source session {session_id}")
        validate_epochs(record["epochs"])
        return {key: np.array([row[key] for row in record["epochs"]])
                for key in ("start", "end", "type")}

    def describe(self, dataset_id, session_id):
        spec = self.spec(dataset_id)
        with h5py.File(self.path(dataset_id, session_id), "r") as f:
            local_ids = np.array([text(x) for x in f["units/id"][:]])
            if len(set(local_ids)) != len(local_ids):
                raise ValueError("Duplicate local unit IDs")
            if spec["probe_key"] == "unit_id_prefix":
                pieces = [x.split("/") for x in local_ids]
                if not all(len(x) == 3 and all(y.isdigit() for y in x) for x in pieces):
                    raise ValueError("Expected Visual Coding probe/channel/unit IDs")
                probes = np.array([x[0] for x in pieces])
            else:
                probes = np.array([text(x) for x in f["units/" + spec["probe_key"]][:]])
            regions = [text(x) for x in f["units/" + spec["region_key"]][:]]
            if len(probes) != len(local_ids) or len(regions) != len(local_ids):
                raise ValueError("Unit metadata lengths do not match")
            extra_metadata = {
                key: f["units/" + key][:]
                for key in ("optotagged_cell_type", "optotagging_cre_positive", "quality", "type", "qc_neural")
                if "units/" + key in f
            }
            subject_id = text(f["subject"].attrs["id"])
            subject_uid = namespace(spec.get("subject_namespace", "allen"), subject_id)
            # A stable sort preserves original order within each probe.
            order = np.argsort(probes, kind="stable")
            probe_qc = spec.get("probe_qc", "source")
            if probe_qc not in ("source", "exclude_fail"):
                raise ValueError(f"Unknown probe_qc policy: {probe_qc}")
            if probe_qc == "exclude_fail":
                if "qc_neural" not in extra_metadata:
                    raise ValueError(f"Missing units/qc_neural for {dataset_id}/{session_id}")
                labels = np.asarray([text(x) for x in extra_metadata["qc_neural"]])
                if labels.shape != probes.shape or not np.isin(labels, ["PASS", "WARNING", "FAIL"]).all():
                    raise ValueError(f"Invalid neural QC labels for {dataset_id}/{session_id}")
                # QC is a probe property. Reject inconsistent annotations rather
                # than retaining part of a failed probe.
                for probe in np.unique(probes):
                    if len(set(labels[probes == probe])) != 1:
                        raise ValueError(f"Inconsistent neural QC labels for probe {probe}")
                order = order[labels[order] != "FAIL"]
            if "unit_regions" in spec:
                allowed = spec["unit_regions"]
                if (not isinstance(allowed, list) or not allowed
                        or any(not isinstance(region, str) or not region for region in allowed)
                        or len(set(allowed)) != len(allowed)):
                    raise ValueError("unit_regions must be a nonempty list of unique region acronyms")
                order = order[np.isin(np.asarray(regions)[order], allowed)]
            rows = []
            for i in order:
                row = {"dataset_id": dataset_id, "session_id": str(session_id),
                       "session_uid": namespace(dataset_id, session_id),
                       "subject_id": subject_id, "subject_uid": subject_uid,
                       "unit_id": local_ids[i], "unit_uid": namespace(dataset_id, session_id, local_ids[i]),
                       "probe_id": probes[i], "probe_uid": namespace(dataset_id, session_id, probes[i]),
                       "brain_region": regions[i]}
                for key, values in extra_metadata.items():
                    row[key] = text(values[i])
                # Keep the original annotation alongside the display label.
                # 'wt' is a fallback in this preprocessing, not a cell type.
                annotation = row.get("optotagged_cell_type")
                row["cell_type"] = None if annotation in (None, "", "wt") else annotation
                rows.append(row)
            starts, ends = f[spec["domain"] + "/start"][:], f[spec["domain"] + "/end"][:]
            spike_start = float(f["spikes/domain/start"][0])
            spike_end = float(f["spikes/domain/end"][-1])
            intervals = sorted((max(float(a), spike_start), min(float(b), spike_end))
                               for a, b in zip(starts, ends) if max(a, spike_start) < min(b, spike_end))
            if "stimulus_types" in spec:
                stimulus_types = spec["stimulus_types"]
                if (not isinstance(stimulus_types, list) or not stimulus_types
                        or any(not isinstance(value, str) or not value for value in stimulus_types)):
                    raise ValueError("stimulus_types must be a nonempty list of stimulus labels")
                epochs = self.stimulus_epochs(f, spec, session_id)
                stimulus_intervals = [(float(a), float(b))
                                      for a, b, label in zip(epochs["start"][:], epochs["end"][:], epochs["type"][:])
                                      if text(label) in stimulus_types]
                # Keep recording gaps and stimulus boundaries: a window must fit in both.
                intervals = sorted((max(a, c), min(b, d))
                                   for a, b in intervals for c, d in stimulus_intervals
                                   if max(a, c) < min(b, d))
            if any(a < previous_end for (_, previous_end), (a, _) in zip(intervals, intervals[1:])):
                raise ValueError("Sampling intervals overlap")
            if "optotagging" in spec:
                exclusion = spec["optotagging"]
                sources = {"interval_path", "intervals_by_session"} & exclusion.keys()
                if len(sources) != 1:
                    raise ValueError("optotagging requires exactly one interval source")
                if "interval_path" in sources:
                    path = exclusion["interval_path"]
                    if path not in f:
                        raise ValueError(f"Missing optotagging intervals: {path}")
                    starts, ends = f[path + "/start"][:], f[path + "/end"][:]
                    if starts.ndim != 1 or ends.shape != starts.shape:
                        raise ValueError("Invalid optotagging interval arrays")
                    excluded = np.column_stack((starts, ends))
                else:
                    by_session = exclusion["intervals_by_session"]
                    if str(session_id) in exclusion.get("end_at_last_stimulus_sessions", []):
                        if str(session_id) in by_session:
                            raise ValueError("Conflicting optotagging timing and stimulus-end fallback")
                        # Allen tagging follows visual stimulation. For explicitly listed
                        # sessions without timings, discard the uncertain recording tail.
                        stimulus_ends = self.stimulus_epochs(f, spec, session_id)["end"][:]
                        if not len(stimulus_ends) or not np.isfinite(stimulus_ends).all():
                            raise ValueError("Missing finite stimulus end for optotagging exclusion")
                        cutoff = float(stimulus_ends.max())
                        intervals = [(a, min(b, cutoff)) for a, b in intervals if a < cutoff]
                        excluded = np.empty((0, 2))
                    else:
                        if str(session_id) not in by_session:
                            raise ValueError(f"Missing optotagging intervals for session {session_id}")
                        excluded = np.asarray(by_session[str(session_id)], dtype=float)
                        if excluded.shape == (0,):
                            excluded = excluded.reshape(0, 2)
                if (excluded.ndim != 2 or excluded.shape[1] != 2
                        or not np.isfinite(excluded).all()
                        or np.any(excluded[:, 1] <= excluded[:, 0])):
                    raise ValueError("Optotagging intervals must have finite, increasing bounds")
                # Exclude the complete tagging blocks, including time between pulses.
                # Splitting the domain also constrains the second contrastive view.
                for start, end in excluded:
                    remaining = []
                    for a, b in intervals:
                        if b <= start or a >= end:
                            remaining.append((a, b))
                        else:
                            if a < start:
                                remaining.append((a, float(start)))
                            if end < b:
                                remaining.append((float(end), b))
                    intervals = remaining
            desc = {"rows": rows, "order": order, "source_unit_count": len(local_ids), "intervals": intervals,
                    "subject_id": subject_id, "subject_uid": subject_uid,
                    "num_spikes": len(f["spikes/timestamps"])}
            if self._indexed_windows:
                index = _read_window_index(f, spike_start, desc["num_spikes"])
                if index is not None:
                    # Unused session descriptions can release their tables.
                    desc["_window_index"] = index
                    self._indexed_sessions.add((dataset_id, str(session_id)))
            return desc

    def preload_windows(self, recordings, max_bytes=120 * 2**30, *, workers=1):
        """Cache just the selected recordings before forking read-only loader workers.

        The byte limit applies to the retained arrays. Only small slices of the
        original unit indices are staged while validating their compact dtype.
        On Linux, workers > 1 uses forked, CPU-only readers and shared RAM.
        """
        if self._ram_windows:
            raise RuntimeError("Spike windows have already been preloaded")
        if not recordings or not isinstance(max_bytes, int) or max_bytes <= 0:
            raise ValueError("Specify selected recordings and a positive byte limit")
        if type(workers) is not int or workers < 1:
            raise ValueError("workers must be a positive integer")
        if workers > 1 and sys.platform != "linux":
            raise ValueError("Parallel RAM preload requires Linux fork")
        started = time.monotonic()
        plan, dtypes = {}, {}
        events = required = 0
        # Validate the entire selection and budget before allocating any payload.
        for dataset, session, desc in recordings.values():
            key = (dataset, str(session))
            if key in plan:
                raise ValueError(f"Repeated recording: {key}")
            path = self.path(*key)
            n = int(desc["num_spikes"])
            with h5py.File(path, "r") as source:
                ts, ids = source["spikes/timestamps"], source["spikes/unit_index"]
                if (ts.shape != (n,) or ids.shape != (n,) or ts.dtype.kind not in "fiu"
                        or ids.dtype.kind not in "iu" or max(ts.dtype.itemsize, ids.dtype.itemsize) > 8):
                    raise ValueError(f"Unexpected spike arrays for {key}")
                plan[key] = (path, desc, n, ts.dtype, ids.dtype)
                dtypes[ts.dtype.str] = dtypes.get(ts.dtype.str, 0) + 1
                required += n * (ts.dtype.itemsize + np.dtype(np.uint16).itemsize)
                events += n
        if required > max_bytes:
            raise MemoryError(f"Spike arrays need {required} bytes, above limit {max_bytes}")
        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            for line in meminfo.read_text().splitlines():
                if line.startswith("MemAvailable:") and required > int(line.split()[1]) * 1024:
                    raise MemoryError(f"Spike arrays need {required} bytes, above available host RAM")

        completed = loaded = 0
        last_report = started

        def progress(key):
            nonlocal completed, loaded, last_report
            completed += 1
            _, _, n, dtype, _ = plan[key]
            loaded += n * (dtype.itemsize + 2)
            now = time.monotonic()
            if completed == len(plan) or completed % 50 == 0 or now - last_report >= 15:
                print(f"Preloaded {completed}/{len(plan)} recordings into RAM "
                      f"({loaded / 2**30:.2f}/{required / 2**30:.2f} GiB) in {now - started:.1f}s", flush=True)
                last_report = now

        if workers == 1:
            cache = {}
            for key, entry in plan.items():
                _, desc, n, dtype, _ = entry
                times, indices = np.empty(n, dtype=dtype), np.empty(n, dtype=np.uint16)
                _read_spikes(key, entry, times, indices)
                cache[key] = (desc, times, indices)
                progress(key)
        else:
            if h5py.h5f.get_obj_count(types=h5py.h5f.OBJ_FILE):
                raise RuntimeError("Close HDF5 files before forking RAM preload readers")
            cache = _shared_spikes(plan, required)
            try:
                _parallel_preload(plan, cache, workers, progress)
            except BaseException:
                cache.clear()
                raise
        for _, times, indices in cache.values():
            times.flags.writeable = indices.flags.writeable = False
        self._ram_windows = cache
        return dict(sessions=len(cache), events=events, bytes=required, max_bytes=max_bytes,
                    timestamp_dtypes=dtypes, seconds=time.monotonic() - started, workers=min(workers, len(plan)))

    def _disk_window(self, dataset_id, session_id, start, end, desc):
        with h5py.File(self.path(dataset_id, session_id), "r") as f:
            ts = f["spikes/timestamps"]
            index = desc.get("_window_index") if self._indexed_windows else None
            indexed = _indexed_window(ts, start, end, index) if index is not None else None
            if indexed is None:
                lo, hi = lower_bound(ts, start), lower_bound(ts, end)
                raw = ts[lo:hi]
            else:
                lo, hi, raw = indexed
                if os.environ.get("NUCLR_VERIFY_INDEXED_WINDOWS") == "1":
                    expected = lower_bound(ts, start), lower_bound(ts, end)
                    if (lo, hi) != expected:
                        raise AssertionError(f"{dataset_id}/{session_id} [{start}, {end}): "
                                             f"indexed {(lo, hi)} != original {expected}")
                    self.verified_indexed_windows += 1
            return raw, f["spikes/unit_index"][lo:hi].astype(np.int64)

    def window(self, dataset_id, session_id, start, end, description=None):
        cached = self._ram_windows.get((dataset_id, str(session_id)))
        desc = description or (cached[0] if cached is not None else self.describe(dataset_id, session_id))
        if not (np.isfinite(start) and np.isfinite(end) and end > start):
            raise ValueError("Window bounds must be finite and increasing")
        if not any(a <= start and end <= b for a, b in desc["intervals"]):
            raise ValueError("Window crosses a gap or leaves the selected domain")
        if cached is None:
            raw, original_indices = self._disk_window(dataset_id, session_id, start, end, desc)
        else:
            _, times, indices = cached
            lo, hi = lower_bound(times, start), lower_bound(times, end)
            raw, original_indices = times[lo:hi], indices[lo:hi]
            if os.environ.get("NUCLR_VERIFY_INDEXED_WINDOWS") == "1":
                with h5py.File(self.path(dataset_id, session_id), "r") as f:
                    ts = f["spikes/timestamps"]
                    expected = lower_bound(ts, start), lower_bound(ts, end)
                    if ((lo, hi) != expected or not np.array_equal(raw, ts[lo:hi])
                            or not np.array_equal(original_indices, f["spikes/unit_index"][lo:hi])):
                        raise AssertionError(f"RAM window differs from {dataset_id}/{session_id} [{start}, {end})")
                self.verified_ram_windows += 1
        timestamps = raw - start
        if len(original_indices) and (original_indices.min() < 0 or original_indices.max() >= desc["source_unit_count"]):
            raise ValueError("Spike unit index is outside the unit table")
        # Excluded source neurons map to -1; retained neurons keep probe-sorted indices.
        inverse = np.full(desc["source_unit_count"], -1, dtype=np.int64)
        inverse[desc["order"]] = np.arange(len(desc["order"]))
        mapped_indices = inverse[original_indices]
        retained = mapped_indices >= 0
        return SimpleNamespace(
            units=UnitTable(np.array([r["unit_uid"] for r in desc["rows"]]),
                            np.array([r["probe_uid"] for r in desc["rows"]])),
            spikes=SpikeTable(timestamps[retained], mapped_indices[retained]),
        )


def windows(intervals, duration, step, limit=None, cover_end=False):
    if not (np.isfinite(duration) and np.isfinite(step) and duration > 0 and step > 0):
        raise ValueError("Window duration and step must be positive and finite")
    if limit is not None and (not isinstance(limit, int) or limit <= 0):
        raise ValueError("Window limit must be a positive integer or null")
    count = 0
    for start, end in intervals:
        steps = max(0, int(np.floor((end - start - duration) / step)) + 1)
        for i in range(steps):
            a = start + i * step
            yield a, a + duration
            count += 1
            if limit is not None and count >= limit:
                return
        # Match SequentialFixedWindowSampler's final full window at the boundary.
        if cover_end and steps and start + (steps - 1) * step + duration < end:
            yield end - duration, end
            count += 1
            if limit is not None and count >= limit:
                return
