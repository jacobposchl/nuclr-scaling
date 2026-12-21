"""Audit NuCLR workstation sources in place. All recording handles are read-only."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import traceback
import zipfile

import h5py
import numpy as np

from src.artifacts.store import file_digest, write_json
from src.datasets.allen_sessions import AllenRegistry, windows, text

REG = Path("configs/registries/allen_full_non_opto_ibl.json")
FULL = Path("configs/splits/allen_full_non_opto_ibl_all.json")
IND = Path("configs/splits/allen_ibl_inductive_pretrain_probe_qc.json")
NAMES = dict(allen_visual_behavior="VB", allen_visual_coding="VC", ibl_brain_wide_bench_2026="IBL")
CHUNK = 1_000_000


def partitions(path):
    result = {}
    for split, groups in json.loads(path.read_text())["partitions"].items():
        for group in groups:
            for sid in group["sessions"]:
                k = group["dataset_id"], str(sid)
                if k in result:
                    raise ValueError(f"Duplicate {k}")
                result[k] = split
    return result


def inventory():
    full, ind = partitions(FULL), partitions(IND)
    if not set(ind) <= set(full):
        raise ValueError("Unexpected inductive sessions")
    reg = AllenRegistry(REG)
    todo = []
    for ds in NAMES:
        root = reg.directory(ds)
        files = sorted(p for p in root.rglob("*") if p.suffix.lower() in (".h5", ".hdf5"))
        found = {p.stem for p in files}
        for p in files:
            sid = p.stem
            split = ind.get((ds, sid), "outside_inductive")
            todo.append((ds, sid, str(p), split, (ds, sid) in full))
        for _, sid in sorted((d, s) for d, s in full if d == ds and s not in found):
            todo.append((ds, sid, "", ind.get((ds, sid), "outside_inductive"), True))
    return todo


def stamp(p):
    info = p.stat()
    return dict(size=info.st_size, mtime_ns=info.st_mtime_ns)


def read_vector(ds, floating):
    if ds.ndim != 1 or ds.dtype.kind not in ("f" if floating else "iu"):
        raise ValueError(f"Unexpected vector format: {ds.name} {ds.shape} {ds.dtype}")
    return ds[:]


def spans(group):
    a, b = group["start"][:], group["end"][:]
    if not (a.ndim == 1 and a.shape == b.shape and len(a) and
            np.isfinite(a).all() and np.isfinite(b).all() and (b > a).all() and
            (a[1:] >= b[:-1]).all()):
        raise ValueError(f"Invalid intervals {group.name}")
    return [(float(x), float(y)) for x, y in zip(a, b)]


def count_runs(x, length=128):
    """Detect suspicious contiguous constant stretches, even across block boundaries."""
    longest = 0
    for start in range(0, len(x), CHUNK):
        chunk = x[max(0, start-length):start+CHUNK]
        if len(chunk) <= length:
            continue
        eq = chunk[1:] == chunk[:-1]
        block = length // 2
        if not eq[:len(eq)//block*block].reshape(-1, block).all(axis=1).any():
            continue
        changes = np.flatnonzero(~eq)+1
        longest = max(longest, int(np.diff(np.r_[0, changes, len(chunk)]).max()))
    return longest if longest >= length else 0


def inspect_arrays(f, r):
    # Inspect every auxiliary dataset as well as every spike time and index.
    # NaNs and zeroes in secondary channels are reported, not automatically called damage.
    secondary, total = {}, [0]
    def visit(key, obj):
        if not isinstance(obj, h5py.Dataset):
            return
        total[0] += 1
        if key in ("spikes/timestamps", "spikes/unit_index"):
            return
        if obj.shape is None or not obj.shape:
            obj[()]
            return
        rows = max(1, min(CHUNK, 16_000_000 // max(1, int(np.prod(obj.shape[1:])) * obj.dtype.itemsize)))
        zero = nonfinite = 0
        numeric = obj.dtype.kind in "fiu"
        seen = key.startswith("spikes/") or key.endswith("/timestamps")
        for i in range(0, len(obj), rows):
            z = obj[i:i+rows]
            if numeric and seen:
                zero += int(z.size - np.count_nonzero(z))
                if z.dtype.kind == "f":
                    nonfinite += int(z.size - np.isfinite(z).sum())
        if seen and numeric and (nonfinite or (obj.size > 1 and zero == obj.size)):
            secondary[key] = dict(values=int(obj.size), zeros=zero, nonfinite=nonfinite)
        if key.startswith("spikes/") and key.count("/") == 1 and key != "spikes/timestamp_indices_1s":
            if len(obj) != r["events"]:
                r["errors"].append("length:"+key)
    f.visititems(visit)
    r.update(hdf_datasets=total[0], secondary=secondary)


def check_times(f, t, r):
    domains = spans(f["spikes/domain"])
    spans(f["domain"])
    lo, hi = domains[0][0], domains[-1][1]
    nonfinite = zeros = drops = outside = 0
    gap = 0.
    for i in range(0, len(t), CHUNK):
        part = t[i:i+CHUNK]
        nonfinite += int(len(part)-np.isfinite(part).sum())
        zeros += int(len(part)-np.count_nonzero(part))
        outside += int(((part < lo-1e-7) | (part > hi+1e-7)).sum())
        dif = np.diff(t[max(0, i-1):i+CHUNK])
        if dif.size:
            drops += int((dif < 0).sum())
            gap = max(gap, float(dif.max()))
    r.update(start_s=lo, end_s=hi, nonfinite=nonfinite, zero_times=zeros, decreases=drops,
             outside_domain=outside, largest_gap_s=gap if np.isfinite(gap) else None)
    for issue, val in [("nonfinite_time", nonfinite), ("out_of_order", drops),
                       ("outside_spike_domain", outside)]:
        if val:
            r["errors"].append(issue)
    if not len(t):
        r["errors"].append("no_spikes")
        return False
    if nonfinite:
        return False
    r.update(min_time=float(t.min()), max_time=float(t.max()))
    if r["min_time"] == r["max_time"]:
        r["errors"].append("constant_timestamps")
    if drops:
        return False
    if len(domains) > 1:
        off = len(t) - sum(int(np.searchsorted(t, b, "right") - np.searchsorted(t, a)) for a,b in domains)
        r["outside_intervals"] = off
        if off:
            r["warnings"].append("domain_gaps")
    index = read_vector(f["spikes/timestamp_indices_1s"], False).astype(np.int64)
    if len(index) < 2 or index[0] != 0 or index[-1] != len(t) or (np.diff(index) < 0).any():
        r["warnings"].append("time_index_bounds")
    expected = np.searchsorted(t, lo + np.arange(len(index)), side="left")
    delta = np.abs(index-expected)
    r.update(index_size=len(index), index_expected=int(np.ceil(hi-lo))+1,
             index_mismatches=int(np.count_nonzero(delta)),
             index_max_difference=int(delta.max(initial=0)))
    if len(index) != r["index_expected"] or r["index_mismatches"]:
        r["warnings"].append("check_1s_index")
    return True


def inspect_units(f, uid, r):
    ids = [text(x) for x in f["units/id"][:]]
    n = len(ids)
    r["units"] = n
    if not n or len(set(ids)) != n or any(not x.strip() for x in ids):
        r["errors"].append("unit_identifiers")
    for k, obj in f["units"].items():
        if isinstance(obj, h5py.Dataset) and obj.shape and len(obj) != n:
            r["warnings"].append("unit_length:"+k)
    if len(uid) != r["events"]:
        r["errors"].append("mismatched_event_lengths")
    if not n or (len(uid) and (uid.min() < 0 or uid.max() >= n)):
        r["errors"].append("invalid_unit_index")
        return False
    counts = np.bincount(uid, minlength=n)
    r["silent_units_full"] = int((counts == 0).sum())
    if r["silent_units_full"]:
        r["warnings"].append("unit_no_events")
    for key in ("count", "spike_count"):
        if key in f["units"]:
            ref = f["units/"+key][:].astype(np.int64)
            delta = ref - counts
            r.update(count_key=key, count_mismatches=int(np.count_nonzero(delta)),
                     metadata_count_delta=int(delta.sum()), count_max_error=int(np.abs(delta).max()),
                     underreported=int((delta < 0).sum()), overreported=int((delta > 0).sum()))
            if np.any(delta):
                r["warnings"].append("check_unit_counts")
    return len(uid) == r["events"]


def inspect_windows(f, t, uid, ds, sid, r):
    reg = AllenRegistry(REG)
    if reg.path(ds, sid).resolve() != Path(r["path"]).resolve():
        raise ValueError("Unexpected registry path")
    desc = reg.describe(ds, sid)
    if len(desc["rows"]) != r["units"]:
        raise ValueError("Registry dropped units")
    order = desc["order"]
    probes = np.empty(len(order), dtype=object)
    probes[order] = [row["probe_id"] for row in desc["rows"]]
    masks = {}
    if "qc_neural" in f["units"]:
        qc = np.array([text(x) for x in f["units/qc_neural"][:]])
        r["qc"] = dict(Counter(qc.tolist()))
        for probe in np.unique(probes):
            states = set(qc[probes == probe])
            if not states <= {"PASS", "WARNING", "FAIL"} or len(states) != 1:
                r["warnings"].append("inconsistent_probe_qc")
            masks[probe] = sorted(states)[0]
        if (qc == "FAIL").all() != (r["split"] == "outside_inductive"):
            r["warnings"].append("inductive_qc_membership")
    if any(str(p).strip() in ("", "None", "nan") for p in probes):
        r["errors"].append("missing_probe")
    intervals = desc["intervals"]
    grid = np.array(list(windows(intervals, 20., 10., cover_end=True)))
    if not len(grid):
        r["errors"].append("no_windows")
        return
    limits = np.searchsorted(t, grid)
    population = limits[:, 1]-limits[:, 0]
    r.update(windows=len(grid), empty_windows=int((population == 0).sum()),
             min_window=int(population.min()), median_window=int(np.median(population)))
    if not population.any():
        r["errors"].append("all_windows_empty")
    elif r["empty_windows"]:
        r["warnings"].append("empty_windows")
    # Count each event once in the union of valid intervals. Compute window totals
    # using cumulative counts at boundaries, sharing work on overlapping windows.
    bounds, locations = np.unique(limits.ravel(), return_inverse=True)
    pu, which = np.unique(probes, return_inverse=True)
    uc = np.zeros(len(probes), dtype=np.int64)
    cum = np.zeros((len(bounds), len(pu)), dtype=np.int64)
    for j, (a, b) in enumerate(zip(bounds, bounds[1:]), 1):
        h = np.bincount(uid[a:b], minlength=len(uc))
        cum[j] = cum[j-1]+np.bincount(which, weights=h, minlength=len(pu)).astype(np.int64)
    for a, b in np.searchsorted(t, np.asarray(intervals)):
        uc += np.bincount(uid[a:b], minlength=len(uc))
    win = cum[locations.reshape(limits.shape)[:, 1]]-cum[locations.reshape(limits.shape)[:, 0]]
    np.testing.assert_array_equal(win.sum(1), population)
    r["usable_events"] = int(uc.sum())
    r["silent_units_usable"] = int((uc == 0).sum())
    blocks = {}
    if r["dataset"] == "VC":
        ep = f["stimulus_epochs"]
        epochs = {text(n):(float(a),float(b)) for a,b,n in zip(ep["start"][:],ep["end"][:],ep["type"][:])}
        r["protocol"] = "BO" if "natural_scenes" in epochs else "FC"
        g, h = epochs["gabors"], epochs["flashes"]
        for name, (a, b) in [("gabors",g),("post_gabor",(g[1],h[0])),("flashes",h)]:
            sel = (grid[:, 0]>=a) & (grid[:, 1]<=b)
            if not sel.any():
                r["errors"].append("no_windows:"+name)
            blocks[name] = win[sel].sum(0)
    r["probes"] = []
    for j,p in enumerate(pu):
        mask = which == j
        w = win[:, j]
        record = dict(probe=str(p), qc=masks.get(p,""), units=int(mask.sum()),
                      usable_events=int(uc[mask].sum()), silent_units=int((uc[mask]==0).sum()),
                      empty_windows=int((w==0).sum()), windows=len(w),
                      **{name:int(b[j]) for name,b in blocks.items()})
        r["probes"].append(record)
        if record["usable_events"] == 0:
            r["warnings"].append("empty_probe")
        elif record["empty_windows"]:
            r["warnings"].append("probe_window_gap")
        if any(b[j] == 0 for b in blocks.values()):
            r["warnings"].append("silent_shared_block")
    if masks:
        use = [masks[p] != "FAIL" for p in pu]
        if any(use):
            r["qc_empty_windows"] = int((win[:,use].sum(axis=1)==0).sum())
            if r["qc_empty_windows"]:
                r["warnings"].append("empty_after_qc")


def scan(item):
    ds,sid,path,split,expected = item
    r = dict(dataset=NAMES[ds], session=sid, path=path, split=split, expected=expected,
             errors=[], warnings=[])
    try:
        if not path:
            raise FileNotFoundError(sid)
        p = Path(path)
        start = stamp(p)
        r.update(start, sha256=file_digest(p))
        if not expected:
            r["warnings"].append("extra_file")
        if ds.startswith("ibl") and p.parent.name != ("eval" if split=="eval" else "pretrain"):
            r["warnings"].append("split_folder")
        with h5py.File(p, "r") as f:
            subject = text(f["subject"].attrs["id"])
            r["subject"] = subject
            if not subject or text(f["session"].attrs["id"]) != sid:
                r["errors"].append("session_identity")
            t = read_vector(f["spikes/timestamps"], True)
            u = read_vector(f["spikes/unit_index"], False).astype(np.int64, copy=False)
            r.update(events=len(t), time_digest=hashlib.sha256(t).hexdigest(),
                     index_digest=hashlib.sha256(u).hexdigest())
            for k,v in (("times",t),("units",u)):
                r["constant_run_"+k] = count_runs(v)
                if r["constant_run_"+k]:
                    r["warnings"].append("repeated_"+k)
            timing = check_times(f,t,r)
            units = inspect_units(f,u,r)
            if timing and units:
                inspect_windows(f,t,u,ds,sid,r)
            del t,u
            inspect_arrays(f,r)
        if stamp(p) != start:
            r["errors"].append("source_changed")
    except Exception:
        r["errors"].append("incomplete")
        r["exception"] = traceback.format_exc(limit=4)
    r["warnings"] = sorted(set(r["warnings"]))
    return r


def save_csv(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=6)
    cfg = ap.parse_args()
    out = cfg.output
    out.mkdir(exist_ok=True, parents=True)
    tasks = inventory()
    tasks.sort(key=lambda t: (t[1] != "816200189", t[0], t[1]))
    print("Inventory", Counter(NAMES[t[0]] for t in tasks), flush=True)
    write_json(out/"configuration.json", dict(script=file_digest(__file__), workers=cfg.workers,
               registry=file_digest(REG), all_split=file_digest(FULL), inductive_split=file_digest(IND),
               window_s=20, stride_s=10, cover_end=True, numpy=np.__version__, h5py=h5py.__version__))
    reports = []
    with ProcessPoolExecutor(cfg.workers) as pool, (out/"progress.jsonl").open("w") as stream:
        for i,r in enumerate(pool.map(scan, tasks),1):
            reports.append(r)
            print(json.dumps(r,allow_nan=False),file=stream,flush=True)
            if i<=3 or i%40==0 or r["errors"]:
                print(i,r["dataset"],r["session"],r["errors"],r["warnings"],
                      r.get("exception","")[-225:],flush=True)
    for key in ("path","sha256","time_digest","index_digest"):
        counts = Counter(r[key] for r in reports if r.get(key))
        for r in reports:
            if counts[r.get(key)] > 1:
                r["warnings"].append("duplicate_"+key)
    animals = {(r["dataset"],r["subject"]) for r in reports if "subject" in r and r["split"]=="eval"}
    for r in reports:
        if (r["dataset"],r.get("subject")) in animals and r["split"]=="pretrain":
            r["warnings"].append("subject_in_both_splits")
    write_json(out/"audit.json",reports)
    save_csv(out/"sessions.csv",[{k:"|".join(v) if isinstance(v,list) else v for k,v in r.items()
              if k not in ("probes","secondary","qc","exception")} for r in reports])
    save_csv(out/"probes.csv",[dict(dataset=r["dataset"],session=r["session"],split=r["split"],**v)
                              for r in reports for v in r.get("probes",[])])
    print("Errors",Counter(k for r in reports for k in r["errors"]),flush=True)
    print("Review",Counter(k for r in reports for k in r["warnings"]),flush=True)
    path = out/"audit.zip"
    with zipfile.ZipFile(path,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for name in ("configuration.json","audit.json","sessions.csv","probes.csv"):
            z.write(out/name,name)
    outputs = [dict(versionId=file_digest(path), path=path.name, kind="analysis")]
    try:
        from eden_compute.manifest import write_manifest
    except ImportError:
        write_json(out/"eden-artifacts.json",dict(outputs=outputs,inputs=[]))
    else:
        write_manifest(inputs=[], outputs=outputs, output_dir=out)
    print("Report",outputs,flush=True)


if __name__ == "__main__":
    main()
