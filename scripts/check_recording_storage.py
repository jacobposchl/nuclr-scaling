"""Check HDF5 allocation, sparse extents and auxiliary time arrays without changing recordings."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import argparse
import errno
import json
import math
import os
from pathlib import Path
import zipfile

import h5py
import numpy as np

from scripts.audit_recording_integrity import stamp
from src.artifacts.store import file_digest, write_json


def sparse_extents(path):
    """SEEK_HOLE can miss explicitly written zeros. Treat this only as a positive test."""
    size = path.stat().st_size
    holes = []
    with path.open("rb", buffering=0) as stream:
        fd = stream.fileno()
        pos = 0
        while pos < size:
            try:
                pos = os.lseek(fd, pos, os.SEEK_HOLE)
                if pos >= size:
                    break
                end = os.lseek(fd, pos, os.SEEK_DATA)
            except OSError as exc:
                if exc.errno in (errno.EINVAL, errno.ENOTSUP):
                    return None
                if exc.errno != errno.ENXIO:
                    raise
                end = size
            if end <= pos:
                raise ValueError("No progress for sparse extent")
            holes.append((pos, end))
            pos = end
    return holes


def scan(r):
    path = Path(r["path"])
    if stamp(path) != {k:r[k] for k in ("size","mtime_ns")}:
        raise ValueError(f"Changed source {path}")
    holes = sparse_extents(path)
    counts = Counter()
    findings = []
    core = {}
    with h5py.File(path,"r") as f:
        def visit(key, obj):
            if not isinstance(obj,h5py.Dataset):
                return
            counts["datasets"] += 1
            if not obj.size:
                counts["empty"] += 1
                return
            status = obj.id.get_space_status()
            stored = int(obj.id.get_storage_size())
            offset = obj.id.get_offset()
            result = dict(key=key, shape=list(obj.shape), dtype=str(obj.dtype),
                          logical_bytes=int(obj.nbytes), stored=stored, offset=offset,
                          allocated=status==h5py.h5d.SPACE_STATUS_ALLOCATED)
            flags = []
            if obj.chunks:
                counts["chunked"] += 1
                required = math.prod((d+c-1)//c for d,c in zip(obj.shape,obj.chunks))
                actual = obj.id.get_num_chunks()
                result.update(chunks=actual, expected_chunks=required)
                if actual != required:
                    flags.append("chunk_count")
            elif offset is not None:
                counts["contiguous"] += 1
                if stored!=obj.nbytes and not obj.dtype.hasobject:
                    flags.append("size")
                if offset+stored > r["size"]:
                    flags.append("past_file")
                missing = sum(max(0,min(offset+stored,b)-max(offset,a)) for a,b in holes or [])
                result["hole_bytes"] = missing
                if missing:
                    flags.append("sparse")
            if status == h5py.h5d.SPACE_STATUS_NOT_ALLOCATED or stored==0:
                flags.append("unallocated")
            elif status == h5py.h5d.SPACE_STATUS_PART_ALLOCATED:
                flags.append("partial")
            if key in ("spikes/timestamps","spikes/unit_index","spikes/timestamp_indices_1s"):
                core[key] = result
            elif obj.ndim==1 and obj.dtype.kind in "fiu" and key.endswith(("/timestamps","/start","/end")):
                counts["time_vectors"] += 1
                x = obj[:]
                if not np.isfinite(x).all():
                    flags.append("nonfinite")
                if key.endswith("/timestamps") and len(x)>1:
                    counts["timestamp_vectors"] += 1
                    if (x[1:]<x[:-1]).any():
                        flags.append("decrease")
                    if x.min()==x.max():
                        flags.append("constant")
                if key.endswith("/start") and "end" in obj.parent:
                    y = obj.parent["end"][:]
                    counts["interval_pairs"] += 1
                    if y.shape!=x.shape:
                        flags.append("interval_shape")
                    elif (y<x).any():
                        flags.append("negative_duration")
                        result["negative_intervals"]=int((y<x).sum())
            if flags:
                findings.append(dict(result,flags=flags))
        f.visititems(visit)
    if counts["datasets"]!=r["hdf_datasets"] or len(core)!=3 or stamp(path)["mtime_ns"]!=r["mtime_ns"]:
        raise ValueError(f"Changed inventory {path}")
    return dict(dataset=r["dataset"],session=r["session"],counts=dict(counts),findings=findings,
                core=core,holes=None if holes is None else len(holes),
                sparse_bytes=sum(b-a for a,b in holes or []))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--audit",required=True,type=Path)
    p.add_argument("--audit-id",required=True)
    p.add_argument("--workers",type=int,default=4)
    args = p.parse_args()
    if file_digest(args.audit)!=args.audit_id:
        raise ValueError("Audit digest mismatch")
    with zipfile.ZipFile(args.audit) as z:
        rows = json.loads(z.read("audit.json"))
    out = args.output
    out.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(scan,rows))
    print("Sessions",len(results),"findings",Counter(flag for r in results for q in r["findings"] for flag in q["flags"]))
    write_json(out/"storage.json",dict(audit=args.audit_id,script=file_digest(__file__),results=results))
    path = out/"storage.zip"
    with zipfile.ZipFile(path,"w",compression=zipfile.ZIP_DEFLATED) as z:
        z.write(out/"storage.json","storage.json")
    outputs=[dict(versionId=file_digest(path),path=path.name,kind="analysis")]
    try:
        from eden_compute.manifest import write_manifest
    except ImportError:
        write_json(out/"eden-artifacts.json",dict(inputs=[],outputs=outputs))
    else:
        write_manifest(inputs=[],outputs=outputs,output_dir=out)
    print("Checked",len(results),outputs,flush=True)


if __name__=="__main__":
    main()
