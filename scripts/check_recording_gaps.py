"""Trace empty 20-second windows at arbitrary starts and verify saved VC unit matches."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import zipfile

import h5py
from numba import njit
import numpy as np

from scripts.audit_recording_integrity import REG, NAMES, save_csv, stamp
from src.artifacts.store import ArtifactStore, file_digest, write_json
from src.datasets.allen_sessions import AllenRegistry

MEANS = "8c8334ec1d7cb0c3cae283205f3720d79605228d92b7bac9cde01587165d3a0e"
BLOCKS = ("gabors", "matched_spontaneous", "flashes")


@njit
def gaps(t, u, ids, retained, intervals, n):
    # Per physical probe plus the whole recording and the retained population.
    result = []
    max_gap = np.zeros(n+2)
    for a,b in intervals:
        last = np.full(n+2, a)
        start = np.searchsorted(t,a)
        end = np.searchsorted(t,b)
        for i in range(start,end):
            p = ids[u[i]]
            for j in (p,n,n+1):
                if j == n+1 and not retained[p]:
                    continue
                gap = t[i]-last[j]
                if gap >= 20.:
                    result.append((j,last[j],t[i],a,b))
                if gap > max_gap[j]:
                    max_gap[j] = gap
                last[j] = t[i]
        for j in range(n+2):
            if j == n+1 and not retained.any():
                continue
            gap = b-last[j]
            if gap >= 20.:
                result.append((j,last[j],b,a,b))
            if gap > max_gap[j]:
                max_gap[j] = gap
    return result,max_gap


def compare_vc(folder, r, desc, t, u, probes):
    sid = r["session"]
    p = folder/f"VC-{sid}.h5"
    meta = p.with_suffix(".json")
    for path in (p,meta):
        if file_digest(path) != FILES[path.name]:
            raise ValueError(f"Changed mean file {sid}")
    info = json.loads(meta.read_text())
    if [w["unit_uid"] for w in info["units"]] != [w["unit_uid"] for w in desc["rows"]]:
        raise ValueError(f"Unit IDs or order differ {sid}")
    order = desc["order"]
    pop = probes[order]
    output = []
    with h5py.File(p,"r") as f:
        means = np.stack([f["joint10"][k][:] for k in BLOCKS])
    identical = ((means[0] == means[1]) & (means[0] == means[2])).all(1)
    unit_counts = np.zeros((3,len(order)),np.int64)
    for k,(a,b) in zip(info["labels"],info["grid"],strict=True):
        if k in BLOCKS:
            at,bt=np.searchsorted(t,[a,b])
            unit_counts[BLOCKS.index(k)] += np.bincount(u[at:bt],minlength=len(order))
    unit_counts = unit_counts[:,order]
    for probe in np.unique(pop):
        sel = pop == probe
        row = next(pr for pr in r["probes"] if pr["probe"] == probe)
        totals = [row[k] for k in ("gabors","post_gabor","flashes")]
        matched = int(identical[sel].sum())
        np.testing.assert_array_equal(unit_counts[:,sel].sum(axis=1),totals)
        inactive = (unit_counts[:,sel]==0).all(axis=0)
        if all(totals) and not matched and not inactive.any():
            continue
        output.append(dict(probe=str(probe), units=int(sel.sum()), repeated_vectors=matched,
                           silent_all=int(inactive.sum()), same_members=bool(np.array_equal(inactive,identical[sel])),
                           block_spike_totals=totals))
    return output


def init(folder, files):
    global FOLDER, FILES
    FOLDER,FILES = folder,files


def check(r):
    sid, name = r["session"], r["dataset"]
    ds = next(k for k,v in NAMES.items() if v == name)
    path = Path(r["path"])
    if stamp(path) != {k:r[k] for k in ("size","mtime_ns")}:
        raise ValueError(f"Changed source {sid}")
    reg = AllenRegistry(REG)
    desc = reg.describe(ds,sid)
    with h5py.File(path,"r") as f:
        t = f["spikes/timestamps"][:]
        u = f["spikes/unit_index"][:].astype(np.int64,copy=False)
        if hashlib.sha256(t).hexdigest()!=r["time_digest"] or hashlib.sha256(u).hexdigest()!=r["index_digest"]:
            raise ValueError(f"Event arrays changed {sid}")
        if r["decreases"] or r["nonfinite"]:
            raise ValueError(f"Unsorted or invalid timestamps {sid}")
        probes = np.empty(len(desc["rows"]),dtype=object)
        probes[desc["order"]] = [w["probe_id"] for w in desc["rows"]]
        pu,ids=np.unique(probes,return_inverse=True)
        qc = {pr["probe"]:pr["qc"] for pr in r["probes"]}
        retained = np.array([qc[p]!="FAIL" for p in pu])
        labels = list(pu)+["@all","@retained"]
        intervals = np.asarray(desc["intervals"],dtype=np.float64)
        segments,maxima=gaps(t,u,ids,retained,intervals,len(pu))
        notes=dict(session=sid,dataset=name,split=r["split"],subject=r["subject"])
        runs = [dict(**notes,probe=str(labels[j]),qc=qc.get(labels[j],""),
                     start_s=float(lo),end_s=float(hi),duration_s=float(hi-lo),
                     empty_start_span_s=float(hi-lo-20),edge="whole" if lo==a and hi==b else
                     "start" if lo==a else "end" if hi==b else "interior")
                for j,lo,hi,a,b in segments]
        vc=compare_vc(FOLDER,r,desc,t,u,probes) if name=="VC" else []
        depth_nan=depth_inf=0
        if "spikes/depth" in r["secondary"]:
            d=f["spikes/depth"][:]
            depth_nan=int(np.isnan(d).sum())
            depth_inf=int(np.isinf(d).sum())
        streak=None
        if r["constant_run_units"]:
            edges=np.r_[0,1+np.flatnonzero(u[1:]!=u[:-1]),len(u)]
            j=int(np.argmax(np.diff(edges)))
            a,b=edges[j],edges[j+1]
            streak=dict(unit_index=int(u[a]),events=int(b-a),start=float(t[a]),end=float(t[b-1]),
                        unique_times=len(np.unique(t[a:b])))
    return dict(**notes,gaps=runs,vc=vc,nan_depth=depth_nan,infinite_depth=depth_inf,
                repeated_unit_run=streak,max_session_gap=float(maxima[-2]),max_probe_gap=float(maxima[:-2].max()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--audit",required=True,type=Path)
    p.add_argument("--audit-id",required=True)
    p.add_argument("--workers",type=int,default=6)
    args=p.parse_args()
    if file_digest(args.audit)!=args.audit_id:
        raise ValueError("Incorrect audit")
    with zipfile.ZipFile(args.audit) as z:
        reports=json.loads(z.read("audit.json"))
        if json.loads(z.read("configuration.json"))["registry"]!=file_digest(REG):
            raise ValueError("Changed registry")
    store=ArtifactStore(args.store)
    folder=store.path("analyses",MEANS)
    files=store.read("analyses",MEANS,verify=False)["files"]
    # Known non-aligned fixture, with start, interior, trailing and excluded probe gaps.
    test,_=gaps(np.array([4.,5.,15.,35.5]),np.array([0,1,0,0]),np.arange(2),
                np.array([True,False]),np.array([[0.,58.]]),2)
    assert sorted((p,b-a) for p,a,b,_,_ in test)==[(0,20.5),(0,22.5),(1,53.),(2,20.5),(2,22.5),(3,20.5),(3,22.5)]
    out=args.output
    out.mkdir(exist_ok=True,parents=True)
    results=[]
    with ProcessPoolExecutor(args.workers,initializer=init,initargs=(folder,files)) as pool:
        for i,r in enumerate(pool.map(check,reports),1):
            results.append(r)
            if i%100==0 or r["vc"]:
                print(i,r["dataset"],r["session"],len(r["gaps"]),r["vc"],flush=True)
    write_json(out/"details.json",dict(results=results,means=MEANS,audit=args.audit_id,script=file_digest(__file__)))
    save_csv(out/"gaps.csv",[g for r in results for g in r["gaps"]])
    path=out/"details.zip"
    with zipfile.ZipFile(path,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for name in ("details.json","gaps.csv"):
            z.write(out/name,name)
    inputs=[dict(collectionId=MEANS,versionId=MEANS)]
    outputs=[dict(versionId=file_digest(path),path=path.name,kind="analysis")]
    try:
        from eden_compute.manifest import write_manifest
    except ImportError:
        write_json(out/"eden-artifacts.json",dict(inputs=inputs,outputs=outputs))
    else:
        write_manifest(inputs=inputs,outputs=outputs,output_dir=out)
    print("Checked",len(results),outputs,flush=True)


if __name__=="__main__":
    main()
