"""Resolve audited probe gaps against the same units in public spike sorting releases."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import re
import traceback
import zipfile

import h5py
import numpy as np

from scripts.audit_recording_integrity import REG, NAMES
from scripts.check_vc_source_timing import AllenRegistry, RemoteNWB, digest, file_digest, text, write_json

AUDIT="428dd284c7eda1d47b310794dc8f0c9c33a5a7a868cd1cdd7bbd617bac8e8cdf"
DETAILS="9a2b1f0e15e57cbb1ae1d85324cc094517468f5e81393da45d059f3ebdaa0176"


def read_results(path,expected,key):
    if file_digest(path)!=expected:
        raise ValueError("Wrong audit version")
    with zipfile.ZipFile(path) as z:
        return json.loads(z.read(key))


def inputs(audit,details):
    meta={x["session"]:x for x in read_results(audit,AUDIT,"audit.json")}
    data=read_results(details,DETAILS,"details.json")
    assert data["audit"]==AUDIT
    result=[]
    for d in data["results"]:
        sid=d["session"]
        if sid=="816200189":
            continue
        gaps=[g for g in d["gaps"] if not g["probe"].startswith("@")]
        if gaps:
            result.append((meta[sid],gaps))
    assert len(result)==23 and sum(len(g) for r,g in result)==67
    return result


def local_file(r):
    ds=next(k for k,v in NAMES.items() if v==r["dataset"])
    path=AllenRegistry(REG).path(ds,r["session"])
    if str(path)!=r["path"] or file_digest(path)!=r["sha256"]:
        raise ValueError(f"Changed recording {path}")
    return path


def local_trains(f,selected):
    units=f["spikes/unit_index"][:].astype(np.int32)
    idx=np.flatnonzero(selected[units])
    times=f["spikes/timestamps"][:][idx]
    which=units[idx]
    end=np.r_[0,np.bincount(which,minlength=len(selected)).cumsum()]
    flat=times[np.argsort(which,kind="stable")]
    return {i:flat[end[i]:end[i+1]] for i in np.flatnonzero(selected)}


def count_gap(t,g):
    # Interior endpoints are actual spikes. Domain starts are inclusive, ends exclusive.
    a=np.searchsorted(t,g["start_s"],side="left" if g["edge"] in ("whole","start") else "right")
    b=np.searchsorted(t,g["end_s"],side="left")
    return int(b-a)


def check_vc(item):
    r,gaps=item
    sid=r["session"]
    path=local_file(r)
    with h5py.File(path,"r") as f:
        url=text(f["stimulus_epochs"].attrs["source_url"])
        if not re.fullmatch(r"https://api\.brain-map\.org/api/v2/well_known_file_download/[0-9]+",url):
            raise ValueError(url)
        ids=[text(s).split("/") for s in f["units/id"][:]]
        affected={g["probe"] for g in gaps}
        local=local_trains(f,np.array([p in affected for p,c,u in ids]))
    with (path.parent/"allen_vc_2019.csv").open(newline="") as handle:
        meta={x["unit_id"]:x for x in csv.DictReader(handle) if x["session_id"]==sid}
    with RemoteNWB(url,max_bytes=1536*1024**2,memory_blocks=16) as stream:
        stream.blocks.clear()
        stream.hashes.clear()
        stream.block_size=2*1024**2
        with h5py.File(stream,"r") as f:
            assert text(f["identifier"][()])==sid
            units=f["units"]
            uid=units["id"][:]
            lookup={str(i):j for j,i in enumerate(uid)}
            assert len(lookup)==len(uid)
            peak=units["peak_channel_id"][:]
            ends=np.r_[0,units["spike_times_index"][:]].astype(np.int64)
            ts=units["spike_times"]
            assert len(ends)==len(uid)+1 and ends[-1]==len(ts) and np.all(np.diff(ends)>=0)
            electrodes=f["general/extracellular_ephys/electrodes"]
            # Assign other clusters to their probe independently of the local unit filters.
            groups={}
            if "group_name" in electrodes:
                groups={int(i):text(n) for i,n in zip(electrodes["id"][:],electrodes["group_name"][:])}
            names={}
            matched={}
            for i in local:
                p,c,u=ids[i]
                row=meta[u]
                j=lookup[u]
                assert (row["probe_id"],int(row["probe_channel_number"]),int(row["peak_channel_id"]))==(p,int(c),int(peak[j]))
                assert j not in matched
                matched[j]=(i,p)
                if groups:
                    name=groups[int(peak[j])]
                    assert names.setdefault(p,name)==name
            assert len(set(names.values()))==len(names)
            from_name={n:p for p,n in names.items()}
            all_units={j:from_name[groups[int(pid)]] for j,pid in enumerate(peak) if groups.get(int(pid)) in from_name}
            results={p:dict(probe=p,matched=0,identical=0,local_events=0,public_events=0,
                            other_clusters=0,other_events=0,group=names.get(p)) for p in sorted(affected)}
            for g in gaps:
                g.update(matched_spikes=0,other_spikes=0 if groups else None)
            for j in sorted(set(matched)|set(all_units)):
                t=ts[ends[j]:ends[j+1]]
                if (np.diff(t)<0).any() or not np.isfinite(t).all():
                    raise ValueError("Invalid source times")
                if j in matched:
                    i,p=matched[j]
                    res=results[p]
                    res["matched"]+=1
                    res["local_events"]+=len(local[i])
                    res["public_events"]+=len(t)
                    res["identical"]+=int(np.array_equal(t,local[i]))
                    label="matched_spikes"
                else:
                    p=all_units[j]
                    results[p]["other_clusters"]+=1
                    results[p]["other_events"]+=len(t)
                    label="other_spikes"
                for g in gaps:
                    if g["probe"]==p:
                        g[label]+=count_gap(t,g)
            invalid=[]
            if "intervals/invalid_times" in f:
                tab=f["intervals/invalid_times"]
                tags=[text(s) for s in tab["tags"][:]]
                idx=np.r_[0,tab["tags_index"][:]].astype(int)
                for j,(a,b) in enumerate(zip(tab["start_time"][:],tab["stop_time"][:])):
                    invalid.append(dict(start=float(a),end=float(b),tags=tags[idx[j]:idx[j+1]]))
            keys=list(electrodes)
        prov=stream.provenance()
    for p,v in results.items():
        assert v["matched"]==next(x["units"] for x in r["probes"] if x["probe"]==p)
    print("VC",sid,"exact",[(v["identical"],v["matched"]) for v in results.values()],
          "gaps",len(gaps),"source counts",[(g["matched_spikes"],g["other_spikes"]) for g in gaps],flush=True)
    return dict(session=sid,dataset="VC",sha256=r["sha256"],probes=list(results.values()),
                gaps=gaps,invalid=invalid,source=prov,electrode_fields=keys)


def check_one(item):
    try:
        return check_vc(item)
    except Exception:
        err=traceback.format_exc()
        print("Error",item[0]["session"],err,flush=True)
        return dict(session=item[0]["session"],error=err)


def inspect_ibl(r):
    path=local_file(r)
    with h5py.File(path,"r") as f:
        fields={k:[text(x) for x in v[:2]] for k,v in f["units"].items() if isinstance(v,h5py.Dataset) and
                v.ndim==1 and ("id" in k or "cluster" in k or "index" in k)}
        return dict(session=r["session"],fields=fields,keys=list(f["units"]),dtype=str(f["spikes/timestamps"].dtype))


def publish(out,results,name,extra):
    dest=out/(name+".json")
    write_json(dest,dict(audit=AUDIT,details=DETAILS,results=results,**extra))
    outputs=[dict(versionId=file_digest(dest),path=dest.name,kind="analysis")]
    try:
        from eden_compute.manifest import write_manifest
    except ImportError:
        write_json(out/"eden-artifacts.json",dict(inputs=[],outputs=outputs))
    else:
        write_manifest(inputs=[],outputs=outputs,output_dir=out)
    print("Report",len(results),outputs,flush=True)


def params():
    p=argparse.ArgumentParser()
    for key in ["audit","details","output"]:
        p.add_argument("--"+key,required=True,type=Path)
    p.add_argument("--sessions",nargs="+")
    p.add_argument("--workers",type=int,default=2)
    args=p.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    return args


def main():
    args=params()
    all_cases=inputs(args.audit,args.details)
    ibl=[inspect_ibl(r) for r,g in all_cases if r["dataset"]=="IBL"]
    print("IBL schema",ibl[0],flush=True)
    print("IBL IDs",[(x["session"],x["fields"].get("id")) for x in ibl],flush=True)
    vc=[(r,g) for r,g in all_cases if r["dataset"]=="VC" and (not args.sessions or r["session"] in args.sessions)]
    results=[]
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(check_one,vc):
            results.append(result)
            write_json(args.output/(result["session"]+".json"),result)
    publish(args.output,results,"vc_gaps",dict(ibl_schema=ibl,script=file_digest(__file__)))


if __name__=="__main__":
    main()
