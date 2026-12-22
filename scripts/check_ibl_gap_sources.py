"""Verify the same probe, cluster UUIDs and spike trains against IBL's public ALF files."""
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import io
from pathlib import Path
import re
import traceback
from urllib.parse import quote
import xml.etree.ElementTree as ET

import h5py
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from scripts.check_gap_sources import (count_gap, inputs, local_file, local_trains, params,
                                       publish, text, file_digest, write_json)

CATALOG="https://raw.githubusercontent.com/int-brain-lab/paper-brain-wide-map/main/brainwidemap/fixtures/2023_12_bwm_release.csv"
ROOT="https://ibl-brain-wide-map-public.s3.us-east-1.amazonaws.com/"
QC=Path("src/datasets/ibl_benchmark/bwm_qc.csv")


def client():
    session=requests.Session()
    session.mount('https://',HTTPAdapter(max_retries=Retry(total=3,backoff_factor=1,
                  status_forcelist=[429,500,502,503,504])))
    return session


def keys(http,prefix):
    res=http.get(ROOT,params={"prefix":prefix,"list-type":"2"},timeout=45)
    res.raise_for_status()
    xml=ET.fromstring(res.content)
    if xml.findtext("{*}IsTruncated")!="false":
        raise ValueError("Truncated listing")
    versions={}
    for obj in xml.findall("{*}Contents"):
        key=obj.findtext("{*}Key")
        folder,file=key.rsplit("/",1)
        m=re.fullmatch(r"(spikes\.times|spikes\.clusters|clusters\.uuids)\.[0-9a-f-]{36}\.(npy|csv)",file)
        if not m:
            continue
        files=versions.setdefault(folder,{})
        if m[1] in files:
            raise ValueError("Duplicate data object "+key)
        files[m[1]]=dict(key=key,bytes=int(obj.findtext("{*}Size")),etag=obj.findtext("{*}ETag"))
    return versions


def read(http,rec):
    if rec["bytes"]>1536*1024**2:
        raise ValueError("Unexpected ALF object size")
    url=ROOT+quote(rec["key"],safe="/")
    for attempt in range(3):
        try:
            with http.get(url,stream=True,headers={"If-Match":rec["etag"],"Accept-Encoding":"identity"},
                          timeout=(15,90)) as res:
                res.raise_for_status()
                if int(res.headers["Content-Length"])!=rec["bytes"] or res.headers["ETag"]!=rec["etag"]:
                    raise ValueError("Changed ALF object")
                buf=io.BytesIO()
                sha=hashlib.sha256()
                for part in res.iter_content(1024**2):
                    buf.write(part)
                    sha.update(part)
                if buf.tell()!=rec["bytes"]:
                    raise IOError("Truncated ALF object")
                rec["sha256"]=sha.hexdigest()
                buf.seek(0)
                return buf
        except (requests.RequestException,IOError):
            if attempt==2:
                raise


def resolve(http,prefix,local_uuid):
    versions=keys(http,prefix)
    matches={}
    for name,files in sorted(versions.items(),reverse=True):
        if not {"clusters.uuids","spikes.times","spikes.clusters"}<=files.keys():
            continue
        with read(http,files["clusters.uuids"]) as stream:
            parsed=list(csv.DictReader(io.TextIOWrapper(stream,encoding="utf-8-sig")))
        lookup={row["uuids"]:i for i,row in enumerate(parsed)}
        if len(lookup)!=len(parsed):
            raise ValueError("Duplicate UUIDs")
        matches[name]=len(set(local_uuid)&lookup.keys())
        if matches[name]==len(local_uuid):
            return name,files,lookup
    raise ValueError(f"Unable to resolve release for {prefix} ({len(local_uuid)} units), {matches}")


def check_probe(r,p,meta,qc,local,ids,clusters,gaps,http):
    assert meta["eid"]==r["session"] and meta["pid"]==p and meta["subject"]==r["subject"]
    assert meta["probe_name"]==qc["probe_name"] and meta["lab"]==qc["lab"]
    prefix="data/{lab}/Subjects/{subject}/{date}/".format(**meta)+f"{int(meta['session_number']):03d}/alf/{meta['probe_name']}/pykilosort/"
    name,files,lookup=resolve(http,prefix,[ids[i] for i in local])
    cols={lookup[ids[i]]:i for i in local}
    assert len(cols)==len(local)
    agrees=sum(int(clusters[i]==c) for c,i in cols.items())
    print("Resolved",r["session"],name,"UUIDs",len(cols),"cluster IDs",agrees,flush=True)
    with read(http,files["spikes.times"]) as stream:
        t=np.load(stream,allow_pickle=False).reshape(-1)
    with read(http,files["spikes.clusters"]) as stream:
        u=np.load(stream,allow_pickle=False).reshape(-1)
    assert len(t)==len(u) and np.isfinite(t).all()
    assert u.dtype.kind in "iu" and min(int(u.min()),0)==0 and u.max()<len(lookup)
    # Within a probe the local unit index is different from the full sorting index.
    mask=np.zeros(len(lookup),bool)
    mask[list(cols)]=True
    selected=mask[u]
    times=t[selected]
    which=u[selected]
    ends=np.r_[0,np.bincount(which,minlength=len(mask)).cumsum()]
    flat=times[np.argsort(which,kind="stable")]
    exact=counts=0
    max_error=0.
    for j,i in cols.items():
        x=flat[ends[j]:ends[j+1]]
        if (np.diff(x)<0).any():
            x=np.sort(x)
        y=local[i]
        if len(x)==len(y):
            counts+=1
            max_error=max(max_error,float(np.max(np.abs(x-y),initial=0.)))
            exact+=int(np.array_equal(x,y))
    if np.any(t[1:]<t[:-1]):
        t.sort()
        times.sort()
    for g in gaps:
        n=count_gap(times,g)
        g.update(matched_spikes=n,other_spikes=count_gap(t,g)-n)
    result=dict(probe=p,group=meta["probe_name"],source=name,objects=files,matched=len(cols),
                matched_cluster_ids=agrees,matched_counts=counts,identical=exact,
                max_time_error_s=max_error,local_events=sum(len(x) for x in local.values()),
                public_events=len(times),other_clusters=len(lookup)-len(cols),
                other_events=len(t)-len(times),qc={k:v for k,v in qc.items() if k.startswith("neural_")})
    print("Verified",p,exact,"of",len(cols),"gap counts",[(g["matched_spikes"],g["other_spikes"]) for g in gaps],flush=True)
    return result


def check_one(item):
    r,gaps,metadata,qc=item
    sid=r["session"]
    try:
        path=local_file(r)
        affected={g["probe"] for g in gaps}
        with h5py.File(path,"r") as f:
            probes=np.array([text(x) for x in f["units/probe_id"][:]])
            ids=[text(x) for x in f["units/id"][:]]
            clusters=f["units/cluster_id"][:].astype(np.int64)
            trains=local_trains(f,np.isin(probes,sorted(affected)))
        results=[]
        with client() as http:
            for p in sorted(affected):
                local={i:t for i,t in trains.items() if probes[i]==p}
                assert len(local)==next(x["units"] for x in r["probes"] if x["probe"]==p)
                group=[g for g in gaps if g["probe"]==p]
                results.append(check_probe(r,p,metadata[p],qc[p],local,ids,clusters,group,http))
        return dict(session=sid,dataset="IBL",sha256=r["sha256"],probes=results,gaps=gaps)
    except Exception:
        err=traceback.format_exc()
        print("Error",sid,err,flush=True)
        return dict(session=sid,error=err)


def main():
    args=params()
    with client() as http:
        listing=http.get(CATALOG,timeout=45)
        listing.raise_for_status()
    metadata={r["pid"]:r for r in csv.DictReader(io.StringIO(listing.content.decode("utf-8-sig")))}
    with QC.open() as f:
        qc={r["probe_id"]:r for r in csv.DictReader(f)}
    tasks=[]
    for r,g in inputs(args.audit,args.details):
        if r["dataset"]!="IBL" or (args.sessions and r["session"] not in args.sessions):
            continue
        pids={x["probe"] for x in g}
        tasks.append((r,g,{p:metadata[p] for p in pids},{p:qc[p] for p in pids}))
    results=[]
    with ProcessPoolExecutor(args.workers) as pool:
        for r in pool.map(check_one,tasks):
            results.append(r)
            write_json(args.output/(r["session"]+".json"),r)
    publish(args.output,results,"ibl_gaps",dict(catalog=CATALOG,catalog_sha256=hashlib.sha256(listing.content).hexdigest(),
            script=file_digest(__file__),qc=file_digest(QC),root=ROOT))


if __name__=="__main__":
    main()
