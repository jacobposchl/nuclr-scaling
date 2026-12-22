"""One-session repair. Require the exact damaged file and previously verified Allen reconstruction."""
import argparse
import csv
import fcntl
import hashlib
import os
from pathlib import Path
import stat
import tempfile

import h5py
import numpy as np

from scripts.check_vc_source_timing import REG, AllenRegistry, digest, load_source, text, windows
from src.artifacts.store import file_digest, write_json

DS, SID = "allen_visual_coding", "816200189"
TARGET = Path("/home/jposchl/data/processed/allen_visual_coding_neuropixels_2019/816200189.h5")
ORIGINAL = "89b42272462c9fb71ead05640e9e850b0238b3319def618db43dc75aa7bc18b4"
ORDERED = "262ba266b3f5399dd0b37a820b18d5c1f8787177dbd0d9a0f50bad7d93064f19"
TRAINS = "6f17e50fc257cffc134306f931ad15fa539805a82f1779ebc06dce91914a9ab5"
URL = "https://api.brain-map.org/api/v2/well_known_file_download/1026124840"


def require(ok, why):
    if not ok:
        raise ValueError(why)


def reconstruct(path, report):
    meta=path.parent/"allen_vc_2019.csv"
    require(file_digest(meta)=="cc643ce3816ca0069c609bc7de73b53cb05754e56bd327bbeadc9eeff3a95ff4",
            "Changed unit inventory")
    with meta.open(newline="") as stream:
        rows={int(r["unit_id"]):r for r in csv.DictReader(stream) if r["session_id"]==SID}
    with h5py.File(path,"r") as f:
        require(text(f["session"].attrs["id"])==SID,"Session ID")
        ts=f["spikes/timestamps"]
        require(ts.dtype==np.dtype("<f8") and ts.shape==(51424126,) and not np.count_nonzero(ts[:]),
                "Unexpected spike timestamps")
        require(ts.id.get_create_plist().get_layout()==h5py.h5d.CONTIGUOUS and
                ts.id.get_offset()==10312 and ts.id.get_storage_size()==ts.nbytes==411393008,
                "Unexpected timestamp layout")
        offset=ts.id.get_offset()
        ids=[list(map(int,text(k).split("/"))) for k in f["units/id"][:]]
        require(len(ids)==634,"Unit count")
        for p,c,u in ids:
            require((int(rows[u]["probe_id"]),int(rows[u]["probe_channel_number"]))==(p,c),"Probe/channel mismatch")
        units=[u for _,_,u in ids]
        peaks=[int(rows[u]["peak_channel_id"]) for u in units]
        event_units=f["spikes/unit_index"][:].astype(np.int32)
        counts=f["units/count"][:].astype(np.int64)
        np.testing.assert_array_equal(np.bincount(event_units,minlength=len(ids)),counts)
        index=f["spikes/timestamp_indices_1s"][:]
        span=float(f["spikes/domain/start"][0]),float(f["spikes/domain/end"][-1])
        ep=f["stimulus_epochs"]
        epochs={text(n):(float(a),float(b)) for a,b,n in zip(ep["start"][:],ep["end"][:],ep["type"][:])}
        g,h=epochs["gabors"],epochs["flashes"]
    trains=load_source(URL,SID,units,peaks,report)
    np.testing.assert_array_equal([len(t) for t in trains],counts)
    flat=np.concatenate(trains)
    require(digest(flat)==TRAINS,"Allen source differs from verified reconstruction")
    times=np.empty_like(flat)
    times[np.argsort(event_units,kind="stable")]=flat
    require(times.dtype==np.dtype("<f8") and digest(times)==ORDERED,"Reconstruction checksum")
    require(np.isfinite(times).all() and (times[1:]>=times[:-1]).all() and
            (times[0],times[-1])==span and times[0]>0,"Invalid chronology")
    require(len(index)==10714,"Index length")
    np.testing.assert_array_equal(np.searchsorted(times,span[0]+np.arange(len(index))),index)
    report.update(timestamps=ORDERED,events=len(times),index_matches=len(index),offset=offset,
                  bytes_replaced=times.nbytes,first=float(times[0]),last=float(times[-1]))
    return times,event_units,offset,dict(gabors=g,post_gabor=(g[1],h[0]),flashes=h)


def install(path, start, times, offset, report):
    # Stage a same-filesystem replacement, validated before the single atomic rename.
    # The only differing byte range allowed is the verified contiguous float64 payload.
    with path.open("rb") as old:
        fcntl.flock(old,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(os.path.samestat(start,os.fstat(old.fileno())),"Inode changed")
        raw=bytearray(old.read())
        require(hashlib.sha256(raw).hexdigest()==ORIGINAL,"Source changed")
        view=memoryview(raw)
        view[offset:offset+times.nbytes]=memoryview(times).cast("B")
        expected=hashlib.sha256(raw).hexdigest()
        require(expected!=ORIGINAL,"No change")
        with tempfile.NamedTemporaryFile(dir=path.parent,prefix=".816200189-",suffix=".tmp",delete=False) as tmp:
            stage=Path(tmp.name)
            try:
                require(tmp.write(view)==len(raw),"Short write")
                tmp.flush()
                require((os.fstat(tmp.fileno()).st_uid,os.fstat(tmp.fileno()).st_gid)==(start.st_uid,start.st_gid),
                        "Ownership mismatch")
                os.fchmod(tmp.fileno(),stat.S_IMODE(start.st_mode))
                os.fsync(tmp.fileno())
                require(file_digest(stage)==expected,"Staged bytes changed")
                with h5py.File(stage,"r") as f:
                    np.testing.assert_array_equal(f["spikes/timestamps"][:],times)
                    require(text(f["session"].attrs["id"])==SID,"Staged ID")
                now=path.lstat()
                require(os.path.samestat(now,start) and now.st_mtime_ns==start.st_mtime_ns and
                        now.st_ctime_ns==start.st_ctime_ns and file_digest(path)==ORIGINAL,"Conflict before rename")
                print("Replacing verified target",str(path),ORIGINAL,expected,flush=True)
                os.replace(stage,path)
                fd=os.open(path.parent,os.O_DIRECTORY|os.O_RDONLY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
            finally:
                if stage.exists() and os.path.samestat(stage.lstat(),os.fstat(tmp.fileno())):
                    stage.unlink()
    require(file_digest(path)==expected,"Installed file changed")
    report.update(after=expected,only_timestamp_payload_changed=True)
    print("Verified installed SHA-256",expected,flush=True)


def verify_loader(reg,times,units,blocks,report):
    desc=reg.describe(DS,SID)
    grid=list(windows(desc["intervals"],20.,10.,cover_end=True))
    require(len(grid)==938,"Window count")
    mapping=np.argsort(desc["order"])
    seen={key:np.zeros(634,bool) for key in blocks}
    n={key:0 for key in blocks}
    sizes=[]
    for a,b in grid:
        sample=reg.window(DS,SID,a,b,desc).spikes
        left,right=np.searchsorted(times,[a,b])
        np.testing.assert_array_equal(sample.timestamps,times[left:right]-a)
        np.testing.assert_array_equal(sample.unit_index,mapping[units[left:right]])
        sizes.append(len(sample.timestamps))
        for key,(lo,hi) in blocks.items():
            if lo<=a and b<=hi:
                seen[key][sample.unit_index]=True
                n[key]+=1
    require(min(sizes)==66027 and np.median(sizes)==91378 and all(x.all() for x in seen.values()),"Loader activity")
    report.update(windows=len(sizes),empty_windows=sizes.count(0),min_events=min(sizes),median_events=int(np.median(sizes)),
                  active_units={k:int(v.sum()) for k,v in seen.items()},block_windows=n)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--replace-session",required=True,choices=[SID])
    args=p.parse_args()
    out=args.output
    out.mkdir(exist_ok=True,parents=True)
    reg=AllenRegistry(REG)
    path=reg.path(DS,SID)
    require(path==TARGET and path.resolve()==TARGET,"Refuse any other path")
    start=path.lstat()
    require(stat.S_ISREG(start.st_mode) and start.st_nlink==1 and start.st_uid==os.getuid()
            and file_digest(path)==ORIGINAL,"Expected exact damaged workstation recording only")
    report=dict(script=file_digest(__file__),path=str(path),before=ORIGINAL,session=SID)
    times,units,offset,blocks=reconstruct(path,report)
    install(path,start,times,offset,report)
    write_json(out/"installed.json",report)
    verify_loader(reg,times,units,blocks,report)
    require(file_digest(path)==report["after"],"Changed during validation")
    dest=out/"repair.json"
    write_json(dest,report)
    outputs=[dict(versionId=file_digest(dest),path=dest.name,kind="analysis")]
    try:
        from eden_compute.manifest import write_manifest
    except ImportError:
        write_json(out/"eden-artifacts.json",dict(inputs=[],outputs=outputs))
    else:
        write_manifest(inputs=[],outputs=outputs,output_dir=out)
    print("All windows verified",report["active_units"],outputs,flush=True)


if __name__=="__main__":
    main()
