"""Prepare a user-only VC derivative on Betty. The shared input is always read-only."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import pwd
import stat
import tempfile

import h5py
import numpy as np

from scripts.repair_vc_816200189 import (
    AllenRegistry, DS, SID, ORDERED, TRAINS, URL, digest, file_digest,
    load_source, require, text, verify_loader, write_json,
)

CONFIG=Path("configs/registries/parcc_allen_full_non_opto_ibl.json")
SOURCE=Path("/vast/projects/dyer1/lab/shared/neural_data/allen_visual_coding_neuropixels_2019/816200189.h5")
CACHE=Path("/vast/projects/dyer1/lab/user/jacob/nuclr-scaling/artifacts/.working/cache")
DEST=CACHE/"allen_vc_repairs"/(SID+".h5")
META=CACHE/"allen_vc_cell_types"/"allen_vc_2019.csv"
EPOCHS=CACHE/"allen_vc_stimulus_epochs"/(SID+".json")
UNIT_INDEX="6b83e13b134b93e70aecfd6e6181d6b15d49449bcfa9f67ca6413805f74d3193"
TIME_INDEX="a3c0d3b7277c710e84f29ae2799d6bd0d12bca057fd74d408a4d21f347b3fc44"


class FileRegistry(AllenRegistry):
    """Use the project loader with a one-file override, never persist a registry edit."""
    def __init__(self,path):
        super().__init__(CONFIG)
        self.recording=path
        self.spec(DS)["stimulus_epochs_cache"]=str(EPOCHS.parent)

    def path(self,dataset_id,session_id):
        require((dataset_id,session_id)==(DS,SID),"Unexpected sample")
        return self.recording


def source_info(report):
    require(AllenRegistry(CONFIG).path(DS,SID)==SOURCE and SOURCE.resolve()==SOURCE,"Unexpected source")
    require(file_digest(META)=="cc643ce3816ca0069c609bc7de73b53cb05754e56bd327bbeadc9eeff3a95ff4",
            "Inventory differs from workstation")
    require(json.loads(EPOCHS.read_text())["source_url"]==URL,"Sidecar NWB")
    with META.open(newline="") as f:
        inventory={int(r["unit_id"]):r for r in csv.DictReader(f) if r["session_id"]==SID}
    registry=FileRegistry(SOURCE)
    with h5py.File(SOURCE,"r") as f:
        require(text(f["session"].attrs["id"])==SID and text(f["subject"].attrs["id"])=="791857608","Identity")
        ids=[list(map(int,text(s).split("/"))) for s in f["units/id"][:]]
        require(len(ids)==634,"Unit count")
        peaks=[]
        for p,c,u in ids:
            row=inventory[u]
            require((int(row["probe_id"]),int(row["probe_channel_number"]))==(p,c),"Probe identity")
            peaks.append(int(row["peak_channel_id"]))
        ts=f["spikes/timestamps"]
        require(ts.shape==(51424126,) and ts.dtype==np.dtype("<f8") and
                ts.id.get_create_plist().get_layout()==h5py.h5d.CONTIGUOUS and
                ts.id.get_storage_size()==ts.nbytes and ts.id.get_offset() is not None,"Timestamp layout")
        offset=int(ts.id.get_offset())
        old=ts[:]
        zero=int(np.count_nonzero(old==0))
        report.update(original_zero_times=zero,original_times_sha256=digest(old),offset=offset)
        require(zero==len(old) or digest(old)==ORDERED,"Unexpected existing timing. Stop for review.")
        del old
        units=f["spikes/unit_index"][:].astype(np.int64,copy=False)
        counts=f["units/count"][:].astype(np.int64)
        np.testing.assert_array_equal(np.bincount(units,minlength=len(ids)),counts)
        index=f["spikes/timestamp_indices_1s"][:].astype(np.int64,copy=False)
        require(digest(units)==UNIT_INDEX and digest(index)==TIME_INDEX,"Different event or time index")
        domain=float(f["spikes/domain/start"][0]),float(f["spikes/domain/end"][-1])
        ep=registry.stimulus_epochs(f,registry.spec(DS),SID)
        epochs={text(k):(float(a),float(b)) for k,a,b in zip(ep["type"][:],ep["start"][:],ep["end"][:])}
        g,h=epochs["gabors"],epochs["flashes"]
        blocks=dict(gabors=g,post_gabor=(g[1],h[0]),flashes=h)
    print("Betty source verified",report["source_sha256"],"zero times",zero,"units",len(ids),flush=True)
    trains=load_source(URL,SID,[u for p,c,u in ids],peaks,report)
    np.testing.assert_array_equal([len(t) for t in trains],counts)
    flat=np.concatenate(trains)
    require(digest(flat)==TRAINS,"Source trains changed")
    times=np.empty_like(flat)
    times[np.argsort(units,kind="stable")]=flat
    require(times.dtype==np.dtype("<f8") and digest(times)==ORDERED,"Workstation timestamp mismatch")
    require(np.isfinite(times).all() and (times[1:]>=times[:-1]).all() and
            times[0]>0 and (times[0],times[-1])==domain,"Timeline")
    np.testing.assert_array_equal(np.searchsorted(times,domain[0]+np.arange(len(index))),index)
    report.update(timestamps=ORDERED,events=len(times),index_matches=len(index),payload_size=times.nbytes,
                  first=float(times[0]),last=float(times[-1]),index_digest=UNIT_INDEX)
    return times,units,offset,blocks


def private_file(report,times,units,offset,blocks):
    require(CACHE.resolve()==CACHE and CACHE.stat().st_uid==os.getuid(),"Unexpected cache")
    parent=DEST.parent
    parent.mkdir(mode=0o700,exist_ok=True)
    require(parent.resolve()==parent and parent.stat().st_uid==os.getuid()
            and not parent.stat().st_mode & 0o077,"Need private project directory")
    require(not DEST.exists() and not DEST.is_symlink(),"Refusing to overwrite a previous repair")
    image=bytearray(SOURCE.read_bytes())
    require(hashlib.sha256(image).hexdigest()==report["source_sha256"],"Source changed")
    region=memoryview(image)[offset:offset+times.nbytes]
    require(hashlib.sha256(region).hexdigest()==report["original_times_sha256"],"Payload location")
    region[:]=memoryview(times).cast("B")
    final=hashlib.sha256(image).hexdigest()
    with tempfile.NamedTemporaryFile(dir=parent,prefix=".stage-",suffix=".tmp") as stage:
        path=Path(stage.name)
        os.fchmod(stage.fileno(),0o600)
        require(stage.write(image)==len(image),"Short write")
        stage.flush()
        os.fsync(stage.fileno())
        require(file_digest(path)==final,"Staged hash mismatch")
        with h5py.File(path,"r") as f:
            np.testing.assert_array_equal(f["spikes/timestamps"][:],times)
        verify_loader(FileRegistry(path),times,units,blocks,report)
        require(file_digest(SOURCE)==report["source_sha256"],"Source changed during validation")
        # Atomic publication with no overwrite. A competing destination causes EEXIST.
        os.link(path,DEST)
    require(DEST.is_file() and stat.S_IMODE(DEST.stat().st_mode)==0o600 and
            file_digest(DEST)==final and DEST.stat().st_uid==os.getuid(),"Final file mismatch")
    verify_loader(FileRegistry(DEST),times,units,blocks,report)
    report.update(private_sha256=final,mode=oct(stat.S_IMODE(DEST.stat().st_mode)),
                  size=DEST.stat().st_size,private_path=str(DEST),owner=pwd.getpwuid(DEST.stat().st_uid).pw_name)
    print("Verified private loader",report["windows"],report["empty_windows"],report["active_units"],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    out=args.output
    out.mkdir(exist_ok=True,parents=True)
    require(pwd.getpwuid(os.getuid()).pw_name=="jposchl","Wrong account")
    require(not DEST.exists() and not DEST.is_symlink(),"Destination already exists")
    old=SOURCE.lstat()
    require(stat.S_ISREG(old.st_mode) and SOURCE.resolve()==SOURCE,"Source path")
    report=dict(session=SID,original_path=str(SOURCE),source_sha256=file_digest(SOURCE),
                script=file_digest(__file__),sidecar_sha256=file_digest(EPOCHS),registry_sha256=file_digest(CONFIG))
    times,units,offset,blocks=source_info(report)
    private_file(report,times,units,offset,blocks)
    now=SOURCE.lstat()
    require(os.path.samestat(old,now) and old.st_mtime_ns==now.st_mtime_ns and
            old.st_ctime_ns==now.st_ctime_ns and file_digest(SOURCE)==report["source_sha256"],
            "Shared input changed during comparison")
    report["shared_unchanged"]=True
    dest=out/"private_repair.json"
    write_json(dest,report)
    outputs=[dict(versionId=file_digest(dest),path=dest.name,kind="analysis")]
    try:
        from eden_compute.manifest import write_manifest
    except ImportError:
        write_json(out/"eden-artifacts.json",dict(inputs=[],outputs=outputs))
    else:
        write_manifest(inputs=[],outputs=outputs,output_dir=out)
    print("Verified",DEST,report["private_sha256"],outputs,flush=True)


if __name__=="__main__":
    main()
