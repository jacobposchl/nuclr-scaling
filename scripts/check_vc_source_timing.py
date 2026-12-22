"""Read Allen's original NWB and verify a processed VC session's event chronology in memory."""
import argparse
import csv
import hashlib
from pathlib import Path

import h5py
import numpy as np

from scripts.audit_recording_integrity import REG
from src.artifacts.store import file_digest, write_json
from src.datasets.allen_sessions import AllenRegistry, text, windows
from src.datasets.allen_vc_optotagging import RemoteNWB


def digest(arr):
    return hashlib.sha256(np.ascontiguousarray(arr)).hexdigest()


def load_source(url, sid, ids, channels, report):
    """Read original, unfiltered unit trains, preserving local unit order."""
    with RemoteNWB(url, max_bytes=1536*1024**2, memory_blocks=16) as stream:
        # Enlarge bounded requests for sequential reads, resetting the small probe block.
        report["initial_read"] = stream.provenance()
        stream.blocks.clear()
        stream.hashes.clear()
        stream.block_size = 4 * 1024**2
        with h5py.File(stream,"r") as f:
            if text(f["identifier"][()]) != sid:
                raise ValueError("Wrong session")
            units = f["units"]
            uids = units["id"][:]
            lookup = {int(uid):i for i,uid in enumerate(uids)}
            if len(lookup)!=len(uids) or len(set(ids))!=len(ids):
                raise ValueError("Duplicate unit IDs")
            rows = np.array([lookup[uid] for uid in ids])
            np.testing.assert_array_equal(units["peak_channel_id"][:][rows], channels)
            ends = units["spike_times_index"][:].astype(np.int64)
            offsets = np.r_[0, ends]
            spikes = units["spike_times"]
            if len(ends)!=len(uids) or len(spikes)!=ends[-1] or (np.diff(offsets)<0).any():
                raise ValueError("Invalid NWB ragged spike array")
            report.update(nwb_session=sid, nwb_units=len(uids), nwb_events=len(spikes),
                          matched_units=len(rows), matched_channels=len(rows), source_dtype=str(spikes.dtype))
            invalid = []
            if "intervals/invalid_times" in f:
                table=f["intervals/invalid_times"]
                tags=[text(x) for x in table["tags"][:]]
                idx=np.r_[0,table["tags_index"][:]].astype(int)
                for i,(a,b) in enumerate(zip(table["start_time"][:],table["stop_time"][:])):
                    invalid.append(dict(start=float(a), end=float(b), tags=tags[idx[i]:idx[i+1]]))
            report["invalid_times"]=invalid
            print("Source verified", report["nwb_units"], len(rows), "matched", len(spikes), "events", flush=True)
            trains = [None]*len(rows)
            for j,local in enumerate(np.argsort(rows)):
                i = rows[local]
                trains[local] = spikes[offsets[i]:offsets[i+1]]
                if j%100==0:
                    print("Units read",j+1,"bytes transferred",stream.transferred,flush=True)
        report["source"] = stream.provenance()
    return trains


def compare(trains, event_units, counts, boundaries, index, grid, blocks, report):
    observed = np.array([len(train) for train in trains])
    nn = len(trains)
    bad_order = sum(int((np.diff(t)<0).any()) for t in trains)
    positive = sum(int(np.any(t>0)) for t in trains)
    flat = np.concatenate(trains)
    if not np.isfinite(flat).all() or bad_order:
        raise ValueError("Nonfinite or unsorted source spike trains")
    report.update(unit_count_matches=int((observed==counts).sum()),matched_events=len(flat),
                  source_positive_units=positive, source_zero_times=int((flat==0).sum()),
                  source_first_s=float(flat.min()),source_last_s=float(flat.max()),
                  matched_train_sha256=digest(flat),source_unsorted_trains=bad_order)
    # Permit clipping only to the actual stored recording domain. Never fit a shift.
    if not np.array_equal(observed, counts):
        a, b = boundaries
        for close in ("left","right"):
            clipped = [t[np.searchsorted(t,a):np.searchsorted(t,b,side=close)] for t in trains]
            if np.array_equal([len(t) for t in clipped],counts):
                trains = clipped
                flat = np.concatenate(trains)
                report["domain_clip"]={"start":a,"end":b,"end_rule":close}
                break
    if not np.array_equal([len(t) for t in trains],counts):
        report["count_deltas"]=(observed-counts).tolist()
        times=np.sort(flat)
    else:
        # Assign occurrence k in the local sequence the kth Allen spike of that unit.
        # Ties are allowed. This tests alignment without assuming a tie-breaking policy.
        times = np.empty_like(flat)
        perm = np.argsort(event_units,kind="stable")
        times[perm] = flat
        del perm
        report["ordered_reconstruction_sha256"]=digest(times)
        report["event_order_decreases"]=int((times[1:]<times[:-1]).sum())
        report["events_assigned"]=len(times)
        if report["event_order_decreases"]:
            report["event_order_mismatches"]=int((times!=np.sort(times)).sum())
            times.sort()
    expected = np.searchsorted(times,boundaries[0]+np.arange(len(index)))
    report.update(index_length=len(index), index_matches=int((expected==index).sum()),
                  index_max_error=int(np.max(np.abs(expected-index))),first_reconstructed_s=float(times[0]),
                  last_reconstructed_s=float(times[-1]))
    starts,ends=np.searchsorted(times,grid).T
    per_window=ends-starts
    report["windows"]=dict(total=len(grid),empty=int((per_window==0).sum()),minimum=int(per_window.min()),
                           median=float(np.median(per_window)))
    report["blocks"]={}
    for name,(a,b) in blocks.items():
        mask=(grid[:,0]>=a)&(grid[:,1]<=b)
        sel=grid[mask]
        if not len(sel):
            raise ValueError("No windows for "+name)
        n_active=0
        for t in trains:
            left,right=np.searchsorted(t,sel).T
            n_active+=int((right>left).any())
        report["blocks"][name]=dict(windows=len(sel),empty=int((per_window[mask]==0).sum()),
                                    active_units=n_active,total_units=nn)
    print("Matched unit counts",report["unit_count_matches"],"index entries",report["index_matches"],
          "out of",len(index),"window counts",report["windows"],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--session",required=True)
    p.add_argument("--source-id",required=True)
    p.add_argument("--local-sha256",required=True)
    args=p.parse_args()
    if not args.source_id.isdigit() or not args.session.isdigit():
        raise ValueError("Expected numeric IDs")
    out=args.output
    out.mkdir(exist_ok=True,parents=True)
    sid=args.session
    url="https://api.brain-map.org/api/v2/well_known_file_download/"+args.source_id
    reg=AllenRegistry(REG)
    ds="allen_visual_coding"
    path=reg.path(ds,sid)
    if file_digest(path)!=args.local_sha256:
        raise ValueError("Recording changed from audit")
    desc=reg.describe(ds,sid)
    grid=np.asarray(list(windows(desc["intervals"],20.,10.,cover_end=True)))
    with h5py.File(path,"r") as f:
        if text(f["session"].attrs["id"])!=sid:
            raise ValueError("Local session mismatch")
        ids=[list(map(int,text(x).split("/"))) for x in f["units/id"][:]]
        probes,channels,units=zip(*ids)
        counts=f["units/count"][:].astype(np.int64)
        t=f["spikes/timestamps"][:]
        u=f["spikes/unit_index"][:].astype(np.int32)
        np.testing.assert_array_equal(np.bincount(u,minlength=len(ids)),counts)
        index=f["spikes/timestamp_indices_1s"][:].astype(np.int64)
        limits=float(f["spikes/domain/start"][0]),float(f["spikes/domain/end"][-1])
        ep=f["stimulus_epochs"]
        epochs={text(n):(float(a),float(b)) for a,b,n in zip(ep["start"][:],ep["end"][:],ep["type"][:])}
        g,h=epochs["gabors"],epochs["flashes"]
        blocks=dict(gabors=g,post_gabor=(g[1],h[0]),flashes=h)
        report=dict(script=file_digest(__file__),session=sid,subject=text(f["subject"].attrs["id"]),
                    local_path=str(path),local_sha256=args.local_sha256,local_events=len(t),local_units=len(ids),
                    local_zero_times=int((t==0).sum()),local_probes=len(set(probes)),domain=limits,
                    epoch_source=text(ep.attrs.get("source_url","")),epoch_retrieved=text(ep.attrs.get("retrieved_utc","")),
                    local_spike_fields=list(f["spikes"]),local_index_digest=digest(index),local_unit_counts_match=True)
        print("Local checks",report,flush=True)
        del t
    # Local triplets encode probe-relative channel numbers. The NWB uses
    # globally unique electrode IDs, joined through the Allen unit inventory.
    meta=path.parent/"allen_vc_2019.csv"
    with meta.open(newline="") as f:
        records=[r for r in csv.DictReader(f) if r["session_id"]==sid]
    inventory={int(r["unit_id"]):r for r in records}
    if len(inventory)!=len(records):
        raise ValueError("Duplicate Allen inventory rows")
    peaks=[]
    for probe,number,unit in ids:
        row=inventory[unit]
        if (int(row["probe_id"]),int(row["probe_channel_number"]))!=(probe,number):
            raise ValueError(f"Probe or channel number mismatch for {unit}")
        peaks.append(int(row["peak_channel_id"]))
    report.update(inventory_sha256=file_digest(meta),matched_probe_channels=len(peaks))
    trains=load_source(url,sid,units,peaks,report)
    compare(trains,u,counts,limits,index,grid,blocks,report)
    if file_digest(path)!=args.local_sha256:
        raise ValueError("Local recording changed during verification")
    dest=out/"source_check.json"
    write_json(dest,report)
    outputs=[dict(versionId=file_digest(dest),path=dest.name,kind="analysis")]
    try:
        from eden_compute.manifest import write_manifest
    except ImportError:
        write_json(out/"eden-artifacts.json",dict(inputs=[],outputs=outputs))
    else:
        write_manifest(inputs=[],outputs=outputs,output_dir=out)
    print("Result",outputs,flush=True)


if __name__=="__main__":
    main()
