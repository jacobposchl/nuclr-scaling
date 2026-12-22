"""Matched-window VC spike summaries, computed only in an authorized CPU step."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import os
from pathlib import Path
import multiprocessing as mp
import numpy as np
import h5py
from src.datasets.allen_sessions import AllenRegistry, lower_bound
from src.artifacts.store import file_digest, write_json
from scripts.compare_vc_embedding_similarity import write_csv

COLLECTION='898db09aba692ec2f5d8d83fb2d8baff3bf6a7a298701af21fad6008061ee4e2'
PARENT='34e0b297fc9f54fdea398c4e886daf37c83e717e0534c0cb88f5e479f0333706'
FEATURES=['rate_hz','mean_isi_s','median_isi_s','isi_cv','cv2','local_variation',
          'burst_fraction_10ms','refractory_fraction_2ms','fano_1s','silent_fraction_1s',
          'lag1_correlation_1s','population_rate_hz','population_std_1s',
          'population_coupling_1s','probe_population_rate_hz','probe_population_coupling_1s']

def merged_windows(bounds):
    out=[]
    for w in bounds:
        a,b=w['start'],w['end']
        if out and a<out[-1][1]-1e-8:raise ValueError('Overlapping extraction windows')
        if out and abs(a-out[-1][1])<1e-8:out[-1][1]=b
        else:out.append([a,b])
    return out

def isi_features(trains):
    intervals=[np.diff(t) for t in trains if len(t)>1]
    isi=np.concatenate(intervals) if intervals else np.array([])
    pairs=[(x[:-1],x[1:]) for x in intervals if len(x)>1]
    valid=[(a,b) for a,b in pairs]
    denom=np.concatenate([a+b for a,b in valid]) if valid else np.array([])
    diff=np.concatenate([a-b for a,b in valid]) if valid else np.array([])
    good=denom>0
    return [float(isi.mean()) if len(isi) else np.nan,
            float(np.median(isi)) if len(isi) else np.nan,
            float(isi.std()/isi.mean()) if len(isi)>1 and isi.mean()>0 else np.nan,
            float(np.mean(2*np.abs(diff[good])/denom[good])) if good.any() else np.nan,
            float(np.mean(3*(diff[good]/denom[good])**2)) if good.any() else np.nan,
            float(np.mean(isi<.010)) if len(isi) else np.nan,
            float(np.mean(isi<.002)) if len(isi) else np.nan]

def corr(a,b):
    a=a-a.mean();b=b-b.mean();den=np.sqrt(a@a*(b@b))
    return float(a@b/den) if den>0 else np.nan

def session_task(task):
    project,output,entry=task;project=Path(project);output=Path(output)
    sid=entry['session_id'];dest=output/f'{sid}.json'
    if dest.exists():return sid
    shard=project/'artifacts/collections'/COLLECTION/entry['shard']
    rows=json.loads((shard/'units.json').read_text());bounds=json.loads((shard/'windows.json').read_text())
    spans=merged_windows(bounds);duration=sum(b-a for a,b in spans)
    registry=AllenRegistry(Path(__file__).resolve().parents[1]/'configs/registries/parcc_vc_full_non_opto.json')
    path=registry.path('allen_visual_coding',sid)
    stat=path.stat();n=len(rows);trains=[[] for _ in rows];count_parts=[]
    with h5py.File(path,'r') as f:
        ids=[v.decode() if isinstance(v,bytes) else str(v) for v in f['units/id'][:]]
        lookup={v:i for i,v in enumerate(ids)};inverse=np.full(len(ids),-1,int)
        inverse[[lookup[r['unit_id']] for r in rows]]=np.arange(n)
        for a,b in spans:
            bins=int(round(b-a));assert np.isclose(b-a,bins)
            lo,hi=lower_bound(f['spikes/timestamps'],a),lower_bound(f['spikes/timestamps'],b)
            ts=f['spikes/timestamps'][lo:hi]-a;unit=inverse[f['spikes/unit_index'][lo:hi].astype(int)]
            keep=unit>=0;ts=ts[keep];unit=unit[keep]
            assert np.all(np.diff(ts)>=0) and np.all((ts>=0)&(ts<b-a))
            counts=np.bincount(unit*bins+np.minimum(ts.astype(int),bins-1),minlength=n*bins).reshape(n,bins)
            count_parts.append(counts)
            order=np.argsort(unit,kind='stable');ordered=ts[order];sizes=np.bincount(unit,minlength=n)
            offsets=np.r_[0,np.cumsum(sizes)]
            for i in range(n):trains[i].append(ordered[offsets[i]:offsets[i+1]].copy())
    counts=np.concatenate(count_parts,axis=1);total=counts.sum(0);rates=counts.sum(1)/duration
    np.testing.assert_allclose(rates,[r['firing_rate_hz'] for r in rows],atol=1e-12,rtol=1e-10)
    probes=np.array([r['probe_id'] for r in rows]);records=[]
    for i,r in enumerate(rows):
        c=counts[i];pop=(total-c)/(n-1);pidx=probes==probes[i];pn=int(pidx.sum())-1
        pp=(counts[pidx].sum(0)-c)/pn if pn else np.full(c.shape,np.nan)
        left=np.concatenate([part[i,:-1] for part in count_parts]);right=np.concatenate([part[i,1:] for part in count_parts])
        vals=[rates[i],*isi_features(trains[i]),float(c.var()/c.mean()) if c.mean()>0 else np.nan,
              float(np.mean(c==0)),corr(left,right),float(pop.mean()),float(pop.std()),corr(c,pop),
              float(pp.mean()),corr(c,pp)]
        records.append(dict(unit_uid=r['unit_uid'],**dict(zip(FEATURES,[float(v) if np.isfinite(v) else None for v in vals]))))
    write_json(dest,dict(session=sid,neurons=n,duration_seconds=duration,spans=spans,features=FEATURES,
        source=dict(path=str(path),size=stat.st_size,mtime_ns=stat.st_mtime_ns),
        windows_sha256=file_digest(shard/'windows.json'),units_sha256=file_digest(shard/'units.json'),rows=records))
    print(f'STATS {sid}: {n} neurons, {duration:g}s, rates verified',flush=True)
    return sid

def run(args):
    args.output.mkdir(parents=True,exist_ok=True);sessions=args.output/'sessions';sessions.mkdir(exist_ok=True)
    parent=args.project/'artifacts/analyses'/PARENT
    with (parent/'cohort.csv').open() as f:rows=list(csv.DictReader(f))
    needed={r['session_id'] for r in rows}
    index=json.loads((args.project/'artifacts/collections'/COLLECTION/'index.json').read_text())
    entries=[e for e in index['sessions'] if e['dataset_id']=='allen_visual_coding' and e['session_id'] in needed]
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn')) as p:
        list(p.map(session_task,[(str(args.project),str(sessions),e) for e in entries]))
    lookup={};provenance=[]
    for e in entries:
        path=sessions/(e['session_id']+'.json');data=json.loads(path.read_text());lookup.update({r['unit_uid']:r for r in data.pop('rows')})
        provenance.append(dict(data,cache_sha256=file_digest(path)))
    aligned=[lookup[r['unit_uid']] for r in rows];values=np.array([[r[k] for k in FEATURES] for r in aligned],dtype=float)
    np.savez(args.output/'statistics.npz',values=values,names=np.array(FEATURES),uids=np.array([r['unit_uid'] for r in rows]))
    write_csv(args.output/'statistics.csv',aligned)
    write_json(args.output/'provenance.json',dict(collection=COLLECTION,parent_cohort=PARENT,sessions=provenance,
        definitions='ISI and adjacent-ISI pairs within contiguous union of embedding windows; no intervals across gaps. CV uses population std. CV2=mean(2|ISI2-ISI1|/(ISI2+ISI1)); LV=mean(3(diff/sum)^2). 1s bins start at each contiguous span. Population summaries exclude the target neuron, include all source-retained neurons; probe summaries restricted to same probe. Missing/undefined statistics saved as NaN; imputed only inside training folds.',
        missing_by_feature=dict(zip(FEATURES,np.isnan(values).sum(0).tolist())),runner_sha256=file_digest(__file__)))
    print(json.dumps(dict(state='completed',neurons=len(rows),sessions=len(entries),missing=np.isnan(values).sum(0).tolist())),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=3);a=p.parse_args()
    if not os.environ.get('SLURM_STEP_ID'):p.error('Compute step required')
    run(a)
