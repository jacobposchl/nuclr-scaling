"""Generalize the logged 16 spike statistics to matched VB and VC windows."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path

import h5py
import numpy as np
from scripts.extract_vc_spike_statistics import FEATURES,merged_windows,isi_features,corr
from scripts.replicate_allen_research_log import BASE,table
from src.artifacts.store import ArtifactStore,file_digest,write_json
from src.artifacts.tracking import tracked_execution
from src.datasets.allen_sessions import AllenRegistry,lower_bound


def session_task(task):
    work,short,collection,entry=task;work=Path(work);store=ArtifactStore()
    root=store.path('collections',collection);shard=root/entry['shard']
    rows=json.loads((shard/'units.json').read_text());bounds=json.loads((shard/'windows.json').read_text())
    spans=merged_windows(bounds);duration=sum(b-a for a,b in spans)
    registry=AllenRegistry(work/'registry.json');path=registry.path(entry['dataset_id'],entry['session_id'])
    before=path.stat();n=len(rows);trains=[[] for _ in rows];parts=[]
    with h5py.File(path,'r') as f:
        ids=[v.decode() if isinstance(v,bytes) else str(v) for v in f['units/id'][:]]
        lookup={v:i for i,v in enumerate(ids)};inverse=np.full(len(ids),-1,int)
        inverse[[lookup[r['unit_id']] for r in rows]]=np.arange(n)
        for a,b in spans:
            bins=int(round(b-a));assert np.isclose(b-a,bins)
            lo,hi=lower_bound(f['spikes/timestamps'],a),lower_bound(f['spikes/timestamps'],b)
            ts=f['spikes/timestamps'][lo:hi]-a;unit=inverse[f['spikes/unit_index'][lo:hi].astype(int)]
            keep=unit>=0;ts,unit=ts[keep],unit[keep]
            assert np.all(np.diff(ts)>=0) and np.all((ts>=0)&(ts<b-a))
            counts=np.bincount(unit*bins+np.minimum(ts.astype(int),bins-1),minlength=n*bins).reshape(n,bins);parts.append(counts)
            order=np.argsort(unit,kind='stable');ordered=ts[order];offsets=np.r_[0,np.cumsum(np.bincount(unit,minlength=n))]
            for i in range(n): trains[i].append(ordered[offsets[i]:offsets[i+1]].copy())
    counts=np.concatenate(parts,axis=1);total=counts.sum(0);rates=counts.sum(1)/duration
    np.testing.assert_allclose(rates,[r['firing_rate_hz'] for r in rows],atol=1e-12,rtol=1e-10)
    probes=np.array([r['probe_id'] for r in rows]);records=[]
    probe_totals={p:counts[probes==p].sum(0) for p in np.unique(probes)}
    for i,row in enumerate(rows):
        c=counts[i];pop=(total-c)/(n-1);pn=int(np.sum(probes==probes[i]))-1
        pp=(probe_totals[probes[i]]-c)/pn if pn else np.full(c.shape,np.nan)
        left=np.concatenate([part[i,:-1] for part in parts]);right=np.concatenate([part[i,1:] for part in parts])
        vals=[rates[i],*isi_features(trains[i]),float(c.var()/c.mean()) if c.mean()>0 else np.nan,
              float(np.mean(c==0)),corr(left,right),float(pop.mean()),float(pop.std()),corr(c,pop),float(pp.mean()),corr(c,pp)]
        records.append(dict(unit_uid=row['unit_uid'],**dict(zip(FEATURES,[float(v) if np.isfinite(v) else None for v in vals]))))
    after=path.stat();assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns)
    dest=work/'statistics'/short/(entry['session_id']+'.json')
    write_json(dest,dict(dataset=short,session=entry['session_id'],rows=records,windows_sha256=file_digest(shard/'windows.json'),
               source=dict(path=str(path),size=before.st_size,mtime_ns=before.st_mtime_ns)))
    print('STATISTICS_COMPLETE',short,entry['session_id'],flush=True)
    return short,entry['session_id']


def run_stats(args):
    work=args.work.resolve();store=ArtifactStore();base=store.path('analyses',BASE)
    entries=json.loads((work/'inventory.json').read_text());tasks=[]
    for short in ['VB','VC']:
        (work/'statistics'/short).mkdir(parents=True,exist_ok=True)
        entry=next(e for e in entries if e['dataset']==short)
        index=json.loads((store.path('collections',entry['collection_id'])/'index.json').read_text())
        tasks.extend((str(work),short,entry['collection_id'],session) for session in index['sessions'])
    with ProcessPoolExecutor(args.workers,mp_context=mp.get_context('spawn')) as pool: list(pool.map(session_task,tasks))
    for short in ['VB','VC']:
        rows=json.loads((base/'metadata'/f'{short}_rows.json').read_text());lookup={}
        for path in sorted((work/'statistics'/short).glob('*.json')):
            data=json.loads(path.read_text());lookup.update({r['unit_uid']:r for r in data['rows']})
        aligned=[lookup[r['unit_uid']] for r in rows];values=np.array([[r[k] for k in FEATURES] for r in aligned],dtype=float)
        np.testing.assert_allclose(values[:,0],[r['firing_rate_hz'] for r in rows],atol=1e-12)
        np.savez_compressed(work/'statistics'/f'{short}.npz',values=values,names=np.array(FEATURES),unit_uid=np.array([r['unit_uid'] for r in rows]))
        table(work/'statistics'/f'{short}.csv',aligned)
    write_json(work/'statistics/status.json',dict(state='completed',sessions=len(tasks),features=FEATURES,
               windows='Exact existing non-opto embedding windows; no ISIs across recording gaps',all_firing_rates_match=True))


def main(args):
    config=dict(operation='allen_50k_matched_spike_statistics',base_analysis=BASE,features=FEATURES,
                source_sha256=file_digest(__file__),workers=args.workers)
    with tracked_execution(ArtifactStore(),'spike_statistics',config,name='Allen 50k · matched-window spike statistics',group='research-log-50k-20261209'):
        run_stats(args)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=Path,required=True);p.add_argument('--workers',type=int,default=20);args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'): p.error('Authorized compute allocation required')
    main(args)
