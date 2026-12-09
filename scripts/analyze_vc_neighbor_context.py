"""Separate within-recording from cross-recording neighborhood agreement changes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import time
import numpy as np

from scripts.compare_vc_embedding_similarity import (
    NAMES, VARIANTS, read_vc, remove_effects, normalized, neighbor_overlap, write_csv,
)
from scripts.analyze_vc_global_local import paired_summary, PAIRS, MODES
from src.artifacts.store import ArtifactStore, digest, file_digest, write_json


def constrained_neighbors(x, queries, sessions, k=50):
    results = {c: np.empty((len(queries), k), dtype=int) for c in ('within_recording', 'cross_recording')}
    for start in range(0, len(queries), 64):
        q = queries[start:start+64]
        scores = x[q] @ x.T
        same = sessions[q, None] == sessions[None, :]
        for constraint in results:
            allowed = same.copy() if constraint == 'within_recording' else ~same
            allowed[np.arange(len(q)), q] = False
            assert np.all(allowed.sum(axis=1) >= k)
            values = np.where(allowed, scores, -np.inf)
            indices = np.argpartition(-values, k-1, axis=1)[:, :k]
            order = np.argsort(-np.take_along_axis(values, indices, axis=1), axis=1, kind='stable')
            indices = np.take_along_axis(indices, order, axis=1)
            assert np.all(np.isfinite(np.take_along_axis(values, indices, axis=1)))
            results[constraint][start:start+len(q)] = indices
    return results


def worker(task):
    root, source_id, epoch, entries, destination, reference = task
    store = ArtifactStore(root)
    source = store.path('analyses', source_id)
    folder = Path(destination)/f'epoch_{epoch}'
    folder.mkdir()
    local, composition, payloads = [], [], {}
    for mode in MODES:
        with np.load(source/f'epoch_{epoch}'/f'{mode}_measurements.npz') as old:
            queries = old['queries'].copy()
            saved = dict(queries=queries, model_names=np.array(NAMES))
            models = {}
            for i, name in enumerate(NAMES):
                entry = next(e for e in entries if e['variant']==name)
                rows, x, pooling, consumed = read_vc(store, entry)
                assert dict(rows=digest(rows),pooling=digest(pooling)) == reference
                payloads[name] = dict(collection_id=entry['collection_id'],payloads=consumed)
                sessions = np.array([r['session_uid'] for r in rows])
                probes = np.array([r['probe_uid'] for r in rows])
                rates = np.array([r['firing_rate_hz'] for r in rows])
                x = normalized(remove_effects(x,sessions,rates,mode))
                constrained = constrained_neighbors(x, queries, sessions)
                constrained['all_neurons'] = old[f'model_{i}_neighbors'].copy()
                models[name] = constrained
                for constraint, neighbors in constrained.items():
                    assert all(len(set(n))==50 and q not in n for q,n in zip(queries,neighbors))
                    saved[f'model_{i}_{constraint}'] = neighbors
                for k in (10,50):
                    neighbors = constrained['all_neurons'][:,:k]
                    same_session = sessions[neighbors] == sessions[queries,None]
                    same_probe = probes[neighbors] == probes[queries,None]
                    assert np.all(~same_probe | same_session)
                    composition.append(dict(epoch=epoch,mode=mode,encoder=name,k=k,
                        same_recording_fraction=float(same_session.mean()),
                        same_probe_fraction=float(same_probe.mean()),
                        other_probe_same_recording_fraction=float((same_session & ~same_probe).mean())))
            for ia,ib in PAIRS:
                for constraint in ('all_neurons','within_recording','cross_recording'):
                    for k in (10,50):
                        values = neighbor_overlap(models[NAMES[ia]][constraint],models[NAMES[ib]][constraint],k)
                        if constraint == 'all_neurons':
                            assert np.allclose(values,old[f'pair_{min(ia,ib)}_{max(ia,ib)}_overlap{k}'])
                        same_probe_shared = np.array([sum(probes[n]==probes[q] for n in set(a[:k]) & set(b[:k]))/k
                            for q,a,b in zip(queries,models[NAMES[ia]][constraint],models[NAMES[ib]][constraint])])
                        same_rec_shared = np.array([sum(sessions[n]==sessions[q] for n in set(a[:k]) & set(b[:k]))/k
                            for q,a,b in zip(queries,models[NAMES[ia]][constraint],models[NAMES[ib]][constraint])])
                        for session in np.unique(sessions[queries]):
                            mask = sessions[queries]==session
                            local.append(dict(epoch=epoch,mode=mode,encoder_a=NAMES[ia],encoder_b=NAMES[ib],
                                constraint=constraint,k=k,session=session,queries=int(mask.sum()),
                                overlap=float(values[mask].mean()),
                                same_probe_shared_per_k=float(same_probe_shared[mask].mean()),
                                other_probe_same_recording_shared_per_k=float((same_rec_shared-same_probe_shared)[mask].mean())))
            np.savez_compressed(folder/f'{mode}_neighbors.npz',**saved)
        print(f'E{epoch} {mode}: constrained neighbors complete',flush=True)
    write_json(folder/'provenance.json',payloads)
    return local,composition


def render(folder, summaries):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,3,figsize=(12,4.5),sharey=True)
    for ax,(ia,ib) in zip(axes,PAIRS):
        for j,mode in enumerate(MODES):
            rows=[next(r for r in summaries if r['mode']==mode and r['encoder_a']==NAMES[ia]
                       and r['encoder_b']==NAMES[ib] and r['constraint']==c and r['k']==50 and r['metric']=='overlap')
                  for c in ('all_neurons','within_recording','cross_recording')]
            values=np.array([r['delta'] for r in rows])*100
            lo=np.array([r['delta_ci_low'] for r in rows])*100
            hi=np.array([r['delta_ci_high'] for r in rows])*100
            ax.errorbar(np.arange(3)+(j-.5)*.16,values,yerr=[values-lo,hi-values],fmt='os'[j],capsize=4,
                        color=('#2459A6','#11867C')[j],label=('Original','Session + rate adjusted')[j])
        ax.axhline(0,color='#999999',linewidth=1)
        ax.set_xticks(range(3),['All\nneurons','Within\nrecording','Across\nrecordings'])
        ax.set_title(f"{NAMES[ia].split(' 10')[0]} vs {NAMES[ib].replace(' 42M','').split(' 10')[0]}",fontsize=11,fontweight='bold')
        ax.grid(axis='y',alpha=.2)
        ax.set_xlabel('Eligible neighbors')
    axes[0].set_ylabel('Change in shared top-50 neighbors\nEpoch 30 − epoch 5 (percentage points)')
    axes[0].legend(frameon=False,fontsize=9)
    fig.suptitle('Does neighborhood agreement improve across recordings?',fontsize=15)
    fig.text(.07,.025,'Exact neighbor searches repeated within each eligible pool. Equal weight per recording.\n'
             '95% paired bootstrap intervals across 57 recordings; fixed encoders and candidate pool.',fontsize=9,color='#555555')
    fig.tight_layout(rect=(0,.11,1,.92))
    for ext in ('png','pdf','svg'):fig.savefig(folder/f'neighbor_context_changes.{ext}',dpi=200)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store',type=Path,required=True)
    parser.add_argument('--source',required=True)
    parser.add_argument('--diagnostic',required=True)
    parser.add_argument('--collections',type=Path,required=True)
    parser.add_argument('--work',type=Path,required=True)
    args=parser.parse_args()
    assert os.environ.get('SLURM_JOB_ID') and os.environ.get('SLURM_STEP_ID')
    assert int(os.environ['SLURM_CPUS_PER_TASK'])>=2
    started=time.monotonic()
    store=ArtifactStore(args.store)
    manifest=store.read('analyses',args.source,verify=True)
    entries=[e for e in json.loads(args.collections.read_text()) if e['epoch'] in (5,30)]
    for e in entries:e['variant'],e['dimension']=VARIANTS[e['label'].rsplit('-E',1)[0]]
    assert len(entries)==6
    recipe=dict(operation='vc_neighbor_context_v1',source=args.source,diagnostic=args.diagnostic,
        runner_sha256=file_digest(__file__),helper_sha256=file_digest(Path(__file__).with_name('analyze_vc_global_local.py')),
        candidates=['all_neurons','within_recording','cross_recording'],epochs=[5,30],modes=MODES,
        method='Exact cosine top 50 after excluding self and disallowed recording identities; same 1024 queries and 39376 candidate neurons as source',
        inference='10000 paired recording resamples, equal recording weight, seed42; conditional on fixed encoders and candidate pool')
    with store.build('analyses',recipe,'VC neighborhood agreement within and across recordings',
                     [dict(kind='analyses',id=i) for i in (args.source,args.diagnostic)]) as (stage,aid):
        if stage is not None:
            shutil.copyfile(__file__,stage/'runner.py')
            local,composition=[],[]
            tasks=[(str(store.root),args.source,e,[r for r in entries if r['epoch']==e],str(stage),manifest['recipe']['reference']) for e in (5,30)]
            with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn')) as pool:
                for values,comps in pool.map(worker,tasks):local.extend(values);composition.extend(comps)
            summaries=[]
            for mode in MODES:
                for ia,ib in PAIRS:
                    for constraint in ('all_neurons','within_recording','cross_recording'):
                        for k in (10,50):
                            selected=[r for r in local if r['mode']==mode and r['encoder_a']==NAMES[ia]
                                      and r['encoder_b']==NAMES[ib] and r['constraint']==constraint and r['k']==k]
                            before=sorted([r for r in selected if r['epoch']==5],key=lambda r:r['session'])
                            after=sorted([r for r in selected if r['epoch']==30],key=lambda r:r['session'])
                            assert [r['session'] for r in before]==[r['session'] for r in after]
                            for metric in ('overlap','same_probe_shared_per_k','other_probe_same_recording_shared_per_k'):
                                summaries.append(dict(mode=mode,encoder_a=NAMES[ia],encoder_b=NAMES[ib],constraint=constraint,k=k,
                                    metric=metric,**paired_summary([r[metric] for r in before],[r[metric] for r in after])))
            write_csv(stage/'local_by_session.csv',local)
            write_csv(stage/'paired_changes.csv',summaries)
            write_csv(stage/'neighbor_composition.csv',composition)
            render(stage,summaries)
            write_json(stage/'index.json',dict(recordings=57,neurons=39376,queries=1024,
                caveats=['Eligible pool sizes differ; compare epoch changes within each constraint, not absolute levels across constraints.',
                         'Same-recording or same-probe agreement could reflect biology or recording/context effects; causality unresolved.',
                         'No new encoder training, biological label decoding, or seed replication.']))
    args.work.mkdir(parents=True,exist_ok=True)
    result=dict(state='completed',analysis_id=aid,path=str(store.path('analyses',aid)),elapsed_seconds=time.monotonic()-started)
    write_json(args.work/'completed.json',result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
