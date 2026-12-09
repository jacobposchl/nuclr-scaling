"""Subtract separately predicted VB-only/IBL-only structure from joint VC embeddings."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import time
import numpy as np

from scripts.compare_vc_embedding_similarity import read_vc, linear_cka, write_csv, VARIANTS
from src.artifacts.store import ArtifactStore, digest, file_digest, write_json

EPOCHS=(5,15,30)
SOURCES=('VB-only 10.5M','IBL-only 10.5M')
ALPHAS=(0.,1e-5,1e-4,.001,.01,.1,1.,10.)


def group_folds(groups, n_splits=5, seed=42):
    unique=np.unique(groups)
    assert len(unique)>=n_splits
    shuffled=np.random.default_rng(seed).permutation(unique)
    mapping={g:i%n_splits for i,g in enumerate(shuffled)}
    return np.array([mapping[g] for g in groups],dtype=np.int16)


def ridge_path(x,y,alphas=ALPHAS):
    """Unstandardized, isotropic ridge; penalty relative to mean feature variance."""
    mx,my=x.mean(0),y.mean(0)
    xc,yc=x-mx,y-my
    gram=xc.T@xc/len(x)
    values,vectors=np.linalg.eigh(gram)
    values=np.maximum(values,0)
    projected=vectors.T@(xc.T@yc/len(x))
    scale=np.trace(gram)/len(gram)
    assert scale>0
    for alpha in alphas:
        denominator=values+alpha*scale
        inverse=np.divide(1.,denominator,out=np.zeros_like(denominator),where=denominator>values.max()*1e-12)
        w=vectors@(inverse[:,None]*projected)
        yield alpha,w,my-mx@w


def select_alpha(x,y,groups,seed):
    folds=group_folds(groups,3,seed)
    losses=np.zeros(len(ALPHAS))
    for f in range(3):
        train=folds!=f; val=~train
        assert not set(groups[train])&set(groups[val])
        xv,yv=x[val],y[val]
        # Augment by the intercept so validation losses use exact sufficient statistics.
        design=np.column_stack((xv,np.ones(len(xv))))
        xx=design.T@design; xy=design.T@yv; yy=np.sum(yv*yv)
        for i,(_,w,b) in enumerate(ridge_path(x[train],y[train])):
            weights=np.vstack((w,b))
            error=yy-2*np.sum(weights*xy)+np.sum(weights*(xx@weights))
            assert error>=-1e-7*max(yy,1)
            losses[i]+=max(error,0)
    # Prefer stronger regularization for numerical ties, without looking at outer test data.
    selected=np.flatnonzero(losses<=losses.min()+1e-10*max(losses.min(),1))[-1]
    return ALPHAS[selected],losses/(len(x)*y.shape[1])


def variance_metrics(y,residual):
    total=np.sum((y-y.mean(0))**2)
    error=np.sum(residual**2)
    centered=np.sum((residual-residual.mean(0))**2)
    assert total>0
    return dict(shared_r2=float(1-error/total),residual_energy_fraction=float(error/total),
                variance_removed_fraction=float(1-centered/total),
                residual_variance_fraction=float(centered/total))


def bootstrap_metrics(y,residual,groups):
    unique=np.unique(groups)
    masks=[groups==g for g in unique]
    counts=np.array([m.sum() for m in masks])
    sy=np.array([y[m].sum(0) for m in masks]); sr=np.array([residual[m].sum(0) for m in masks])
    qy=np.array([np.sum(y[m]**2) for m in masks]); qr=np.array([np.sum(residual[m]**2) for m in masks])
    rng=np.random.default_rng(42)
    weights=rng.multinomial(len(unique),np.full(len(unique),1/len(unique)),size=10000)
    n=weights@counts
    denominator=weights@qy-np.sum((weights@sy)**2,axis=1)/n
    sse=weights@qr
    residual_var=sse-np.sum((weights@sr)**2,axis=1)/n
    samples={'shared_r2':1-sse/denominator,'residual_energy_fraction':sse/denominator,
             'variance_removed_fraction':1-residual_var/denominator,
             'residual_variance_fraction':residual_var/denominator}
    result={}
    for name,values in samples.items():
        lo,hi=np.quantile(values,[.025,.975])
        result[name+'_ci_low']=float(lo);result[name+'_ci_high']=float(hi)
    return result


def analyze(task):
    root,source,target,reference,destination,expected_folds=task
    store=ArtifactStore(root)
    rows,x,pooling,px=read_vc(store,source)
    other,y,ypooling,py=read_vc(store,target)
    assert dict(rows=digest(rows),pooling=digest(pooling))==reference
    assert dict(rows=digest(other),pooling=digest(ypooling))==reference
    x,y=x.astype(np.float64),y.astype(np.float64)
    assert x.shape==(39376,256) and y.shape==(39376,512)
    groups=np.array([r['subject_uid'] for r in rows])
    folds=group_folds(groups)
    assert digest(folds.tolist())==expected_folds
    slug='vb_only' if source['variant'].startswith('VB') else 'ibl_only'
    folder=Path(destination)/f'E{target["epoch"]}'/slug
    folder.mkdir(parents=True)
    predicted=np.empty_like(y)
    baseline=np.empty_like(y)
    fold_records,inner_records=[],[]
    for f in range(5):
        train=folds!=f; test=~train
        assert not set(groups[train])&set(groups[test])
        alpha,losses=select_alpha(x[train],y[train],groups[train],42+f)
        _,w,b=next(ridge_path(x[train],y[train],(alpha,)))
        predicted[test]=x[test]@w+b
        baseline[test]=y[train].mean(0)
        residual=y[test]-predicted[test]
        fold_records.append(dict(fold=f,alpha=alpha,training_animals=len(set(groups[train])),
            test_animals=len(set(groups[test])),test_neurons=int(test.sum()),
            residual_original_cka=linear_cka(y[test],residual),
            prediction_original_cka=linear_cka(y[test],predicted[test]),**variance_metrics(y[test],residual)))
        inner_records.extend(dict(outer_fold=f,alpha=a,validation_mse=float(loss)) for a,loss in zip(ALPHAS,losses))
        np.savez_compressed(folder/f'fold_{f}_map.npz',weights=w,intercept=b,alpha=alpha,
            train_mean_x=x[train].mean(0),train_mean_y=y[train].mean(0),
            train_animals=np.unique(groups[train]),test_animals=np.unique(groups[test]))
    residual=y-predicted
    per_animal=[]
    for group in np.unique(groups):
        mask=groups==group
        per_animal.append(dict(animal=group,fold=int(folds[mask][0]),neurons=int(mask.sum()),
            residual_original_cka=linear_cka(y[mask],residual[mask]),**variance_metrics(y[mask],residual[mask])))
    # Save cross-fitted residuals with their exact cohort ordering and fold membership.
    np.save(folder/'residual_embeddings.npy',residual.astype(np.float32))
    np.save(folder/'folds.npy',folds)
    write_csv(folder/'fold_metrics.csv',fold_records)
    write_csv(folder/'inner_validation.csv',inner_records)
    write_csv(folder/'per_animal.csv',per_animal)
    record=dict(epoch=target['epoch'],source=source['variant'],target='Joint 42M',neurons=len(y),animals=len(set(groups)),
        **variance_metrics(y,residual),**bootstrap_metrics(y,residual,groups),
        shared_r2_vs_training_mean=float(1-np.sum(residual**2)/np.sum((y-baseline)**2)),
        residual_original_cka=linear_cka(y,residual),prediction_original_cka=linear_cka(y,predicted),
        mean_within_animal_residual_original_cka=float(np.mean([r['residual_original_cka'] for r in per_animal])),
        residual_prediction_cross_term_fraction=float(2*np.sum((residual-residual.mean(0))*(predicted-predicted.mean(0)))/np.sum((y-y.mean(0))**2)))
    write_json(folder/'metrics.json',record)
    write_json(folder/'provenance.json',dict(source=source,target=target,source_payloads=px,target_payloads=py,reference=reference))
    print(f'E{target["epoch"]} minus {source["variant"]}: removed {record["variance_removed_fraction"]:.4f}; residual {record["residual_variance_fraction"]:.4f}',flush=True)
    return record


def render(folder,metrics):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,2,figsize=(10,5),sharey=True)
    for ax,source in zip(axes,SOURCES):
        rows=sorted([r for r in metrics if r['source']==source],key=lambda r:r['epoch'])
        vals=np.array([r['residual_variance_fraction'] for r in rows])*100
        removed=100-vals
        lo=np.array([r['residual_variance_fraction_ci_low'] for r in rows])*100
        hi=np.array([r['residual_variance_fraction_ci_high'] for r in rows])*100
        ax.bar(range(3),vals,color='#11867C',label='Residual variance')
        ax.bar(range(3),removed,bottom=vals,color='#CCD8E8',label='Variance removed')
        ax.errorbar(range(3),vals,yerr=[vals-lo,hi-vals],fmt='none',ecolor='#222222',capsize=4)
        for i,(r,v) in enumerate(zip(rows,vals)):
            ax.text(i,v/2,f'{v:.1f}%\nremaining',ha='center',va='center',color='white',fontweight='bold')
            ax.text(i,v+(100-v)/2,f'{100-v:.1f}%\nremoved',ha='center',va='center',color='#26374D')
        ax.set_title('Remove structure predicted by '+source.split(' 10')[0],fontsize=11,fontweight='bold')
        ax.set_xticks(range(3),['E5','E15','E30']);ax.set_xlabel('Matched pretraining checkpoint')
        ax.set_ylim(0,100)
    axes[0].set_ylabel('Joint 42M embedding variance (%)')
    fig.suptitle('How much joint VC structure remains after linear subtraction?',fontsize=14)
    fig.text(.08,.035,'Same 39,376 VC neurons; 57 animals. Five outer animal folds; ridge strength selected in three inner folds.\n'
             'Bars show centered variance reduction, not biological information. 95% animal-bootstrap intervals condition on fitted maps.',fontsize=9,color='#555555')
    fig.tight_layout(rect=(0,.12,1,.92))
    for ext in ('png','pdf','svg'):fig.savefig(folder/f'joint_residual_variance.{ext}',dpi=200)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store',type=Path,required=True)
    parser.add_argument('--source-analysis',required=True)
    parser.add_argument('--collections',type=Path,required=True)
    parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    assert os.environ.get('SLURM_JOB_ID') and os.environ.get('SLURM_STEP_ID')
    assert 1<=args.workers<=int(os.environ['SLURM_CPUS_PER_TASK'])
    started=time.monotonic();store=ArtifactStore(args.store)
    parent=store.read('analyses',args.source_analysis,verify=True)
    reference=parent['recipe']['reference']
    entries=[e for e in json.loads(args.collections.read_text()) if e['epoch'] in EPOCHS]
    for e in entries:e['variant'],e['dimension']=VARIANTS[e['label'].rsplit('-E',1)[0]]
    rows,_,pooling,_=read_vc(store,entries[0],embeddings=False)
    assert dict(rows=digest(rows),pooling=digest(pooling))==reference
    folds=group_folds(np.array([r['subject_uid'] for r in rows]))
    recipe=dict(operation='joint_vc_crossfitted_linear_subtraction_v1',source_analysis=args.source_analysis,
        models=entries,epochs=EPOCHS,reference=reference,sources=SOURCES,alphas=ALPHAS,
        folds_sha256=digest(folds.tolist()),runner_sha256=file_digest(__file__),
        reader_sha256=file_digest(Path(__file__).with_name('compare_vc_embedding_similarity.py')),
        method='Separate unstandardized multioutput ridge maps from VB-only or IBL-only to Joint42M; intercept; regularization relative to mean source feature variance',
        validation='Five outer animal folds; three inner animal folds select ridge by neuron-weighted MSE; tie prefers stronger penalty; seed42; no outer evaluation tuning',
        residual='Joint embedding minus out-of-animal predicted embedding; no simultaneous removal or nonlinear information removal',
        variance='Primary centered residual variance / centered original variance; also out-of-fold SSE/SST and training-mean baseline R2; no clipping',
        uncertainty='10000 animal resamples of fixed out-of-fold residuals; seed42; no refitting within bootstrap',
        caveats=['Joint encoder already saw VC; animal holdout applies only to the mapping.',
                 'Residual may contain nonlinear shared signal, mapping error, noise, and distinct information.',
                 'Cross-fitted predicted and residual components need not be orthogonal; variance reduction is not predicted-component energy.',
                 'Model sizes and dataset exposure differ. No biological labels or decoders are used.',
                 'VC-only explicitly excluded at user request.'])
    args.work.mkdir(parents=True,exist_ok=True)
    with store.build('analyses',recipe,'Joint VC residuals after separate VB-only and IBL-only linear subtraction',
                     [dict(kind='analyses',id=args.source_analysis)]) as (stage,aid):
        if stage is not None:
            shutil.copyfile(__file__,stage/'runner.py')
            write_csv(stage/'cohort.csv',[dict(unit_uid=r['unit_uid'],animal=r['subject_uid'],session=r['session_uid'],outer_fold=int(f)) for r,f in zip(rows,folds)])
            tasks=[]
            for epoch in EPOCHS:
                target=next(e for e in entries if e['epoch']==epoch and e['variant']=='Joint 42M')
                for name in SOURCES:
                    source=next(e for e in entries if e['epoch']==epoch and e['variant']==name)
                    tasks.append((str(store.root),source,target,reference,str(stage),recipe['folds_sha256']))
            metrics=[]
            with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn')) as pool:
                for future in as_completed([pool.submit(analyze,t) for t in tasks]):metrics.append(future.result())
            metrics.sort(key=lambda r:(r['source'],r['epoch']))
            write_csv(stage/'metrics.csv',metrics)
            render(stage,metrics)
            write_json(stage/'index.json',dict(comparisons=len(metrics),epochs=EPOCHS,sources=SOURCES,neurons=len(rows),animals=57,caveats=recipe['caveats']))
    result=dict(state='completed',analysis_id=aid,path=str(store.path('analyses',aid)),elapsed_seconds=time.monotonic()-started)
    write_json(args.work/'completed.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':main()
