"""Held-out firing-rate prediction of source-matched joint residual embeddings."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import csv
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import time
import numpy as np
from sklearn.preprocessing import SplineTransformer

from scripts.residualize_joint_dataset_embeddings import load_dataset
from scripts.residualize_joint_vc_embeddings import group_folds,ridge_path
from scripts.compare_vc_embedding_similarity import write_csv
from src.artifacts.store import ArtifactStore,digest,file_digest,write_json


def crossfit_training_residuals(x,y,groups,alpha,seed):
    folds=group_folds(groups,3,seed)
    residual=np.empty_like(y)
    audit=[]
    for f in range(3):
        train=folds!=f;test=~train
        assert not set(groups[train])&set(groups[test])
        _,w,b=next(ridge_path(x[train],y[train],(alpha,)))
        residual[test]=y[test]-x[test]@w-b
        audit.append(dict(inner_fold=f,train_animals=sorted(set(groups[train])),test_animals=sorted(set(groups[test]))))
    return residual,audit


def rate_design(log_rate,kind,knots=None):
    log_rate=np.asarray(log_rate).reshape(-1,1)
    if kind=='linear':return np.column_stack((np.ones(len(log_rate)),log_rate)),None
    if knots is None:knots=np.quantile(log_rate[:,0],np.linspace(0,1,6))
    assert np.all(np.diff(knots)>0)
    spline=SplineTransformer(knots=np.asarray(knots).reshape(-1,1),degree=3,include_bias=False,extrapolation='linear')
    # Explicit knots fix the transformation independently of the evaluation rates.
    spline.fit(np.array([[knots[0]],[knots[-1]]]))
    return np.column_stack((np.ones(len(log_rate)),spline.transform(log_rate))),knots


def fit_rate_heads(train_rates,train_residual,test_rates):
    train_log=np.log1p(train_rates);test_log=np.log1p(test_rates)
    result={}
    for kind in ('linear','spline'):
        design,knots=rate_design(train_log,kind)
        test_design,_=rate_design(test_log,kind,knots)
        coef=np.linalg.lstsq(design,train_residual,rcond=None)[0]
        result[kind]=dict(prediction=test_design@coef,coef=coef,knots=knots)
    return result


def score_interval(residual,baseline_sse,model_sse,groups):
    unique=np.unique(groups)
    masks=[groups==g for g in unique]
    count=np.array([m.sum() for m in masks])
    sums=np.array([residual[m].sum(0) for m in masks])
    squares=np.array([np.sum(residual[m]**2) for m in masks])
    null=np.array([baseline_sse[m].sum() for m in masks])
    error=np.array([model_sse[m].sum() for m in masks])
    denominator=float(np.sum((residual-residual.mean(0))**2))
    assert denominator>0
    weights=np.random.default_rng(42).multinomial(len(unique),np.full(len(unique),1/len(unique)),size=10000)
    boot_den=weights@squares-np.sum((weights@sums)**2,axis=1)/(weights@count)
    boot=(weights@(null-error))/boot_den
    lo,hi=np.quantile(boot,[.025,.975])
    return dict(rate_explained_fraction=float((null.sum()-error.sum())/denominator),
        rate_explained_ci_low=float(lo),rate_explained_ci_high=float(hi),
        ordinary_r2=float(1-error.sum()/denominator),baseline_r2=float(1-null.sum()/denominator),
        denominator_variance_sum=denominator)


def analyze(task):
    root,parent_id,slug,epoch,destination=task
    store=ArtifactStore(root);parent=store.path('analyses',parent_id);part=parent/slug/f'E{epoch}'
    provenance=json.loads((part/'provenance.json').read_text());dataset=provenance['dataset']
    rows,x,pooling,px,_=load_dataset(store,provenance['source'],dataset)
    other,y,ypooling,py,_=load_dataset(store,provenance['target'],dataset)
    assert dict(rows=digest(rows),pooling=digest(pooling))==provenance['reference']
    assert dict(rows=digest(other),pooling=digest(ypooling))==provenance['reference']
    x,y=x.astype(np.float64),y.astype(np.float64)
    groups=np.array([r['subject_uid'] for r in rows]);rates=np.array([r['firing_rate_hz'] for r in rows])
    assert np.all(np.isfinite(rates)) and np.all(rates>0)
    folds=np.load(part/'folds.npy');np.testing.assert_array_equal(folds,group_folds(groups))
    saved_residual=np.load(part/'residual_embeddings.npy',mmap_mode='r')
    residual=np.empty_like(y)
    null_sse=np.empty(len(y));errors={kind:np.empty(len(y)) for kind in ('linear','spline')}
    folder=Path(destination)/slug/f'E{epoch}';folder.mkdir(parents=True)
    audits=[];fold_metrics=[]
    for f in range(5):
        train=folds!=f;test=~train
        with np.load(part/f'fold_{f}_map.npz') as mapping:
            assert set(mapping['train_animals'])==set(groups[train])
            assert set(mapping['test_animals'])==set(groups[test])
            alpha=float(mapping['alpha'])
            residual[test]=y[test]-x[test]@mapping['weights']-mapping['intercept']
        np.testing.assert_allclose(residual[test],saved_residual[test],rtol=1e-6,atol=1e-7)
        training_residual,audit=crossfit_training_residuals(x[train],y[train],groups[train],alpha,42+f)
        for record in audit:
            assert not (set(record['train_animals'])|set(record['test_animals']))&set(groups[test])
        audits.append(dict(outer_fold=f,alpha=alpha,outer_test_animals=sorted(set(groups[test])),inner_maps=audit))
        heads=fit_rate_heads(rates[train],training_residual,rates[test])
        mean=training_residual.mean(0)
        null_sse[test]=np.sum((residual[test]-mean)**2,axis=1)
        model_arrays=dict(training_residual_mean=mean,train_animals=np.unique(groups[train]),test_animals=np.unique(groups[test]))
        denominator=np.sum((residual[test]-residual[test].mean(0))**2)
        for kind,head in heads.items():
            errors[kind][test]=np.sum((residual[test]-head['prediction'])**2,axis=1)
            model_arrays[kind+'_coef']=head['coef']
            if head['knots'] is not None:model_arrays[kind+'_knots']=head['knots']
            fold_metrics.append(dict(outer_fold=f,rate_model=kind,test_neurons=int(test.sum()),
                test_animals=len(set(groups[test])),rate_explained_fraction=float((null_sse[test].sum()-errors[kind][test].sum())/denominator)))
        np.savez_compressed(folder/f'fold_{f}_rate_heads.npz',**model_arrays)
    original_variance=np.sum((y-y.mean(0))**2)
    parent_fraction=json.loads((part/'metrics.json').read_text())['residual_variance_fraction']
    assert abs(np.sum((residual-residual.mean(0))**2)/original_variance-parent_fraction)<1e-10
    metrics=[]
    for kind in ('linear','spline'):
        values=score_interval(residual,null_sse,errors[kind],groups)
        metrics.append(dict(dataset=dataset,slug=slug,epoch=epoch,rate_model=kind,neurons=len(rows),animals=len(set(groups)),
            **values,original_variance_fraction_explained=values['rate_explained_fraction']*parent_fraction,
            parent_residual_variance_fraction=parent_fraction))
    np.savez_compressed(folder/'prediction_errors.npz',rates=rates,animals=groups,folds=folds,
        unit_uid=np.array([r['unit_uid'] for r in rows]),baseline_sse=null_sse,linear_sse=errors['linear'],spline_sse=errors['spline'])
    write_json(folder/'fold_audit.json',audits);write_csv(folder/'fold_metrics.csv',fold_metrics)
    write_json(folder/'metrics.json',metrics)
    write_json(folder/'provenance.json',dict(parent=parent_id,parent_part=f'{slug}/E{epoch}',source_payloads=px,target_payloads=py,
        reference=provenance['reference']))
    print(f'{slug.upper()} E{epoch}: linear {100*metrics[0]["rate_explained_fraction"]:.3f}%, smooth {100*metrics[1]["rate_explained_fraction"]:.3f}% of residual variance',flush=True)
    return metrics


def render(folder,metrics):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42,'svg.fonttype':'none'})
    selected=[r for r in metrics if r['rate_model']=='spline']
    lower=min(0,min(r['rate_explained_ci_low']*100 for r in selected)*1.2)
    upper=max(5,max(r['rate_explained_ci_high']*100 for r in selected)*1.3)
    fig,axes=plt.subplots(1,2,figsize=(9.5,5.2),sharey=True)
    for i,(ax,slug,label,color) in enumerate(zip(axes,('vb','ibl'),('VB','IBL'),('#2459A6','#11867C'))):
        rows=sorted([r for r in selected if r['slug']==slug],key=lambda r:r['epoch'])
        values=np.array([r['rate_explained_fraction'] for r in rows])*100
        lo=np.array([r['rate_explained_ci_low'] for r in rows])*100
        hi=np.array([r['rate_explained_ci_high'] for r in rows])*100
        ax.bar(range(3),values,width=.62,color=color,zorder=3)
        ax.errorbar(range(3),values,yerr=[values-lo,hi-values],fmt='none',ecolor='#29323D',capsize=4,zorder=4)
        for j,(v,h) in enumerate(zip(values,hi)):
            ax.text(j,h+.025*(upper-lower),f'{v:.1f}%',ha='center',va='bottom',fontweight='bold',fontsize=12)
        ax.text(-.10,1.10,'AB'[i],transform=ax.transAxes,fontweight='bold',fontsize=15)
        ax.set_title(f'{label} residual structure',loc='left',pad=29,fontsize=12,fontweight='bold')
        ax.text(0,1.035,f'After {label}-only → joint subtraction',transform=ax.transAxes,color='#555555',fontsize=10)
        ax.set_xticks(range(3),['E5','E15','E30']);ax.set_xlabel('Pretraining checkpoint',labelpad=9)
        ax.set_ylim(lower,upper);ax.grid(axis='y',color='#E5E8EB',zorder=0);ax.axhline(0,color='#999999',linewidth=.8)
        ax.spines['left'].set_color('#AAAAAA');ax.spines['bottom'].set_color('#AAAAAA')
    axes[0].set_ylabel('Residual variance explained by rate (%)',labelpad=10)
    fig.suptitle('Firing-rate information in the remaining joint structure',x=.085,y=.97,ha='left',fontsize=15,fontweight='bold')
    fig.text(.085,.083,'Smooth rate-only prediction; denominator is the remaining embedding variance.',fontsize=9.5,color='#555555')
    fig.text(.085,.045,'Animals held out through both steps; 95% animal-bootstrap intervals.',fontsize=9.5,color='#555555')
    fig.subplots_adjust(left=.085,right=.98,bottom=.23,top=.75,wspace=.18)
    for ext in ('png','pdf','svg'):fig.savefig(folder/f'residual_rate_fraction.{ext}',dpi=240,facecolor='white')
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store',type=Path,required=True);parser.add_argument('--parent',required=True)
    parser.add_argument('--work',type=Path,required=True);parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    assert os.environ.get('SLURM_JOB_ID') and os.environ.get('SLURM_STEP_ID')
    assert 1<=args.workers<=int(os.environ['SLURM_CPUS_PER_TASK'])
    started=time.monotonic();store=ArtifactStore(args.store);store.read('analyses',args.parent,verify=True)
    recipe=dict(operation='source_matched_joint_residual_rate_v1',parent=args.parent,epochs=[5,15,30],
        runner_sha256=file_digest(__file__),mapping_helper_sha256=file_digest(Path(__file__).with_name('residualize_joint_vc_embeddings.py')),
        reader_sha256=file_digest(Path(__file__).with_name('residualize_joint_dataset_embeddings.py')),
        rate='Saved full-window firing_rate_hz for each neuron; log1p transformation',
        models=['intercept + linear log1p(rate)','intercept + cubic B-spline of log1p(rate), six training-quantile knots, linear extrapolation'],
        validation='Reuse five outer animal folds and their maps; rebuild three-fold cross-fitted residuals inside outer training animals using its selected ridge alpha; fit rate heads on those residuals; outer test animals excluded from all fits',
        score='Held-out SSE reduction relative to the training-residual-mean predictor divided by pooled centered residual variance; no clipping; ordinary R2 also saved',
        uncertainty='10000 animal bootstrap resamples of fixed predictions; no refitting; seed42',
        caveats=['Rate-associated predictable variation is not causal attribution or total mutual information.',
                 'Outer encoder checkpoints already saw their original pretrain animals.',
                 'Inner training residuals use smaller mapping-training cohorts than outer test residuals.',
                 'Rate-head complexity fixed in advance; no epoch or rate-model selection using outer test results.'])
    args.work.mkdir(parents=True,exist_ok=True)
    with store.build('analyses',recipe,'Firing-rate information in VB and IBL joint residuals',[dict(kind='analyses',id=args.parent)]) as (stage,aid):
        if stage is not None:
            shutil.copyfile(__file__,stage/'runner.py')
            metrics=[]
            tasks=[(str(store.root),args.parent,s,e,str(stage)) for s in ('vb','ibl') for e in (5,15,30)]
            with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn')) as pool:
                for future in as_completed([pool.submit(analyze,t) for t in tasks]):metrics.extend(future.result())
            metrics.sort(key=lambda r:(r['slug'],r['epoch'],r['rate_model']))
            write_csv(stage/'metrics.csv',metrics);render(stage,metrics)
            write_json(stage/'index.json',dict(comparisons=6,rate_model_results=12,parent=args.parent,caveats=recipe['caveats']))
    result=dict(state='completed',analysis_id=aid,path=str(store.path('analyses',aid)),elapsed_seconds=time.monotonic()-started)
    write_json(args.work/'completed.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':main()
