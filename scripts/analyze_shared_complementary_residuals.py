"""Inductive E30 shared/complementary structure in three matched 10.5M encoders."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import time

import numpy as np
from scipy import linalg

from scripts.decode_pretrain_eval_regions import load_collection, write_csv, DATASETS
from scripts.residualize_joint_vc_embeddings import group_folds, ridge_path, ALPHAS
from src.artifacts.store import ArtifactStore, digest, file_digest, implementation_stamp, write_json

PARENT = '2027698ec1c4a2aa587750918ffce7fe0b12b371a02d9f275a165045d5e29942'
THRESHOLDS = (.8, .9, .95)
CCA_RIDGE = .001
KINDS = ('vb', 'ibl', 'both', 'ibl_to_vb', 'vb_to_ibl', 'raw_both')


def correlations(x, y):
    x = x - x.mean(0); y = y - y.mean(0)
    den = np.sqrt(np.sum(x*x, axis=0)*np.sum(y*y, axis=0))
    return np.divide(np.sum(x*y, axis=0), den, out=np.zeros(x.shape[1]), where=den > 1e-20)


def cca_fit(x, y):
    mx, my = x.mean(0), y.mean(0)
    a, b = x-mx, y-my
    xx, yy, xy = a.T@a/len(a), b.T@b/len(a), a.T@b/len(a)
    def whiten(c):
        vals, vecs = linalg.eigh(c)
        penalty = CCA_RIDGE*np.trace(c)/len(c)
        if penalty <= 0: raise ValueError('Degenerate encoder')
        return (vecs/np.sqrt(np.maximum(vals,0)+penalty))@vecs.T
    wx, wy = whiten(xx), whiten(yy)
    u, singular, vt = linalg.svd(wx@xy@wy, full_matrices=False)
    ax, ay = wx@u, wy@vt.T
    # Normalize actual training score variance, retaining paired signs.
    ax /= np.sqrt(np.maximum(np.sum(ax*(xx@ax),axis=0),1e-30))
    ay /= np.sqrt(np.maximum(np.sum(ay*(yy@ay),axis=0),1e-30))
    return dict(mx=mx,my=my,ax=ax,ay=ay,regularized_correlations=singular)


def cca_scores(model, x, y, k=None):
    return (x-model['mx'])@model['ax'][:,:k], (y-model['my'])@model['ay'][:,:k]


def rank_validation(x, y, groups, seed=42):
    folds = group_folds(groups,3,seed)
    curves = []
    for f in range(3):
        a, b = folds != f, folds == f
        model = cca_fit(x[a],y[a])
        sx, sy = cca_scores(model,x[b],y[b])
        curves.append(correlations(sx,sy))
    return np.array(curves)


def choose_rank(curves, threshold):
    # Ordered leading prefix: do not cherry-pick isolated later components.
    below = np.flatnonzero(curves.mean(0) < threshold)
    return int(below[0]) if len(below) else curves.shape[1]


def path(x, y):
    if x.shape[1] == 0 or np.sum(np.var(x,axis=0)) < 1e-24:
        for alpha in ALPHAS: yield alpha,np.zeros((x.shape[1],y.shape[1])),y.mean(0)
    else:
        yield from ridge_path(x,y)


def ols(x,y):
    _,w,b = next(path(x,y))
    return w,b


def fit_shared(x,y,j,cca,k):
    u,v = cca_scores(cca,x,y,k)
    s = (u+v)/2
    wx,bx = ols(u,x); wy,by = ols(v,y); wj,bj = ols(s,j)
    return dict(cca=cca,k=k,wx=wx,bx=bx,wy=wy,by=by,wj=wj,bj=bj)


def residuals(model,x,y,j):
    u,v = cca_scores(model['cca'],x,y,model['k'])
    shared_j = ((u+v)/2)@model['wj']+model['bj']
    # Each single view loses its own corresponding canonical subspace.
    # Regressing both views on their average would force anticorrelated residuals.
    return x-u@model['wx']-model['bx'], y-v@model['wy']-model['by'], j-shared_j, shared_j


def designs(kind, rx,ry,rj,x,y,j):
    if kind=='both':return np.column_stack((rx,ry)),rj
    if kind=='raw_both':return np.column_stack((x,y)),j
    return {'vb':(rx,rj),'ibl':(ry,rj),'ibl_to_vb':(ry,rx),'vb_to_ibl':(rx,ry)}[kind]


def cv_losses(train_x,train_y,val_x,val_y):
    d = np.column_stack((val_x,np.ones(len(val_x))))
    xx,xy,yy = d.T@d,d.T@val_y,float(np.sum(val_y*val_y))
    losses = []
    for alpha,w,b in path(train_x,train_y):
        weights = np.vstack((w,b))
        loss = yy-2*np.sum(weights*xy)+np.sum(weights*(xx@weights))
        if loss < -1e-7*max(yy,1): raise ValueError('Invalid CV SSE')
        losses.append(max(float(loss),0))
    return np.array(losses)


def select_penalties(x,y,j,groups,threshold,folder):
    folds = group_folds(groups,3,42)
    totals = {kind:np.zeros(len(ALPHAS)) for kind in KINDS}
    records, ranks = [], []
    for f in range(3):
        a,b = folds != f,folds == f
        if set(groups[a]) & set(groups[b]): raise ValueError('Animal leakage')
        # The entire shared-space construction is refit inside each outer fold.
        curves = rank_validation(x[a],y[a],groups[a],seed=100+f)
        k = choose_rank(curves,threshold)
        shared = fit_shared(x[a],y[a],j[a],cca_fit(x[a],y[a]),k)
        ra = residuals(shared,x[a],y[a],j[a])[:3]
        rb = residuals(shared,x[b],y[b],j[b])[:3]
        ranks.append(dict(fold=f,rank=k,train_animals=len(set(groups[a])),validation_animals=len(set(groups[b]))))
        for kind in KINDS:
            tx,ty = designs(kind,*ra,x[a],y[a],j[a])
            vx,vy = designs(kind,*rb,x[b],y[b],j[b])
            losses = cv_losses(tx,ty,vx,vy)
            totals[kind] += losses
            records.extend(dict(fold=f,kind=kind,alpha=alpha,mse=float(loss/(len(vy)*vy.shape[1])))
                           for alpha,loss in zip(ALPHAS,losses))
        print(f'CV {folder.name} {folder.parent.name} fold={f+1}/3 rank={k}',flush=True)
    selected = {}
    for kind,losses in totals.items():
        best = np.flatnonzero(losses <= losses.min()+1e-10*max(losses.min(),1))[-1]
        selected[kind] = ALPHAS[best]
    write_csv(folder/'ridge_cv.csv',records);write_csv(folder/'nested_ranks.csv',ranks)
    np.save(folder/'training_folds.npy',folds)
    return selected


def within_groups(x,groups):
    centered = x.copy()
    for g in np.unique(groups):
        mask=groups==g;centered[mask]-=centered[mask].mean(0)
    return centered


def r2(y,p):
    denominator = float(np.sum((y-y.mean(0))**2))
    return float(1-np.sum((y-p)**2)/denominator) if denominator > 1e-20 else None


def cka(x,y):
    x=x-x.mean(0);y=y-y.mean(0)
    den=np.linalg.norm(x.T@x)*np.linalg.norm(y.T@y)
    return float(np.sum((x.T@y)**2)/den) if den > 1e-20 else None


def bootstrap(y,predictions,groups,repeats=2000):
    animals=np.unique(groups);masks=[groups==a for a in animals]
    counts=np.array([m.sum() for m in masks])
    sums=np.array([y[m].sum(0) for m in masks]);squares=np.array([np.sum(y[m]**2) for m in masks])
    weights=np.random.default_rng(42).multinomial(len(animals),np.full(len(animals),1/len(animals)),repeats)
    denominator=weights@squares-np.sum((weights@sums)**2,axis=1)/(weights@counts)
    result={}
    for kind,p in predictions.items():
        errors=np.array([np.sum((y[m]-p[m])**2) for m in masks])
        result[kind]=1-(weights@errors)/denominator
    return result


def fit_one(task):
    cache,dataset,threshold,stage,work = task
    start=time.monotonic();cache=Path(cache)/dataset
    folder=Path(stage)/dataset/f'rho_{threshold:g}';folder.mkdir(parents=True)
    rows=json.loads((cache/'rows.json').read_text())
    x,y,j=[np.asarray(np.load(cache/f'{n}.npy',mmap_mode='r'),dtype=np.float64) for n in ('vb','ibl','joint')]
    groups=np.array([r['subject_uid'] for r in rows]);train=np.array([r['split']=='pretrain' for r in rows]);test=~train
    if set(groups[train]) & set(groups[test]):raise ValueError('Eval animal leakage')
    xx,yy,jj=x[train],y[train],j[train]
    penalties=select_penalties(xx,yy,jj,groups[train],threshold,folder)
    rank_curves=rank_validation(xx,yy,groups[train]);k=choose_rank(rank_curves,threshold)
    canonical=cca_fit(xx,yy)
    model=fit_shared(xx,yy,jj,canonical,k)
    rx,ry,rj,shared_j=residuals(model,x,y,j)
    u,v=cca_scores(canonical,x[test],y[test])
    eval_rhos=correlations(u,v)
    write_csv(folder/'canonical_correlations.csv',[dict(component=n+1,training_cv_correlation=float(rank_curves[:,n].mean()),
        eval_correlation=float(eval_rhos[n]),selected=n<k) for n in range(x.shape[1])])
    weights={**canonical,'rank':np.array(k),'shared_vb_coef':model['wx'],'shared_vb_intercept':model['bx'],
        'shared_ibl_coef':model['wy'],'shared_ibl_intercept':model['by'],'shared_joint_coef':model['wj'],'shared_joint_intercept':model['bj']}
    predictions={};full_heads={}
    for kind in KINDS:
        features,target=designs(kind,rx,ry,rj,x,y,j)
        alpha=penalties[kind]
        _,w,b=next(item for item in path(features[train],target[train]) if item[0]==alpha)
        predictions[kind]=features[test]@w+b
        weights[kind+'_coef']=w;weights[kind+'_intercept']=b
        full_heads[kind]=(w,b)
    np.savez_compressed(folder/'maps.npz',**weights)
    write_json(folder/'selected_parameters.json',dict(threshold=threshold,shared_rank=k,cca_ridge=CCA_RIDGE,alphas=penalties))
    true=rj[test];gg=groups[test]
    centered_true=within_groups(true,gg)
    draws=bootstrap(true,{name:predictions[name] for name in ('vb','ibl','both')},gg)
    draws['vb_increment']=draws['both']-draws['ibl'];draws['ibl_increment']=draws['both']-draws['vb']
    shared_draws=bootstrap(j[test],{'shared':shared_j[test],'shared_plus_residual':shared_j[test]+predictions['both'],
                                   'raw_both':predictions['raw_both']},gg)
    metrics=[]
    def add(name,value,boot=None):
        lo,hi=map(float,np.quantile(boot,[.025,.975])) if boot is not None else (None,None)
        metrics.append(dict(dataset=dataset,threshold=threshold,rank=k,metric=name,value=value,ci_low=lo,ci_high=hi))
    centered_j=j[test]-j[test].mean(0)
    add('joint_variance_remaining',float(np.sum((true-true.mean(0))**2)/np.sum(centered_j**2)))
    for kind in ('vb','ibl','both'):
        add('residual_r2_'+kind,r2(true,predictions[kind]),draws[kind])
        add('within_animal_residual_r2_'+kind,r2(centered_true,within_groups(predictions[kind],gg)))
    add('vb_increment',r2(true,predictions['both'])-r2(true,predictions['ibl']),draws['vb_increment'])
    add('ibl_increment',r2(true,predictions['both'])-r2(true,predictions['vb']),draws['ibl_increment'])
    add('residual_cka_vb_ibl',cka(rx[test],ry[test]))
    add('within_animal_residual_cka_vb_ibl',cka(within_groups(rx[test],gg),within_groups(ry[test],gg)))
    add('ibl_residual_predicts_vb_r2',r2(rx[test],predictions['ibl_to_vb']))
    add('vb_residual_predicts_ibl_r2',r2(ry[test],predictions['vb_to_ibl']))
    add('joint_r2_shared',r2(j[test],shared_j[test]),shared_draws['shared'])
    add('joint_r2_shared_plus_residual',r2(j[test],shared_j[test]+predictions['both']),shared_draws['shared_plus_residual'])
    add('joint_r2_raw_both',r2(j[test],predictions['raw_both']),shared_draws['raw_both'])
    w,b=full_heads['both'];contrib_v=rx[test]@w[:x.shape[1]];contrib_i=ry[test]@w[x.shape[1]:]
    np.testing.assert_allclose(contrib_v+contrib_i+b,predictions['both'],atol=1e-9)
    add('fitted_contribution_cka',cka(contrib_v,contrib_i))
    cv=contrib_v-contrib_v.mean(0);ci=contrib_i-contrib_i.mean(0)
    denom=np.linalg.norm(cv)*np.linalg.norm(ci)
    add('fitted_contribution_cosine',float(np.sum(cv*ci)/denom) if denom>1e-20 else None)
    # Permute predicted rows within animal: equivalent to permuting both residual
    # inputs together before the frozen linear predictor. Preserves animal means.
    shuffled=[];rng=np.random.default_rng(42)
    for _ in range(30):
        order=np.arange(len(gg))
        for animal in np.unique(gg):
            ids=np.flatnonzero(gg==animal);order[ids]=rng.permutation(ids)
        shuffled.append(r2(true,predictions['both'][order]))
    add('within_animal_shuffle_r2_mean',float(np.mean(shuffled)))
    arrays=dict(unit_uid=np.array([r['unit_uid'] for r in rows])[test],animal=gg,
        vb_residual=rx[test].astype(np.float32),ibl_residual=ry[test].astype(np.float32),joint_residual=true.astype(np.float32),
        joint=j[test].astype(np.float32),joint_shared=shared_j[test].astype(np.float32),
        contribution_vb=contrib_v.astype(np.float32),contribution_ibl=contrib_i.astype(np.float32))
    arrays.update({name+'_prediction':p.astype(np.float32) for name,p in predictions.items()})
    np.savez_compressed(folder/'eval_predictions.npz',**arrays)
    np.savez_compressed(folder/'bootstrap_draws.npz',**draws,**{'original_'+key:value for key,value in shared_draws.items()})
    write_json(folder/'shuffle_r2.json',shuffled)
    if threshold==.9:
        for name,z in (('vb',rx),('ibl',ry),('joint',rj)):
            np.save(folder/(name+'_residual_all.npy'),z.astype(np.float32))
    write_csv(folder/'metrics.csv',metrics)
    result=dict(dataset=dataset,threshold=threshold,rank=k,train_neurons=int(train.sum()),eval_neurons=int(test.sum()),
        train_animals=len(set(groups[train])),eval_animals=len(set(gg)),elapsed_seconds=time.monotonic()-start,metrics=metrics)
    write_json(Path(work)/f'{dataset}_rho_{threshold:g}.json',result)
    print(f'COMPLETE {dataset} rho={threshold} rank={k} R2_both={r2(true,predictions["both"]):.4f}',flush=True)
    return result


def render(stage,results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,axes=plt.subplots(2,3,figsize=(14,8))
    for row,dataset in enumerate(('VB','IBL')):
        result=next(r for r in results if r['dataset']==dataset and r['threshold']==.9)
        lookup={r['metric']:r for r in result['metrics']}
        ax=axes[row,0]
        keys=['residual_r2_vb','residual_r2_ibl','residual_r2_both'];colors=['#D88B25','#7B5CA5','#148D78']
        for n,key in enumerate(keys):
            rec=lookup[key];value=100*rec['value']
            ax.bar(n,value,color=colors[n],width=.65)
            # A cluster bootstrap percentile interval need not bracket the estimate.
            ax.vlines(n,100*rec['ci_low'],100*rec['ci_high'],color='#333333',lw=1.3)
            ax.hlines([100*rec['ci_low'],100*rec['ci_high']],n-.05,n+.05,color='#333333',lw=1.3)
            ax.annotate(f'{value:.1f}%',(n,max(value,100*rec['ci_high'])),xytext=(0,6),textcoords='offset points',ha='center',fontsize=9)
        ax.set_xticks(range(3),['VB-only\nresidual','IBL-only\nresidual','Both\nresiduals'])
        ax.axhline(0,color='#999999',lw=.7)
        shuffle=100*lookup['within_animal_shuffle_r2_mean']['value']
        ax.text(.03,.96,f'Shuffled pairing R²: {shuffle:.1f}% (below axis)',transform=ax.transAxes,va='top',fontsize=8,color='#777777')
        ax.set_ylabel(f'{dataset} eval · residual variance explained (%)')
        ax.set_title(f'Reconstruct joint residual · {result["rank"]} shared axes')
        low=min(0,min(100*lookup[key]['ci_low'] for key in keys)-3)
        ax.set_ylim(low,100)
        ax=axes[row,1]
        for n,(key,color) in enumerate(zip(('vb_increment','ibl_increment'),colors)):
            rec=lookup[key];value=100*rec['value']
            ax.bar(n,value,color=color,width=.6)
            ax.vlines(n,100*rec['ci_low'],100*rec['ci_high'],color='#333333')
            ax.annotate(f'{value:+.1f} pp',(n,max(value,100*rec['ci_high'])),xytext=(0,6),textcoords='offset points',ha='center',fontsize=9)
        ax.axhline(0,color='#777777',lw=.8);ax.set_xticks([0,1],['Add VB residual\nto IBL residual','Add IBL residual\nto VB residual'])
        ax.set(ylabel='Additional residual variance explained (pp)',title='Does each add predictive power?',ylim=(0,50))
        ax=axes[row,2]
        for key,label,color in zip(keys,['VB-only residual','IBL-only residual','Both residuals'],colors):
            values=[next(m['value'] for m in next(r for r in results if r['dataset']==dataset and r['threshold']==t)['metrics'] if m['metric']==key) for t in THRESHOLDS]
            ax.plot(THRESHOLDS,np.array(values)*100,'-o',color=color,label=label,lw=2)
        ax.set(xlabel='Minimum training-CV correlation for shared axes',ylabel='Joint residual variance explained (%)',title='Sensitivity to the definition of shared',xticks=THRESHOLDS,ylim=(20,90))
        ax.legend(fontsize=8)
        for ax in axes[row]:
            ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',color='#E8E8E8');ax.set_axisbelow(True)
    fig.suptitle('Can VB-only and IBL-only residuals reconstruct the Joint 10.5M residual? · E30',fontsize=15)
    fig.text(.5,.018,'Shared axes learned from paired single-model embeddings; all fitting and selection use pretraining animals only.\n'
        'Separate VB and IBL eval cohorts; 95% eval-animal bootstrap intervals conditional on fitted maps. Joint pretraining also includes VC.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.075,1,.95))
    for ext in ('png','pdf','svg'):fig.savefig(stage/f'shared_complementary_residuals.{ext}',dpi=190,facecolor='white')
    plt.close(fig)


def run(args):
    start=time.monotonic();store=ArtifactStore(args.store)
    parent=store.read('analyses',PARENT,verify=False)
    variants=('VB-only 10.5M','IBL-only 10.5M','Joint 10.5M')
    entries=[next(e for e in parent['recipe']['models'] if e['variant']==v and e['epoch']==30) for v in variants]
    reference=parent['recipe']['reference']; arrays=[];provenance={}
    for entry in entries:
        rows,x,pooling,payloads=load_collection(store,entry)
        if dict(rows=digest(rows),pooling=digest(pooling)) != reference:raise ValueError('Mismatched neurons or windows')
        if x.shape != (len(rows),256):raise ValueError('Expected three 256-dimensional encoders')
        if not np.isfinite(x).all():raise ValueError('Nonfinite embeddings')
        arrays.append(x);provenance[entry['label']]=payloads
        print('LOADED '+entry['label'],flush=True)
    if len({r['unit_uid'] for r in rows}) != len(rows):raise ValueError('Duplicate neurons')
    train_animals={r['subject_uid'] for r in rows if r['split']=='pretrain'}
    eval_animals={r['subject_uid'] for r in rows if r['split']=='eval'}
    if train_animals & eval_animals:raise ValueError('Global animal leakage')
    if any(r['split'] not in ('pretrain','eval') for r in rows):raise ValueError('Unknown partition')
    cache=args.work/'cache';coverage=[]
    for dataset in ('VB','IBL'):
        ids=np.array([i for i,r in enumerate(rows) if r['dataset_id']==DATASETS[dataset] and r['firing_rate_hz']>0])
        cohort=[rows[i] for i in ids];folder=cache/dataset;folder.mkdir(parents=True,exist_ok=True)
        write_json(folder/'rows.json',cohort)
        for name,x in zip(('vb','ibl','joint'),arrays):np.save(folder/f'{name}.npy',x[ids])
        for split in ('pretrain','eval'):
            selected=[r for r in cohort if r['split']==split]
            coverage.append(dict(dataset=dataset,split=split,neurons=len(selected),animals=len({r['subject_uid'] for r in selected})))
    del arrays,x
    recipe=dict(operation='shared_complementary_inductive_residuals_v1',parent=PARENT,models=entries,reference=reference,
        epochs=[30],datasets=['VB','IBL'],cohort='All positive-rate paired neurons; all anatomical labels; fixed pretrain/eval animal split',
        shared='Variance-relative regularized CCA between VB-only and IBL-only. Leading prefix with mean 3-fold training-animal validation correlation >= threshold.',
        cca_ridge=CCA_RIDGE,thresholds=THRESHOLDS,primary_threshold=.9,
        subtraction='Remove each single-view reconstruction from its OWN selected canonical scores; remove joint prediction from their equal-weight consensus. Intercept-inclusive OLS fitted on training animals.',
        mapping='Ridge: VB residual, IBL residual, concatenated residuals -> joint residual; bidirectional residual cross-prediction; raw concatenated views -> joint.',
        alphas=ALPHAS,validation='Three outer training-animal folds for ridge selection, refitting all shared mappings inside each fold; nested three-fold rank selection. Final shared rank reselected on all training animals.',
        score='Variance-weighted held-out R2 with eval-centered denominator; signed incremental R2; no clipping. Also within-animal-centered scores.',
        uncertainty='2000 paired eval-animal bootstrap samples; fixed fitted maps. Thirty within-animal paired-input shuffles.',
        caveats=['Operational linear sharing, not literal information intersection or a unique biological decomposition.',
                 'Joint includes VC pretraining; unmatched training histories and stochastic variation remain.',
                 'Residuals can include nonlinear shared signal, imperfect alignment and noise.',
                 'Separate shared mappings per dataset; no claim of one global VB/IBL subspace.',
                 'No dataset-cluster separation test; E30 pilot only.'],
        runner_sha256=file_digest(__file__),ridge_helper_sha256=file_digest(Path(__file__).with_name('residualize_joint_vc_embeddings.py')),
        implementation=implementation_stamp())
    with store.build('analyses',recipe,'Shared versus complementary residuals: Joint 10.5M E30',
        [dict(kind='collections',id=e['collection_id']) for e in entries]) as (stage,aid):
        if stage is not None:
            shutil.copyfile(__file__,stage/'runner.py');write_json(stage/'provenance.json',provenance)
            write_csv(stage/'coverage.csv',coverage)
            for dataset in ('VB','IBL'):
                write_csv(stage/f'{dataset}_cohort.csv',json.loads((cache/dataset/'rows.json').read_text()))
            tasks=[(str(cache),d,t,str(stage),str(args.work)) for d in ('VB','IBL') for t in THRESHOLDS]
            results=[]
            with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn')) as pool:
                for future in as_completed([pool.submit(fit_one,t) for t in tasks]):
                    results.append(future.result())
                    write_json(args.work/'status.json',dict(state='running',complete=len(results),total=6))
            results.sort(key=lambda r:(r['dataset'],r['threshold']))
            write_json(stage/'results.json',results);write_csv(stage/'metrics.csv',[m for r in results for m in r['metrics']])
            render(stage,results)
    manifest=store.read('analyses',aid,verify=True)
    shutil.copytree(store.path('analyses',aid),args.export,dirs_exist_ok=True)
    result=dict(state='completed',analysis_id=aid,path=str(store.path('analyses',aid)),export=str(args.export),
                elapsed_seconds=time.monotonic()-start,files_verified=len(manifest['files']))
    write_json(args.work/'completed.json',result);write_json(args.work/'status.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('store','work','export'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--workers',type=int,default=6);args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):parser.error('Authorized compute step required')
    if not 1<=args.workers<=int(os.environ.get('SLURM_CPUS_PER_TASK','1')):parser.error('CPU budget exceeded')
    args.work.mkdir(parents=True,exist_ok=True);run(args)
