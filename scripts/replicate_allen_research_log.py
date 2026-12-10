"""Research-log replication on the new Allen 50k-step encoders.

Numerical work is restricted to the explicitly authorized Slurm allocation.
The fixed pretrain/eval animal boundary is retained for every primary result.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from itertools import combinations
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import time
import warnings

import numpy as np
from scipy.linalg import null_space
from scipy.special import expit, softmax
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix
from threadpoolctl import threadpool_limits

from scripts.compare_e10_visual_regions import read_dataset
from scripts.decode_allen_inductive_logistic import annotate, atomic_json, now, DATASETS
from scripts.analyze_vb_information_retention import geometry, validate_math
from scripts.decode_pretrain_eval_regions import bootstrap_draws
from src.artifacts.store import ArtifactStore, digest, file_digest, write_json
from src.artifacts.tracking import tracked_execution, read_receipt

BASE = '0873c86dc276657711239c1b10d00f5f53f699eac5b4ad46f6a09c892f36b9db'
PARAMS = dict(C=1.,class_weight=None,solver='newton-cg',max_iter=1000,tol=1e-4)


def preserve_provenance(work,stage):
    shutil.copytree(work/'source',stage/'source',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for name in ['source-manifest.json','git-commit.txt','git-status.txt','git-diff.patch','study-plan.json']:
        shutil.copy2(work/name,stage/name)


def table(path, rows):
    if not rows: return
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def fit(x,y,balanced=False):
    parameters=dict(PARAMS,class_weight='balanced' if balanced else None)
    with warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning)
        model=LogisticRegression(**parameters).fit(np.asarray(x,dtype=float),y)
    assert model.n_iter_.max()<1000
    return model


def logits(x,head):
    score=x@head['coef'].T+head['intercept']
    return np.column_stack((np.zeros(len(x)),score[:,0])) if len(head['classes'])==2 else score


def head(model):
    return dict(coef=model.coef_,intercept=model.intercept_,classes=model.classes_)


def score(y, scores, classes, animals=None):
    prediction=classes[scores.argmax(1)]
    valid=np.unique(y)
    recalls={str(c):float(np.mean(prediction[y==c]==c)) for c in valid}
    probability=softmax(scores,axis=1)
    aucs=[roc_auc_score(y==c,probability[:,j]) for j,c in enumerate(classes) if 0<np.sum(y==c)<len(y)]
    result=dict(balanced_accuracy=float(np.mean(list(recalls.values()))),
                macro_f1=float(f1_score(y,prediction,labels=valid,average='macro',zero_division=0)),
                macro_auroc=float(np.mean(aucs)),**{f'recall_{c}':v for c,v in recalls.items()})
    if animals is not None:
        # Cell-type animal resampling is stratified by class, as in the log.
        subjects=np.unique(animals)
        pure=all(len(np.unique(y[animals==a]))==1 for a in subjects)
        if pure:
            rng=np.random.default_rng(42);draws=np.zeros(2000)
            for c in valid:
                group=[a for a in subjects if y[animals==a][0]==c]
                n=np.array([np.sum(animals==a) for a in group])
                correct=np.array([np.sum((animals==a)&(prediction==y)) for a in group])
                weights=rng.multinomial(len(group),np.ones(len(group))/len(group),2000)
                draws+=(weights@correct)/(weights@n)/len(valid)
        else: draws=bootstrap_draws(y,animals,prediction)
        result.update(zip(['bootstrap_low','bootstrap_high'],map(float,np.quantile(draws,[.025,.975]))))
    return result,prediction,probability


def directions(coefficients):
    w=np.vstack((np.zeros_like(coefficients),coefficients)) if len(coefficients)==1 else coefficients
    pairs=np.array([w[j]-w[i] for i,j in combinations(range(len(w)),2)])
    return pairs/np.linalg.norm(pairs,axis=1,keepdims=True)


def direction_similarity(w,reference):
    a,b=directions(w),directions(reference)
    cosine=np.sum(a*b,axis=1)
    qa=np.linalg.svd(a,full_matrices=False);qb=np.linalg.svd(b,full_matrices=False)
    ba=qa[2][:np.sum(qa[1]>qa[1][0]*1e-8)].T
    bb=qb[2][:np.sum(qb[1]>qb[1][0]*1e-8)].T
    return dict(pair_direction_cosine=float(cosine.mean()),worst_pair_cosine=float(cosine.min()),
                subspace_similarity=float(np.linalg.svd(ba.T@bb,compute_uv=False).mean()))


def calibrate(train_x,y,animals,query,reference):
    """Select only intercept offsets from training-animal OOF predictions."""
    classes=np.unique(y);rng=np.random.default_rng(1401)
    groups={c:np.unique(animals[y==c]) for c in classes}
    folds=min(4,min(map(len,groups.values())))
    if folds<2: raise ValueError('Insufficient training animals for calibration')
    assignment={str(a):i%folds for c in classes for i,a in enumerate(rng.permutation(groups[c]))}
    ids=np.array([assignment[str(a)] for a in animals]);oof=np.full((len(y),len(classes)),np.nan)
    for f in range(folds):
        a,b=ids!=f,ids==f
        assert not set(animals[a])&set(animals[b])
        model=fit(train_x[a],y[a]);np.testing.assert_array_equal(model.classes_,classes)
        oof[b]=logits(train_x[b],head(model))
    assert np.isfinite(oof).all()
    offsets=np.zeros(len(classes))
    # Binary: exact threshold search. Multiclass: fixed three coordinate passes,
    # with class zero held at zero. All selection uses OOF training labels only.
    for _ in range(1 if len(classes)==2 else 3):
        for j in range(1,len(classes)):
            other=np.max(np.delete(oof+offsets,j,axis=1),axis=1)
            boundary=other-oof[:,j];unique=np.unique(boundary)
            candidates=np.r_[np.nextafter(unique[0],-np.inf),(unique[:-1]+unique[1:])/2,np.nextafter(unique[-1],np.inf),0.]
            values=[]
            for value in candidates:
                proposed=offsets.copy();proposed[j]=value
                pred=classes[(oof+proposed).argmax(1)]
                values.append(np.mean([np.mean(pred[y==c]==c) for c in classes]))
            best=np.flatnonzero(np.isclose(values,np.max(values),atol=1e-12,rtol=0))
            offsets[j]=candidates[best[np.argmin(np.abs(candidates[best]))]]
    return logits(query,reference)+offsets,dict(offsets=offsets,oof_logits=oof,folds=ids,training_labels=y,training_animals=animals,classes=classes)


def epoch_task(args):
    work,entry=args;work=Path(work);short=entry['dataset'];epoch=entry['epoch']
    store=ArtifactStore();base=store.path('analyses',BASE)
    rows=json.loads((base/'metadata'/f'{short}_rows.json').read_text())
    plans=json.loads((base/'metadata/plans.json').read_text())[short]
    reference=json.loads((base/'metadata/reference.json').read_text())[short]
    manifest=store.read('collections',entry['collection_id'],verify=False)
    actual,x,pooling,payloads=read_dataset(store,dict(entry,recipe=manifest['recipe']),DATASETS[short])
    actual=annotate(store,actual,short)
    assert dict(rows=digest(actual),pooling=digest(pooling))==reference
    destination=work/'within'/short/f'E{epoch}';destination.mkdir(parents=True,exist_ok=True)
    cache=work/'cache'/short;cache.mkdir(parents=True,exist_ok=True)
    records=[];within=[];between=[];matched=[]
    with threadpool_limits(limits=1):
        for task,plan in plans.items():
            train,test=np.array(plan['train']),np.array(plan['test'])
            y=np.array(plan['labels'],dtype=object);truth=y[test].astype(str)
            query=np.asarray(x[test],dtype=float)
            animals=np.array([rows[i]['subject_uid'] for i in test])
            fresh=dict(np.load(base/short/f'E{epoch}'/task/'decoder.npz',allow_pickle=False))
            saved=dict(np.load(base/short/f'E{epoch}'/task/'predictions.npz',allow_pickle=False))
            for anchor in [epoch,5,10]:
                if anchor>epoch: continue
                name='refit' if anchor==epoch and not records_for(records,task,'refit') else f'frozen_E{anchor}'
                # Duplicated anchor epochs still get their frozen-series identity.
                if name=='refit': h=fresh
                else: h=dict(np.load(base/short/f'E{anchor}'/task/'decoder.npz',allow_pickle=False))
                stats,pred,prob=score(truth,logits(query,h),h['classes'],animals)
                if name=='refit': np.testing.assert_array_equal(pred,saved['predicted'])
                if anchor==epoch: np.testing.assert_array_equal(pred,saved['predicted'])
                records.append(dict(dataset=short,epoch=epoch,task=task,method=name,anchor_epoch=anchor,**stats))
                np.savez_compressed(destination/f'{task}_{name}.npz',unit_uid=saved['unit_uid'],truth=truth,animals=animals,predicted=pred,probabilities=prob,classes=h['classes'])
            if task!='cell_type': continue
            training=np.asarray(x[train],dtype=float);train_y=y[train].astype(str)
            train_animals=np.array([rows[i]['subject_uid'] for i in train])
            scores,calibration=calibrate(training,train_y,train_animals,query,fresh)
            stats,pred,prob=score(truth,scores,fresh['classes'],animals)
            records.append(dict(dataset=short,epoch=epoch,task=task,method='training_cv_intercepts',anchor_epoch=epoch,**stats))
            np.savez_compressed(destination/'calibration.npz',**calibration,test_logits=scores,test_probabilities=prob,test_predictions=pred,test_labels=truth)
            np.savez_compressed(cache/f'E{epoch}_cell.npz',train_x=training,test_x=query,train_y=train_y,test_y=truth,train_animals=train_animals,test_animals=animals)
            for split,values,labels in [('pretrain',training,train_y),('eval',query,truth)]:
                classes=np.unique(labels);means=[];variances=[];minimum=min(np.sum(labels==c) for c in classes)
                for c in classes:
                    group=values[labels==c];stats=geometry(group);means.append(group.mean(0));variances.append(stats['total_variance'])
                    within.append(dict(dataset=short,epoch=epoch,split=split,cell_type=c,neurons=len(group),**stats))
                    rng=np.random.default_rng(42)
                    for repeat in range(200):
                        selected=rng.choice(len(group),minimum,replace=False)
                        matched.append(dict(dataset=short,epoch=epoch,split=split,cell_type=c,repeat=repeat,neurons=int(minimum),**geometry(group[selected])))
                means=np.array(means);grand=means.mean(0);bv=float(np.mean(np.sum((means-grand)**2,axis=1)))
                between.append(dict(dataset=short,epoch=epoch,split=split,balanced_between_variance=bv,balanced_within_variance=float(np.mean(variances)),between_within_ratio=bv/np.mean(variances)))
        if epoch in [5,10,112,214]: np.save(cache/f'E{epoch}_all.npy',x)
    table(destination/'metrics.csv',records);table(destination/'geometry_within.csv',within)
    table(destination/'geometry_between.csv',between);table(destination/'geometry_matched.csv',matched)
    write_json(destination/'provenance.json',dict(collection_id=entry['collection_id'],reference=reference,consumed_payloads=payloads))
    print('WITHIN_COMPLETE',short,epoch,flush=True)
    return records,within,between,matched


def records_for(records,task,name):
    return any(r['task']==task and r['method']==name for r in records)


def removal(work,short,epoch):
    data=dict(np.load(work/'cache'/short/f'E{epoch}_cell.npz'))
    x,query,y=data['train_x'],data['test_x'],data['train_y'];basis=np.eye(x.shape[1])
    destination=work/'within'/short/'direction_removal';destination.mkdir(exist_ok=True)
    records=[]
    for round_id in range(11):
        model=fit(x@basis,y)
        stats,pred,prob=score(data['test_y'],logits(query@basis,head(model)),model.classes_,data['test_animals'])
        records.append(dict(dataset=short,epoch=epoch,round=round_id,removed_dimensions=x.shape[1]-basis.shape[1],remaining_dimensions=basis.shape[1],
                            pretrain_variance_fraction=geometry(x@basis)['total_variance']/geometry(x)['total_variance'],
                            eval_variance_fraction=geometry(query@basis)['total_variance']/geometry(query)['total_variance'],**stats))
        np.savez_compressed(destination/f'round_{round_id}.npz',basis=basis,**head(model),truth=data['test_y'],predictions=pred,probabilities=prob)
        if round_id==10: break
        weights=model.coef_ if len(model.classes_)==2 else model.coef_-model.coef_.mean(0)
        complement=null_space(weights,rcond=1e-8)
        np.testing.assert_allclose(weights@complement,0.,atol=1e-9)
        basis=basis@complement
        np.testing.assert_allclose(basis.T@basis,np.eye(basis.shape[1]),atol=1e-10)
    for key in ['pretrain_variance_fraction','eval_variance_fraction']:
        assert np.all(np.diff([r[key] for r in records])<1e-9)
    table(destination/'metrics.csv',records)
    return records


def plot_within(work,records,within,between,matched,removed,similarity):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output=work/'within'
    def save(fig,name):
        fig.tight_layout(rect=(0,.04,1,.94))
        for ext in ['png','pdf','svg']: fig.savefig(output/f'{name}.{ext}',dpi=170)
        plt.close(fig)
    colors={'refit':'#555555','frozen_E5':'#2679ad','frozen_E10':'#bd7335','training_cv_intercepts':'#328854'}
    for metric in ['balanced_accuracy','macro_f1','macro_auroc']:
        fig,axes=plt.subplots(2,2,figsize=(12,8))
        for i,short in enumerate(['VB','VC']):
            for j,task in enumerate(['cell_type','visual_region']):
                ax=axes[i,j]
                for method,color in colors.items():
                    points=sorted([r for r in records if r['dataset']==short and r['task']==task and r['method']==method],key=lambda r:r['epoch'])
                    if points: ax.plot([r['epoch'] for r in points],[r[metric]*100 for r in points],'-o',markersize=2,label=method,color=color)
                ax.set(title=f'{short} · {task}',xlabel='Embedding epoch',ylabel=metric.replace('_',' ')+' (%)',ylim=(0,100));ax.legend(fontsize=8)
        fig.suptitle('Frozen early probes versus refitted probes · strict animal holdout');save(fig,'retention_'+metric)
    fig,axes=plt.subplots(2,3,figsize=(15,8))
    for i,short in enumerate(['VB','VC']):
        classes=sorted({r['cell_type'] for r in within if r['dataset']==short})
        for c in classes:
            for split,style in [('pretrain','-'),('eval','--')]:
                points=sorted([r for r in within if r['dataset']==short and r['cell_type']==c and r['split']==split],key=lambda r:r['epoch'])
                for j,key in enumerate(['total_variance','participation_ratio']): axes[i,j].plot([r['epoch'] for r in points],[r[key] for r in points],style,label=c+' '+split)
        for split in ['pretrain','eval']:
            points=sorted([r for r in between if r['dataset']==short and r['split']==split],key=lambda r:r['epoch'])
            axes[i,2].plot([r['epoch'] for r in points],[r['between_within_ratio'] for r in points],label=split)
        for j,title in enumerate(['Within-class variance','Within-class dimensionality','Between / within variance']):
            axes[i,j].set(title=short+' · '+title,xlabel='Epoch');axes[i,j].legend(fontsize=7)
    fig.suptitle('Cell-type cloud geometry · raw coordinates');save(fig,'cell_type_geometry')
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for short in ['VB','VC']:
        points=[r for r in removed if r['dataset']==short]
        axes[0].plot([r['removed_dimensions'] for r in points],[100*r['balanced_accuracy'] for r in points],'-o',label=short)
        axes[1].plot([r['removed_dimensions'] for r in points],[100*r['eval_variance_fraction'] for r in points],'-o',label=short)
    axes[0].set(xlabel='Removed dimensions',ylabel='Balanced accuracy (%)',ylim=(0,100));axes[1].set(xlabel='Removed dimensions',ylabel='Held-out variance retained (%)',ylim=(0,100))
    for ax in axes: ax.legend()
    fig.suptitle('Final-checkpoint sequential cell-type readout removal');save(fig,'direction_removal')
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for ax,short in zip(axes,['VB','VC']):
        values=similarity[short]['matrix'];epochs=similarity[short]['epochs']
        im=ax.imshow(values,vmin=-1,vmax=1,cmap='coolwarm');ax.set(title=short+' · pairwise readout-direction cosine',xlabel='Checkpoint',ylabel='Checkpoint')
        ix=np.unique(np.linspace(0,len(epochs)-1,7,dtype=int));ax.set_xticks(ix,[epochs[k] for k in ix]);ax.set_yticks(ix,[epochs[k] for k in ix]);fig.colorbar(im,ax=ax)
    fig.suptitle('Cell-type readout directions across epochs');save(fig,'readout_direction_similarity')
    # Per-class recall is displayed for every compared cell-type readout.
    fig,axes=plt.subplots(2,3,figsize=(14,8))
    for i,short in enumerate(['VB','VC']):
        labels=sorted({k[7:] for r in records if r['dataset']==short and r['task']=='cell_type' for k in r if k.startswith('recall_')})
        for j,label in enumerate(labels):
            for method,color in colors.items():
                pts=sorted([r for r in records if r['dataset']==short and r['task']=='cell_type' and r['method']==method],key=lambda r:r['epoch'])
                axes[i,j].plot([r['epoch'] for r in pts],[100*r['recall_'+label] for r in pts],label=method,color=color)
            axes[i,j].set(title=short+' · '+label,xlabel='Epoch',ylabel='Recall (%)',ylim=(0,100));axes[i,j].legend(fontsize=7)
        for j in range(len(labels),3): axes[i,j].axis('off')
    fig.suptitle('Cell-type recall · fixed and refitted readouts');save(fig,'retention_per_class_recall')


def run_within(work,workers):
    store=ArtifactStore();base=store.path('analyses',BASE);store.read('analyses',BASE,verify=True)
    entries=json.loads((work/'inventory.json').read_text());(work/'within').mkdir(exist_ok=True)
    recipe=dict(operation='allen_50k_research_log_within',base_analysis=BASE,entries=entries,
                research_log_source_sha256=file_digest(work/'research-log-source.json'),classifier=PARAMS,
                anchors=[5,10],refits='saved verified plain heads; no scaling or regularization search',
                calibration='separate training-animal CV intercept-only diagnostic; exact binary threshold, three coordinate passes for multiclass',
                geometry='population covariance trace/participation ratio; 200 fixed equal-count subsets per class and split',
                removal='10 final-checkpoint refit/project rounds; remove full class-contrast span, 1 dimension binary and up to K-1 multiclass',
                validation='all primary fitting on pretrain; held-out eval animals never select models or thresholds',
                source_sha256=file_digest(__file__),source_manifest_sha256=file_digest(work/'source-manifest.json'))
    with tracked_execution(store,'research_log_replication',recipe,name='Allen 50k · frozen probes and information retention',group='research-log-50k-20261209') as run:
        atomic_json(work/'within-status.json',dict(state='running',run_url=run.url if run else None))
        validation=validate_math();records=[];within=[];between=[];matched=[]
        with ProcessPoolExecutor(workers,mp_context=mp.get_context('spawn')) as pool:
            futures=[pool.submit(epoch_task,(str(work),entry)) for entry in entries]
            for i,future in enumerate(as_completed(futures)):
                a,b,c,d=future.result();records+=a;within+=b;between+=c;matched+=d
                atomic_json(work/'within-progress.json',dict(checkpoints=i+1,total=66,updated_at=now()))
        removed=[];similarity={};pairs=[]
        for short,epoch in [('VB',112),('VC',214)]:
            removed+=removal(work,short,epoch)
            epochs=sorted(e['epoch'] for e in entries if e['dataset']==short)
            weights=[np.load(base/short/f'E{e}'/'cell_type/decoder.npz')['coef'] for e in epochs]
            matrix=np.empty((len(epochs),len(epochs)))
            for i,a in enumerate(weights):
                for j,b in enumerate(weights):
                    result=direction_similarity(a,b);matrix[i,j]=result['pair_direction_cosine']
                    pairs.append(dict(dataset=short,epoch_a=epochs[i],epoch_b=epochs[j],**result))
            np.testing.assert_allclose(np.diag(matrix),1,atol=1e-10)
            similarity[short]=dict(matrix=matrix,epochs=epochs)
        for name,data in [('metrics',records),('geometry_within',within),('geometry_between',between),('geometry_matched',matched),('removal',removed),('readout_similarities',pairs)]: table(work/'within'/f'{name}.csv',data)
        plot_within(work,records,within,between,matched,removed,similarity)
        write_json(work/'within'/'validation.json',dict(**validation,all_66_checkpoints=True,saved_refit_predictions_reproduced=True,
                   frozen_anchor_predictions_reproduced=True,training_eval_animals_disjoint=True,calibration_training_only=True,projection_orthogonality=True))
        with store.build('analyses',recipe,label='Allen 50k research log: retention, geometry, removal',parents=[dict(kind='analyses',id=BASE)]) as (stage,aid):
            if stage is not None:
                shutil.copytree(work/'within',stage,dirs_exist_ok=True);shutil.copy2(__file__,stage/'runner.py');shutil.copy2(work/'research-log-source.json',stage/'research-log-source.json')
                preserve_provenance(work,stage)
        store.read('analyses',aid,verify=True)
        if run:
            import wandb
            for stem in ['retention_balanced_accuracy','retention_per_class_recall','retention_macro_f1','cell_type_geometry','direction_removal','readout_direction_similarity']:
                run.log({stem:wandb.Image(str(store.path('analyses',aid)/(stem+'.png')))})
        atomic_json(work/'within-status.json',dict(state='completed',artifact_id=aid,output=str(store.path('analyses',aid)),run_url=run.url if run else None,synchronization=read_receipt(store,'analyses',aid)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=Path,required=True);p.add_argument('--workers',type=int,default=20);args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'): p.error('Authorized compute allocation required')
    run_within(args.work.resolve(),args.workers)
