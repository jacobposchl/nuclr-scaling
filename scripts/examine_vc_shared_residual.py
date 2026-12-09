"""PCA, clustering and leakage-controlled probes of the E10 three-source residual."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import multiprocessing as mp
import os
from pathlib import Path
from src.artifacts.lifecycle import resolve_path
import shutil
import time
import warnings

import numpy as np
from scipy.stats import spearmanr
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import (adjusted_mutual_info_score, adjusted_rand_score,
                             balanced_accuracy_score, f1_score, r2_score, silhouette_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, SplineTransformer

from scripts.analyze_vc_three_view_shared import fit_shared, scores, fit_map, rank_curves, choose_rank
from scripts.analyze_residual_recording_structure import group_projection
from scripts.decode_pretrain_eval_cosmos import fit_logreg
from scripts.residualize_joint_vc_embeddings import group_folds
from scripts.compare_vc_embedding_similarity import write_csv
from src.artifacts.brain_region_decoding import beryl_gray_mapping, region_cohorts
from src.artifacts.store import ArtifactStore, file_digest, write_json

PARENT='34e0b297fc9f54fdea398c4e886daf37c83e717e0534c0cb88f5e479f0333706'
KINDS=('Joint','Shared','Residual')


def nested_training_predictions(views,joint,animals,output=None):
    """Construct decoder training features using ONLY outer-training animals.

    Each inner held-out animal also has its subtraction fitted elsewhere.
    Rank is selected by another three-way split inside inner training animals.
    """
    folds=group_folds(animals,3,101);pred=np.empty_like(joint);audit=[]
    for f in range(3):
        train,test=folds!=f,folds==f
        a=[x[train] for x in views];b=[x[test] for x in views]
        k=choose_rank(rank_curves(a,animals[train]),.9)
        model=fit_shared(a)
        w,bias=fit_map(sum(scores(model,a,k))/3,joint[train])
        pred[test]=sum(scores(model,b,k))/3@w+bias
        audit.append(dict(fold=f,rank=k,train_animals=sorted(set(animals[train])),test_animals=sorted(set(animals[test]))))
        if output is not None:
            np.savez(output/f'inner_{f}.npz',**model,rank=k,w=w,bias=bias,train_indices=np.flatnonzero(train),test_indices=np.flatnonzero(test))
    return pred,audit


def save_logreg(model,path):
    scaler=model.named_steps['scaler'];head=model.named_steps['classifier']
    w=head.coef_/scaler.scale_[None,:];b=head.intercept_-w@scaler.mean_
    np.savez(path,classes=head.classes_,w=w,bias=b,iterations=head.n_iter_)


def bootstrap_classification(truth,pred,animals,repeats=2000):
    classes,y=np.unique(truth,return_inverse=True);animals,g=np.unique(animals,return_inverse=True)
    lookup={c:i for i,c in enumerate(classes)};p=np.array([lookup[v] for v in pred])
    counts=np.zeros((len(animals),len(classes),len(classes)))
    np.add.at(counts,(g,y,p),1)
    weights=np.random.default_rng(42).multinomial(len(animals),np.full(len(animals),1/len(animals)),repeats)
    matrices=np.einsum('ba,ajk->bjk',weights,counts)
    tp=np.diagonal(matrices,axis1=1,axis2=2);true=matrices.sum(2);positive=matrices.sum(1)
    recalls=np.divide(tp,true,out=np.full_like(tp,np.nan),where=true>0)
    f1=np.divide(2*tp,true+positive,out=np.full_like(tp,np.nan),where=true+positive>0)
    result=dict(balanced_accuracy=float(balanced_accuracy_score(truth,pred)),macro_f1=float(f1_score(truth,pred,average='macro',zero_division=0)))
    for key,draws in (('balanced_accuracy',np.nanmean(recalls,axis=1)),('macro_f1',np.nanmean(f1,axis=1))):
        result[key+'_low'],result[key+'_high']=map(float,np.quantile(draws,[.025,.975]))
    return result


def bootstrap_rate(y,pred,animals):
    unique,groups=np.unique(animals,return_inverse=True)
    n=np.bincount(groups);s=np.bincount(groups,weights=y);q=np.bincount(groups,weights=y*y)
    error=np.bincount(groups,weights=(y-pred)**2)
    w=np.random.default_rng(42).multinomial(len(unique),np.full(len(unique),1/len(unique)),2000)
    denom=w@q-(w@s)**2/(w@n);draws=1-(w@error)/denom
    low,high=map(float,np.quantile(draws,[.025,.975]))
    return dict(r2=float(r2_score(y,pred)),r2_low=low,r2_high=high,spearman=float(spearmanr(y,pred).statistic))


def bootstrap_known_identity(truth,pred,repeats=2000):
    """Resample neurons within every known identity, retaining the fixed class set.

    Resampling identity classes themselves drops evaluation classes while leaving
    them in the prediction vocabulary, which distorts macro-F1 uncertainty.
    """
    classes,y=np.unique(truth,return_inverse=True);lookup={c:i for i,c in enumerate(classes)}
    p=np.array([lookup[v] for v in pred]);counts=np.zeros((len(classes),len(classes)),dtype=int)
    np.add.at(counts,(y,p),1)
    matrices=np.empty((repeats,len(classes),len(classes)))
    rng=np.random.default_rng(42)
    for i,row in enumerate(counts):matrices[:,i,:]=rng.multinomial(int(row.sum()),row/row.sum(),repeats)
    tp=np.diagonal(matrices,axis1=1,axis2=2);actual=matrices.sum(2);positive=matrices.sum(1)
    result=dict(balanced_accuracy=float(balanced_accuracy_score(truth,pred)),macro_f1=float(f1_score(truth,pred,average='macro')))
    for key,draws in (('balanced_accuracy',np.mean(tp/actual,axis=1)),('macro_f1',np.mean(2*tp/(actual+positive),axis=1))):
        result[key+'_low'],result[key+'_high']=map(float,np.quantile(draws,[.025,.975]))
    return result


def decoding_fold(task):
    cache,parent,stage,fold=task
    cache,parent,stage=Path(cache),Path(parent),Path(stage)
    folder=stage/f'fold_{fold}';folder.mkdir()
    views=[np.load(cache/f'{i}.npy').astype(float) for i in range(3)]
    joint=np.load(cache/'3.npy').astype(float)
    data=np.load(cache/'probe_metadata.npz');animals=data['animals'];folds=data['folds']
    train,test=folds!=fold,folds==fold
    assert not set(animals[train]) & set(animals[test])
    shared_train,audit=nested_training_predictions([x[train] for x in views],joint[train],animals[train],folder)
    for a in audit:
        assert not (set(a['train_animals'])|set(a['test_animals'])) & set(animals[test])
    shared_test=np.load(parent/f'fold_{fold}'/'rho_0.9.npz')['prediction']
    np.testing.assert_allclose(joint[test]-shared_test,np.load(parent/'joint_residual_rho_0.9.npy')[test],rtol=1e-6,atol=1e-6)
    write_json(folder/'audit.json',dict(outer_fold=fold,outer_train_animals=sorted(set(animals[train])),outer_test_animals=sorted(set(animals[test])),inner=audit))
    xs={'Joint':(joint[train],joint[test]),'Shared':(shared_train,shared_test),
        'Residual':(joint[train]-shared_train,joint[test]-shared_test),'Rate only':(data['rates'][train,None],data['rates'][test,None])}
    a,b=data['region_supported'][train],data['region_supported'][test]
    truth_train,truth_test=data['regions'][train][a],data['regions'][test][b]
    classes=np.unique(data['regions'][data['region_supported']])
    if set(truth_train)!=set(classes):raise ValueError('Training fold lacks supported region')
    outputs=dict(test_indices=np.flatnonzero(test),region_test_indices=np.flatnonzero(test)[b])
    for kind,(tx,vx) in xs.items():
        model=fit_logreg(tx[a],truth_train,classes)
        pred=model.predict(vx[b]);outputs[kind+'_region']=pred
        save_logreg(model,folder/(kind.replace(' ','_')+'_region_head.npz'))
        print(f'FOLD {fold} {kind} region F1={f1_score(truth_test,pred,average="macro"):.3f}',flush=True)
        if kind=='Rate only':continue
        scaler=StandardScaler().fit(tx);rx=scaler.transform(tx)
        head=Ridge(alpha=10.,solver='cholesky').fit(rx,data['rates'][train])
        rate_pred=head.predict(scaler.transform(vx));outputs[kind+'_rate']=rate_pred
        weights=head.coef_/scaler.scale_;bias=head.intercept_-weights@scaler.mean_
        np.savez(folder/(kind+'_rate_head.npz'),w=weights,bias=bias)
        # Reverse direction: fraction of representation variance predictable from rate.
        spline=SplineTransformer(n_knots=5,degree=3,include_bias=False).fit(data['rates'][train,None])
        reg=Ridge(alpha=1.,solver='cholesky').fit(spline.transform(data['rates'][train,None]),tx)
        fitted=reg.predict(spline.transform(data['rates'][test,None]))
        outputs[kind+'_from_rate_sse']=np.sum((vx-fitted)**2,axis=1)
        outputs[kind+'_from_rate_null_sse']=np.sum((vx-tx.mean(0))**2,axis=1)
    np.savez(folder/'predictions.npz',**outputs)
    return fold


def identity_probe(joint,shared,residual,metadata,stage):
    # Use ONE fixed subtraction map on animals excluded from its training.
    ids=np.flatnonzero(metadata['folds']==0);animals=metadata['animals'][ids]
    regions=metadata['regions'][ids];labels=np.unique(animals)
    onehot=(regions[:,None]==np.unique(metadata['regions'])[None,:]).astype(float)
    features={'Joint':joint[ids],'Shared':shared[ids],'Residual':residual[ids],
              'Rate only':metadata['rates'][ids,None],'Region only':onehot}
    records=[];predictions={}
    splitter=list(StratifiedKFold(3,shuffle=True,random_state=42).split(ids,animals))
    for kind,x in features.items():
        pred=np.empty_like(animals)
        for f,(train,test) in enumerate(splitter):
            model=fit_logreg(x[train],animals[train],labels);pred[test]=model.predict(x[test])
            save_logreg(model,stage/f'identity_{kind.replace(" ","_")}_{f}.npz')
        rec=dict(representation=kind,classes=len(labels),neurons=len(ids),chance=1/len(labels),
                 **bootstrap_known_identity(animals,pred))
        records.append(rec);predictions[kind]=pred
    np.savez(stage/'identity_predictions.npz',indices=ids,truth=animals,**predictions)
    return records


def clustering_geometry(residual,metadata,stage):
    pca=PCA(n_components=None,svd_solver='covariance_eigh').fit(residual)
    pc=pca.transform(residual);ratio=pca.explained_variance_ratio_;cum=np.cumsum(ratio)
    dims=int(np.searchsorted(cum,.9)+1);features=pc[:,:dims]
    np.savez(stage/'pca.npz',scores=pc,components=pca.components_,mean=pca.mean_,explained_variance_ratio=ratio)
    labels={};records=[]
    for k in (2,4,8,12,20):
        model=MiniBatchKMeans(n_clusters=k,n_init=5,batch_size=2048,random_state=42,max_iter=200).fit(features)
        lab=model.predict(features);labels[k]=lab
        sil=float(silhouette_score(features,lab,sample_size=3000,random_state=42))
        rec=dict(k=k,silhouette=sil,region_ami=float(adjusted_mutual_info_score(metadata['regions'],lab)),
                 animal_ami=float(adjusted_mutual_info_score(metadata['animals'],lab)),
                 outer_fold_ami=float(adjusted_mutual_info_score(metadata['folds'],lab)))
        rate_group,_=group_projection(metadata['rates'][:,None],lab)
        rec['log_rate_variance_explained_by_clusters']=rate_group['explained_fraction']
        records.append(rec)
    best=max(records,key=lambda r:r['silhouette']);k=best['k'];lab=labels[k]
    stability=[]
    for seed in (43,44):
        alt=MiniBatchKMeans(n_clusters=k,n_init=5,batch_size=2048,random_state=seed,max_iter=200).fit_predict(features)
        stability.append(float(adjusted_rand_score(lab,alt)))
    rng=np.random.default_rng(42);gaussian=rng.normal(size=features.shape)*np.sqrt(pca.explained_variance_[:dims])
    null=MiniBatchKMeans(n_clusters=k,n_init=5,batch_size=2048,random_state=42,max_iter=200).fit_predict(gaussian)
    null_sil=float(silhouette_score(gaussian,null,sample_size=3000,random_state=42))
    np.savez(stage/'clusters.npz',**{f'k{k}':v for k,v in labels.items()})
    write_csv(stage/'clustering.csv',records)
    descriptive={}
    for name,key in (('animal_session','animals'),('region','regions'),('outer_fold','folds')):
        descriptive[name]=group_projection(residual,metadata[key])[0]
    fixed=metadata['folds']==0
    descriptive['animal_session_fixed_map']=group_projection(residual[fixed],metadata['animals'][fixed])[0]
    return dict(pc1=float(ratio[0]),pc2=float(ratio[1]),pcs50=int(np.searchsorted(cum,.5)+1),pcs90=dims,
                effective_rank=float(1/np.sum(ratio**2)),best_cluster=best,cluster_seed_ari=stability,
                matched_gaussian_silhouette=null_sil,descriptive_variance=descriptive),records


def geometry_figure(stage,meta,geometry,cluster_records):
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    saved=np.load(stage/'pca.npz');pc=saved['scores'];ratio=saved['explained_variance_ratio']
    k=geometry['best_cluster']['k'];clusters=np.load(stage/'clusters.npz')[f'k{k}']
    rng=np.random.default_rng(42);idx=rng.permutation(len(pc))[:15000]
    fig,axes=plt.subplots(2,3,figsize=(15,8.5))
    regions,counts=np.unique(meta['regions'],return_counts=True)
    top=[r for r in regions[np.argsort(counts)[::-1]] if r!='unmapped'][:8]
    colors=[plt.get_cmap('tab10').colors[i] for i in (0,1,2,3,4,5,6,9)]
    ax=axes[0,0];point_colors=np.tile(np.array([.75,.75,.75,1.]),(len(idx),1));handles=[]
    for i,region in enumerate(top):
        point_colors[meta['regions'][idx]==region,:3]=colors[i]
        handles.append(patches.Patch(color=colors[i],label=region))
    ax.scatter(pc[idx,0],pc[idx,1],s=3,c=point_colors,alpha=.5,rasterized=True)
    handles.append(patches.Patch(color='#BBBBBB',label='Other / non-gray'))
    ax.legend(handles=handles,fontsize=7,ncol=3,loc='upper right',framealpha=.85)
    ax.set_title('Brain region (eight most frequent)')
    ax=axes[0,1];animals,code=np.unique(meta['animals'],return_inverse=True)
    sc=ax.scatter(pc[idx,0],pc[idx,1],c=code[idx],cmap='turbo',s=3,alpha=.6,rasterized=True)
    fig.colorbar(sc,ax=ax,label='Animal/session index');ax.set_title('Animal = session in this cohort')
    ax=axes[0,2];sc=ax.scatter(pc[idx,0],pc[idx,1],c=meta['rates'][idx],s=3,cmap='viridis',alpha=.6,rasterized=True)
    fig.colorbar(sc,ax=ax,label='log(1 + firing rate in Hz)');ax.set_title('Firing rate')
    ax=axes[1,0];sc=ax.scatter(pc[idx,0],pc[idx,1],c=clusters[idx],s=3,cmap=plt.get_cmap('tab10',k),vmin=-.5,vmax=k-.5,alpha=.6,rasterized=True)
    fig.colorbar(sc,ax=ax,ticks=range(k),label='Cluster');ax.set_title(f'Clustering in {geometry["pcs90"]} PCs · k={k}')
    ax=axes[1,1];sc=ax.scatter(pc[idx,0],pc[idx,1],c=meta['folds'][idx],s=3,cmap=plt.get_cmap('tab10',5),vmin=-.5,vmax=4.5,alpha=.6,rasterized=True)
    fig.colorbar(sc,ax=ax,ticks=range(5),label='Subtraction fold');ax.set_title('Check for fold-specific structure')
    ax=axes[1,2];ax.plot(np.arange(1,len(ratio)+1),100*np.cumsum(ratio),color='#2878B5')
    ax.axhline(90,color='#888888',ls='--');ax.set(xlabel='Number of principal components',ylabel='Cumulative residual variance (%)',title='Variance spectrum',ylim=(0,102))
    for ax in list(axes[0])+list(axes[1,:2]):
        ax.set(xlabel=f'PC1 ({100*ratio[0]:.1f}%)',ylabel=f'PC2 ({100*ratio[1]:.1f}%)')
    for ax in axes.ravel():ax.spines[['top','right']].set_visible(False)
    fig.suptitle('VC joint residual after three-source shared subtraction · E10',fontsize=16,fontweight='bold')
    fig.text(.5,.012,'Descriptive PCA of all out-of-fold residuals; no coordinate standardization. Clustering uses PCs retaining 90% variance, not just the displayed two.\n'
             'Each animal has one session. Colors and clusters are associations, not independent biological effects.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.065,1,.95))
    for ext in ('png','pdf','svg'):fig.savefig(stage/f'residual_geometry.{ext}',dpi=170,facecolor='white')
    plt.close(fig)


def decoding_figure(stage,region,rate,identity):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(14,5.2))
    colors={'Joint':'#2878B5','Shared':'#E69F00','Residual':'#009E73','Rate only':'#888888','Region only':'#8866AA'}
    for ax,records,key,title,ylabel in ((axes[0],region,'macro_f1','Brain region · held-out animals','Macro F1 (%)'),
        (axes[1],rate,'r2','Rate · held-out animals','R² for log(1 + rate) (%)'),
        (axes[2],identity,'balanced_accuracy','Animal/session · known recordings','Balanced accuracy (%)')):
        for i,r in enumerate(records):
            val=100*r[key];lo=100*r[key+'_low'];hi=100*r[key+'_high']
            ax.bar(i,val,color=colors[r['representation']],width=.65)
            ax.vlines(i,lo,hi,color='#333333');ax.hlines([lo,hi],i-.06,i+.06,color='#333333')
            ax.text(i,max(val,hi)+2,f'{val:.1f}',ha='center',fontsize=9)
        ax.set_xticks(range(len(records)),[r['representation'].replace(' only','\nonly') for r in records],rotation=20,ha='right')
        ax.set(title=title,ylabel=ylabel,ylim=(min(0,min(100*r[key+'_low'] for r in records)-5),105))
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    axes[2].axhline(100*identity[0]['chance'],color='#555555',ls='--',label='Chance');axes[2].legend(fontsize=8)
    fig.suptitle('What remains decodable after shared-structure subtraction?',fontsize=15,fontweight='bold')
    fig.text(.5,.015,'Region: scaled, class-balanced logistic regression (C=1). Rate: scaled ridge. All subtraction fits stay inside outer training animals.\n'
             'Identity: new neurons from known recordings. 95% conditional intervals: animal bootstrap for region/rate; within-identity neuron bootstrap for identity.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.12,1,.94))
    for ext in ('png','pdf','svg'):fig.savefig(stage/f'residual_decoding.{ext}',dpi=180,facecolor='white')
    plt.close(fig)


def run(args):
    start=time.monotonic();store=ArtifactStore(args.store);parent=store.path('analyses',PARENT)
    store.read('analyses',PARENT,verify=True)
    with (parent/'cohort.csv').open() as f:rows=list(csv.DictReader(f))
    oldcache=resolve_path(args.store/'analysis_runs/vc-three-view-shared-e10-20261205/cache', root=args.store)
    cache=args.work/'cache';cache.mkdir(parents=True,exist_ok=True)
    # Verify raw arrays against the parent's consumed float32 unit-mean hashes is
    # inherited from the prior verified analysis; additionally check its subtraction.
    arrays=[np.load(oldcache/f'{i}.npy') for i in range(4)]
    joint=arrays[3].astype(float);shared=np.load(parent/'joint_prediction_rho_0.9.npy');residual=np.load(parent/'joint_residual_rho_0.9.npy').astype(float)
    np.testing.assert_allclose(joint-shared,residual,rtol=1e-6,atol=1e-6)
    animals=np.array([r['subject_uid'] for r in rows]);sessions=np.array([r['session_uid'] for r in rows])
    if any(len(set(sessions[animals==a]))!=1 for a in np.unique(animals)) or any(len(set(animals[sessions==s]))!=1 for s in np.unique(sessions)):
        raise ValueError('Animal/session equivalence assumption does not hold')
    folds=np.array([int(r['outer_fold']) for r in rows]);mapping=beryl_gray_mapping(args.atlas)
    typed=[dict(r,firing_rate_hz=float(r['firing_rate_hz'])) for r in rows]
    indices,coverage=region_cohorts(typed,mapping,50,5);selected=indices['allen_visual_coding']
    supported=np.zeros(len(rows),dtype=bool);supported[selected]=True
    regions=np.array([mapping[r['brain_region']] or 'unmapped' for r in rows])
    data=dict(animals=animals,sessions=sessions,folds=folds,rates=np.log1p([float(r['firing_rate_hz']) for r in rows]),regions=regions,region_supported=supported)
    for i,x in enumerate(arrays):np.save(cache/f'{i}.npy',x)
    np.savez(cache/'probe_metadata.npz',**data)
    for f in range(5):
        if set(regions[supported & (folds!=f)])!=set(regions[supported]):raise ValueError('A region lacks outer training support')
    print(f'COHORT neurons={len(rows)} animals={len(set(animals))} region_neurons={supported.sum()} regions={len(set(regions[supported]))}',flush=True)
    recipe=dict(operation='vc_shared_residual_characterization_v1',parent=PARENT,threshold=.9,
        representations=KINDS,region='Beryl gray regions with >=50 neurons and >=5 animals; balanced scaled logreg C=1, no tuning',
        rate='Predict log1p Hz with standardized ridge alpha=10; reverse direction spline(5 knots,degree3)+ridge alpha=1',
        outer='Parent five animal folds; nested training residuals from three animal folds, with three-way inner rank selection. Outer test animals never influence training features.',
        identity='Three stratified neuron folds in outer test fold 0 only; one fixed subtraction map excludes all these animals. 12 known animal/session labels, not unseen-animal classification.',
        geometry='PCA on unstandardized pooled OOF residuals; MiniBatchKMeans k=2,4,8,12,20 on PCs retaining90%; silhouette sample3000; two seed comparisons and matched-covariance Gaussian reference',
        uncertainty='2000 animal bootstrap draws for region/rate; identity resamples neurons within each fixed class. Conditional on fitted heads.',
        limitations=['Dataset identity not testable: VC only.','Animal and session one-to-one; cannot separate their effects.',
                     'Pooled OOF geometry may contain subtraction-fold structure; report fold associations and a single-map animal variance estimate.',
                     'VC-only and joint encoders pretrained on VC; downstream animal holdout is not encoder holdout.',
                     'Clusters and nuisance associations are descriptive, not proof of cell classes or causal structure.'],
        runner_sha256=file_digest(__file__),parent_helper_sha256=file_digest(Path(__file__).with_name('analyze_vc_three_view_shared.py')),
        atlas_hashes={n:file_digest(args.atlas/n) for n in ('beryl.npy','allen_structure_tree.csv')})
    with store.build('analyses',recipe,'VC shared residual characterization',[dict(kind='analyses',id=PARENT)]) as (stage,aid):
        if stage is not None:
            shutil.copyfile(__file__,stage/'runner.py');shutil.copyfile(parent/'cohort.csv',stage/'cohort.csv');write_csv(stage/'region_coverage.csv',coverage)
            np.savez(stage/'metadata.npz',**data)
            tasks=[(str(cache),str(parent),str(stage),f) for f in range(5)]
            with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn')) as pool:list(pool.map(decoding_fold,tasks))
            region_results=[];rate_results=[];reverse_results=[]
            for kind in (*KINDS,'Rate only'):
                pred=np.empty(supported.sum(),dtype=regions.dtype);full_pred=np.full(len(rows),'',dtype=regions.dtype)
                rate_pred=np.empty(len(rows));sse=np.empty(len(rows));null=np.empty(len(rows))
                for f in range(5):
                    saved=np.load(stage/f'fold_{f}'/'predictions.npz')
                    full_pred[saved['region_test_indices']]=saved[kind+'_region']
                    if kind!='Rate only':
                        rate_pred[saved['test_indices']]=saved[kind+'_rate']
                        sse[saved['test_indices']]=saved[kind+'_from_rate_sse'];null[saved['test_indices']]=saved[kind+'_from_rate_null_sse']
                assert np.all(full_pred[supported]!='')
                region_results.append(dict(representation=kind,**bootstrap_classification(regions[supported],full_pred[supported],animals[supported])))
                np.save(stage/f'{kind.replace(" ","_")}_region_predictions.npy',full_pred)
                if kind!='Rate only':
                    rate_results.append(dict(representation=kind,**bootstrap_rate(data['rates'],rate_pred,animals)))
                    values={'Joint':joint,'Shared':shared,'Residual':residual}[kind]
                    total=np.sum((values-values.mean(0))**2)
                    reverse_results.append(dict(representation=kind,rate_explained_fraction=float((null.sum()-sse.sum())/total)))
                    np.save(stage/f'{kind}_rate_predictions.npy',rate_pred)
            identity=identity_probe(joint,shared,residual,data,stage)
            geometry,cluster_records=clustering_geometry(residual,data,stage)
            geometry_figure(stage,data,geometry,cluster_records);decoding_figure(stage,region_results,rate_results,identity)
            result=dict(neurons=len(rows),animals=len(set(animals)),sessions=len(set(sessions)),
                        region_neurons=int(supported.sum()),region_classes=len(set(regions[supported])),
                        region=region_results,rate=rate_results,representation_explained_by_rate=reverse_results,
                        identity=identity,geometry=geometry,dataset_decoding='Not identifiable: VC only',animal_vs_session='Not separable: one session per animal')
            write_json(stage/'results.json',result)
            for name,records in [('region_metrics',region_results),('rate_metrics',rate_results),('identity_metrics',identity),('rate_explains_structure',reverse_results)]:write_csv(stage/f'{name}.csv',records)
    manifest=store.read('analyses',aid,verify=True);shutil.copytree(store.path('analyses',aid),args.export,dirs_exist_ok=True)
    done=dict(state='completed',analysis_id=aid,path=str(store.path('analyses',aid)),files_verified=len(manifest['files']),export=str(args.export),elapsed_seconds=time.monotonic()-start)
    write_json(args.work/'completed.json',done);print(json.dumps(done),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('store','work','atlas','export'):parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--workers',type=int,default=5);args=parser.parse_args()
    if not os.environ.get('SLURM_STEP_ID'):parser.error('Authorized compute step required')
    if args.workers>int(os.environ.get('SLURM_CPUS_PER_TASK','1')):parser.error('CPU budget exceeded')
    args.work.mkdir(parents=True,exist_ok=True);run(args)
