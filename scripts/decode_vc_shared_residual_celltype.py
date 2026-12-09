"""Verified optotagged VC cell types in joint, shared and residual E10 embeddings."""
import argparse
import csv
import json
import os
from pathlib import Path
from src.artifacts.lifecycle import resolve_path
import shutil
import time
import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, confusion_matrix
from scripts.analyze_vc_three_view_shared import scores
from scripts.decode_pretrain_eval_cosmos import fit_logreg
from scripts.examine_vc_shared_residual import save_logreg
from scripts.decode_vc_epochs import select_cells
from scripts.compare_vc_embedding_similarity import write_csv
from src.artifacts.embedding_overview import add_coding_labels
from src.artifacts.store import ArtifactStore, file_digest, write_json

SHARED='34e0b297fc9f54fdea398c4e886daf37c83e717e0534c0cb88f5e479f0333706'
NESTED='75fa629c3a42e2e783f70317a1a4ba54d92f5e26b8d4823cb222c92e6ed64381'
CLASSES=np.array(['Pvalb','Sst','Vip'])
KINDS=('Joint','Shared','Residual','Rate only')


def evaluate(truth,predictions,animals,repeats=5000):
    subjects,g=np.unique(animals,return_inverse=True);lookup={v:i for i,v in enumerate(CLASSES)}
    y=np.array([lookup[v] for v in truth]);genotype=np.array([np.unique(truth[animals==s]).item() for s in subjects])
    rng=np.random.default_rng(42);weights=np.zeros((repeats,len(subjects)))
    for cell in CLASSES:
        idx=np.flatnonzero(genotype==cell)
        weights[:,idx]=rng.multinomial(len(idx),np.full(len(idx),1/len(idx)),repeats)
    metrics=[];draws={};confusions={}
    for kind,pred in predictions.items():
        counts=np.zeros((len(subjects),3,3));p=np.array([lookup[v] for v in pred]);np.add.at(counts,(g,y,p),1)
        matrices=np.einsum('ba,ajk->bjk',weights,counts)
        tp=np.diagonal(matrices,axis1=1,axis2=2);actual=matrices.sum(2);positive=matrices.sum(1)
        draws[kind]={'balanced_accuracy':np.mean(tp/actual,axis=1),'macro_f1':np.mean(2*tp/(actual+positive),axis=1)}
        record=dict(representation=kind,balanced_accuracy=float(balanced_accuracy_score(truth,pred)),macro_f1=float(f1_score(truth,pred,average='macro')))
        for key,values in draws[kind].items():record[key+'_low'],record[key+'_high']=map(float,np.quantile(values,[.025,.975]))
        cm=confusion_matrix(truth,pred,labels=CLASSES);confusions[kind]=cm.tolist()
        for i,c in enumerate(CLASSES):record[c+'_recall']=float(cm[i,i]/cm[i].sum())
        metrics.append(record)
    differences=[]
    for baseline,candidate in (('Shared','Residual'),('Rate only','Residual'),('Joint','Residual')):
        for key in ('balanced_accuracy','macro_f1'):
            d=draws[candidate][key]-draws[baseline][key]
            value=next(r[key] for r in metrics if r['representation']==candidate)-next(r[key] for r in metrics if r['representation']==baseline)
            lo,hi=map(float,np.quantile(d,[.025,.975]))
            differences.append(dict(baseline=baseline,candidate=candidate,metric=key,difference=value,ci_low=lo,ci_high=hi))
    return metrics,differences,confusions,draws


def render(stage,metrics,confusions,n,animals):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,3,figsize=(13,4.8))
    colors=('#2878B5','#E69F00','#009E73','#888888')
    for ax,key,title in zip(axes[:2],('balanced_accuracy','macro_f1'),('Balanced accuracy','Macro F1')):
        for i,(r,c) in enumerate(zip(metrics,colors)):
            value=100*r[key];low=100*r[key+'_low'];high=100*r[key+'_high']
            ax.bar(i,value,color=c,width=.65);ax.vlines(i,low,high,color='#333333');ax.hlines([low,high],i-.06,i+.06,color='#333333')
            ax.text(i,high+2,f'{value:.1f}%',ha='center',fontsize=9)
        ax.set_xticks(range(4),KINDS,rotation=20,ha='right');ax.set(title=title,ylabel=title+' (%)',ylim=(0,105))
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    axes[0].axhline(100/3,color='#555555',ls='--',lw=1,label='Chance');axes[0].legend(fontsize=8)
    cm=np.array(confusions['Residual']);normalized=cm/cm.sum(1,keepdims=True)
    ax=axes[2];im=ax.imshow(normalized,vmin=0,vmax=1,cmap='Greens')
    for i in range(3):
        for j in range(3):ax.text(j,i,f'{100*normalized[i,j]:.1f}%\n(n={cm[i,j]})',ha='center',va='center',color='white' if normalized[i,j]>.6 else '#222222',fontsize=9)
    ax.set_xticks(range(3),['Pvalb','SST','VIP']);ax.set_yticks(range(3),['Pvalb','SST','VIP'])
    ax.set(title='Residual · per-class predictions',xlabel='Predicted cell type',ylabel='Verified cell type')
    fig.suptitle('Cell-type information after three-source shared subtraction · VC E10',fontsize=15,fontweight='bold')
    fig.text(.5,.02,f'{n} verified optotagged neurons · {animals} animals · five animal-held-out folds\n'
        'Scaled, class-balanced logistic regression (C=1); subtraction fits exclude evaluation animals.\n'
        '95% paired animal-bootstrap intervals, stratified by cell type, conditional on fitted models. VC-only and joint pretrained on VC.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.16,1,.93))
    for ext in ('png','pdf','svg'):fig.savefig(stage/f'residual_cell_type.{ext}',dpi=190,facecolor='white')
    plt.close(fig)


def run(args):
    start=time.monotonic();store=ArtifactStore(args.store)
    parent=store.path('analyses',SHARED);nested=store.path('analyses',NESTED)
    store.read('analyses',SHARED,verify=True);store.read('analyses',NESTED,verify=True)
    labels=args.store.parent/'artifacts/.working/cache/allen_vc_cell_types/allen_vc_2019.csv'
    source=json.loads(labels.with_name('source.json').read_text())
    if file_digest(labels)!=source['sha256']:raise ValueError('Annotation checksum mismatch')
    with (parent/'cohort.csv').open() as f:rows=list(csv.DictReader(f))
    rows=[dict(r,firing_rate_hz=float(r['firing_rate_hz'])) for r in rows]
    annotated=add_coding_labels(rows,labels)
    with labels.open() as f:lookup={(r['session_id'],r['unit_id']):r for r in csv.DictReader(f)}
    ids=select_cells(annotated,lookup,CLASSES)
    selected=np.zeros(len(rows),dtype=bool);selected[ids]=True
    animals=np.array([r['subject_uid'] for r in rows]);folds=np.array([int(r['outer_fold']) for r in rows])
    all_labels=np.array([r['cell_type'] for r in annotated]);truth=all_labels[ids]
    coverage=[dict(cell_type=c,neurons=int(np.sum(truth==c)),animals=len(set(animals[ids][truth==c]))) for c in CLASSES]
    if min(r['animals'] for r in coverage)<2:raise ValueError('Insufficient animal replication')
    for f in range(5):
        if set(all_labels[selected&(folds!=f)])!=set(CLASSES):raise ValueError('Training fold lacks a cell type')
    cache=resolve_path(args.store/'analysis_runs/vc-residual-characterization-e10-20261205/cache', root=args.store)
    views=[np.load(cache/f'{i}.npy').astype(float) for i in range(3)]
    joint=np.load(cache/'3.npy').astype(float)
    shared=np.load(parent/'joint_prediction_rho_0.9.npy')
    residual=joint-shared
    np.testing.assert_allclose(residual,np.load(parent/'joint_residual_rho_0.9.npy'),atol=1e-6,rtol=1e-6)
    rate=np.log1p([r['firing_rate_hz'] for r in rows])[:,None]
    print('COHORT '+json.dumps(coverage),flush=True)
    recipe=dict(operation='vc_shared_residual_celltype_v1',shared_parent=SHARED,nested_maps=NESTED,
        labels=source,classes=CLASSES.tolist(),cohort='Positive-rate explicitly optotag-positive Pvalb/Sst/Vip; unlabeled neurons are not negative examples.',
        validation='Same five outer animal folds as residual analysis; saved nested inner maps reconstruct labeled training features. All subtraction fits exclude outer evaluation animals.',
        classifier='StandardScaler + class-balanced LogisticRegression(C=1,solver=newton-cg,max_iter=1000); no C/scaling/threshold tuning.',
        bootstrap='5000 paired animal resamples within each true cell type, conditional on fixed fitted models.',
        interpretation='Cell type is confounded with genotype/animal; animal holdout avoids identifying labeled animals. VC-only and joint encoders saw VC during pretraining.',
        runner_sha256=file_digest(__file__))
    with store.build('analyses',recipe,'VC residual cell-type information',[dict(kind='analyses',id=p) for p in (SHARED,NESTED)]) as (stage,aid):
        if stage is not None:
            shutil.copyfile(__file__,stage/'runner.py');write_csv(stage/'coverage.csv',coverage)
            write_csv(stage/'cohort.csv',[annotated[i] for i in ids])
            pred={kind:np.full(len(rows),'',dtype='<U16') for kind in KINDS};audit=[]
            for f in range(5):
                full_train=np.flatnonzero(folds!=f);train=np.flatnonzero(selected&(folds!=f));test=np.flatnonzero(selected&(folds==f))
                assert not set(animals[train])&set(animals[test])
                folder=stage/f'fold_{f}';folder.mkdir()
                loc=np.full(len(rows),-1,dtype=int);loc[train]=np.arange(len(train))
                shared_train=np.full((len(train),256),np.nan)
                saved_audit=json.loads((nested/f'fold_{f}'/'audit.json').read_text())
                assert set(saved_audit['outer_test_animals'])==set(animals[folds==f])
                for inner in range(3):
                    params=np.load(nested/f'fold_{f}'/f'inner_{inner}.npz')
                    innertrain=full_train[params['train_indices']];innertest=full_train[params['test_indices']]
                    assert not set(animals[innertrain])&set(animals[innertest])
                    assert not set(animals[innertrain])&set(animals[folds==f])
                    query=innertest[selected[innertest]]
                    if len(query):
                        z=sum(scores(params,[x[query] for x in views],int(params['rank'])))/3
                        shared_train[loc[query]]=z@params['w']+params['bias']
                if not np.isfinite(shared_train).all():raise ValueError('Incomplete training predictions')
                features={'Joint':(joint[train],joint[test]),'Shared':(shared_train,shared[test]),
                          'Residual':(joint[train]-shared_train,residual[test]),'Rate only':(rate[train],rate[test])}
                for kind,(tx,vx) in features.items():
                    model=fit_logreg(tx,all_labels[train],CLASSES)
                    guessed=model.predict(vx);pred[kind][test]=guessed
                    name=kind.replace(' ','_');save_logreg(model,folder/f'{name}_head.npz')
                    head=np.load(folder/f'{name}_head.npz')
                    rebuilt=head['classes'][np.argmax(vx@head['w'].T+head['bias'],axis=1)]
                    np.testing.assert_array_equal(guessed,rebuilt)
                    np.savez(folder/f'{name}_predictions.npz',indices=test,truth=all_labels[test],prediction=guessed,probabilities=model.predict_proba(vx))
                audit.append(dict(fold=f,train_animals=sorted(set(animals[train])),test_animals=sorted(set(animals[test])),train_neurons=len(train),test_neurons=len(test),nested_audit=saved_audit))
                print(f'FOLD {f} complete',flush=True)
            pred={k:v[ids] for k,v in pred.items()}
            assert all(np.all(v!='') for v in pred.values())
            metrics,differences,confusions,draws=evaluate(truth,pred,animals[ids])
            np.savez(stage/'predictions.npz',indices=ids,truth=truth,animal=animals[ids],folds=folds[ids],**pred)
            np.savez(stage/'bootstrap_draws.npz',**{k+'_'+metric:v for k,items in draws.items() for metric,v in items.items()})
            write_csv(stage/'metrics.csv',metrics);write_csv(stage/'paired_differences.csv',differences);write_json(stage/'audit.json',audit)
            result=dict(neurons=len(ids),animals=len(set(animals[ids])),coverage=coverage,metrics=metrics,paired_differences=differences,confusions=confusions)
            write_json(stage/'results.json',result);render(stage,metrics,confusions,len(ids),len(set(animals[ids])))
    manifest=store.read('analyses',aid,verify=True);shutil.copytree(store.path('analyses',aid),args.export,dirs_exist_ok=True)
    record=dict(state='completed',analysis_id=aid,path=str(store.path('analyses',aid)),export=str(args.export),files_verified=len(manifest['files']),elapsed_seconds=time.monotonic()-start)
    write_json(args.work/'completed.json',record);print(json.dumps(record),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('store','work','export'):parser.add_argument('--'+key,type=Path,required=True)
    args=parser.parse_args()
    if not os.environ.get('SLURM_STEP_ID'):parser.error('Compute step required')
    args.work.mkdir(parents=True,exist_ok=True);run(args)
