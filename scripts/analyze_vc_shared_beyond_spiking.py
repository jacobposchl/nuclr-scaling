"""Three-view VB/IBL/joint E10 sharing on VC, adjusted for measured spike statistics."""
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
import joblib
import numpy as np
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import r2_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from scripts.analyze_vc_three_view_shared import fit_shared, scores, rank_curves, choose_rank, correlations, fit_map, PAIRS
from scripts.compare_vc_embedding_similarity import linear_cka, write_csv
from scripts.decode_pretrain_eval_cosmos import fit_logreg
from scripts.examine_vc_shared_residual import save_logreg, bootstrap_known_identity
from scripts.residualize_joint_vc_embeddings import variance_metrics, bootstrap_metrics
from scripts.decode_vc_epochs import select_cells
from src.artifacts.embedding_overview import add_coding_labels
from src.artifacts.store import ArtifactStore, file_digest, write_json

PARENT='34e0b297fc9f54fdea398c4e886daf37c83e717e0534c0cb88f5e479f0333706'
KINDS=('VB-only','IBL-only','Joint','Shared','Adjusted shared','Statistics','Statistics + adjusted')
NAMES=('VB-only','IBL-only','Joint')
SIGNED=(10,13,15)

def transform_stats(x):
    x=x.copy();positive=[i for i in range(x.shape[1]) if i not in SIGNED]
    x[:,positive]=np.log1p(x[:,positive]);return x

class StatisticBasis:
    """Train-only median imputation, additive splines, and pairwise interactions."""
    def fit(self,x):
        x=transform_stats(x);self.median=np.nanmedian(x,axis=0)
        if not np.isfinite(self.median).all():raise ValueError('All-missing training statistic')
        a=np.where(np.isfinite(x),x,self.median)
        self.lo,self.hi=np.quantile(a,[.005,.995],axis=0)
        self.hi=np.maximum(self.hi,self.lo+1e-8)
        a=np.clip(a,self.lo,self.hi)
        self.scaler=StandardScaler().fit(a)
        self.spline=SplineTransformer(n_knots=5,degree=3,include_bias=False,extrapolation='constant').fit(a)
        self.pairs=np.array([(i,j) for i in range(a.shape[1]) for j in range(i+1,a.shape[1])])
        design=self._design(x)
        self.design_scaler=StandardScaler().fit(design)
        return self
    def _design(self,x):
        missing=~np.isfinite(x);a=np.clip(np.where(missing,self.median,x),self.lo,self.hi)
        z=self.scaler.transform(a)
        return np.column_stack([self.spline.transform(a),z,z[:,self.pairs[:,0]]*z[:,self.pairs[:,1]],missing.astype(float)])
    def transform(self,x):return self.design_scaler.transform(self._design(transform_stats(x)))
    def targets(self,x):
        t=transform_stats(x);return np.where(np.isfinite(t),t,self.median)

def adjusted_fit(za,zb,qa,qb):
    ridge=Ridge(alpha=.001*len(qa)).fit(qa,np.column_stack(za))
    a=np.split(np.column_stack(za)-ridge.predict(qa),3,axis=1)
    b=np.split(np.column_stack(zb)-ridge.predict(qb),3,axis=1)
    return a,b,ridge

def paired_classification(truth,predictions,animals,celltype=False,repeats=2000):
    classes,y=np.unique(truth,return_inverse=True);subjects,g=np.unique(animals,return_inverse=True)
    rng=np.random.default_rng(42)
    if celltype:
        labels=np.array([np.unique(truth[animals==s]).item() for s in subjects]);weights=np.zeros((repeats,len(subjects)))
        for c in classes:
            ids=np.flatnonzero(labels==c);weights[:,ids]=rng.multinomial(len(ids),np.ones(len(ids))/len(ids),repeats)
    else:weights=rng.multinomial(len(subjects),np.ones(len(subjects))/len(subjects),repeats)
    lookup={c:i for i,c in enumerate(classes)};out=[];draws={}
    for kind,pred in predictions.items():
        p=np.array([lookup[v] for v in pred]);counts=np.zeros((len(subjects),len(classes),len(classes)))
        np.add.at(counts,(g,y,p),1);cm=np.einsum('ba,ajk->bjk',weights,counts)
        tp=np.diagonal(cm,axis1=1,axis2=2);actual=cm.sum(2);positive=cm.sum(1)
        # Define the region estimand over classes supported in each animal resample.
        mask=actual>0
        recall=np.divide(tp,actual,out=np.zeros_like(tp),where=mask)
        f1=np.divide(2*tp,actual+positive,out=np.zeros_like(tp),where=actual+positive>0)
        d=dict(balanced_accuracy=(recall*mask).sum(1)/mask.sum(1),macro_f1=(f1*mask).sum(1)/mask.sum(1))
        rec=dict(representation=kind,balanced_accuracy=float(balanced_accuracy_score(truth,pred)),macro_f1=float(f1_score(truth,pred,average='macro',zero_division=0)))
        for key,v in d.items():rec[key+'_low'],rec[key+'_high']=map(float,np.quantile(v,[.025,.975]))
        out.append(rec);draws[kind]=d
    diffs=[]
    for baseline,candidate in [('Shared','Adjusted shared'),('Statistics','Adjusted shared'),('Statistics','Statistics + adjusted')]:
        for metric in ('balanced_accuracy','macro_f1'):
            d=draws[candidate][metric]-draws[baseline][metric]
            value=next(r[metric] for r in out if r['representation']==candidate)-next(r[metric] for r in out if r['representation']==baseline)
            low,high=map(float,np.quantile(d,[.025,.975]));diffs.append(dict(baseline=baseline,candidate=candidate,metric=metric,difference=value,low=low,high=high))
    return out,diffs

def fold_task(task):
    work,stage,fold=map(str,task);work=Path(work);stage=Path(stage);fold=int(fold)
    folder=stage/f'fold_{fold}';folder.mkdir()
    data=np.load(work/'metadata.npz');animals=data['animals'];folds=data['folds'];train=folds!=fold;test=~train
    assert not set(animals[train])&set(animals[test])
    views=[np.load(work/'cache'/f'{i}.npy').astype(float) for i in range(3)]
    stats=np.load(work/'statistics/statistics.npz')['values'];basis=StatisticBasis().fit(stats[train])
    qa,qb=basis.transform(stats[train]),basis.transform(stats[test]);joblib.dump(basis,folder/'statistic_basis.joblib')
    a,b=[x[train] for x in views],[x[test] for x in views]
    curves=rank_curves(a,animals[train]);ranks={str(t):choose_rank(curves,t) for t in (.8,.9,.95)};k=ranks['0.9']
    if k<1:raise ValueError('No validated shared axes')
    model=fit_shared(a);za,zb=scores(model,a,k),scores(model,b,k)
    ca,cb,nuisance=adjusted_fit(za,zb,qa,qb);joblib.dump(nuisance,folder/'nuisance.joblib')
    sa,sb=sum(za)/3,sum(zb)/3;ra,rb=sum(ca)/3,sum(cb)/3
    w,bias=fit_map(sa,a[2]);shared=sb@w+bias;remaining=rb@w
    np.savez(folder/'maps.npz',**model,rank=k,rank_curves=curves,w=w,bias=bias,
             train_indices=np.flatnonzero(train),test_indices=np.flatnonzero(test))
    np.savez(folder/'representations.npz',shared_scores=sb,adjusted_scores=rb,shared_joint=shared,adjusted_joint=remaining,
             raw_view_scores=np.array(zb),adjusted_view_scores=np.array(cb))
    features={'VB-only':(a[0],b[0]),'IBL-only':(a[1],b[1]),'Joint':(a[2],b[2]),
              'Shared':(sa,sb),'Adjusted shared':(ra,rb),'Statistics':(qa,qb),
              'Statistics + adjusted':(np.column_stack([qa,ra]),np.column_stack([qb,rb]))}
    predictions=dict(indices=np.flatnonzero(test));audit=dict(fold=fold,rank=k,ranks=ranks,
        train_animals=sorted(set(animals[train])),test_animals=sorted(set(animals[test])),
        shared_pair_mean_correlations=[float(correlations(zb[i],zb[j]).mean()) for i,j in PAIRS],
        adjusted_pair_mean_correlations=[float(correlations(cb[i],cb[j]).mean()) for i,j in PAIRS],
        raw_cka=[[linear_cka(b[i],b[j]) for j in range(3)] for i in range(3)],
        adjusted_shared_cka=[[linear_cka(cb[i],cb[j]) for j in range(3)] for i in range(3)])
    print(f'FOLD {fold}: shared rank {k}; fitting region and cell-type probes',flush=True)
    for target,maskkey in [('region','region_supported'),('celltype','cell_supported')]:
        labels=data[target];mask=data[maskkey];ia=mask[train];ib=mask[test];classes=np.unique(labels[mask])
        assert set(labels[train][ia])==set(classes)
        for kind,(tx,vx) in features.items():
            head=fit_logreg(tx[ia],labels[train][ia],classes);guess=head.predict(vx[ib]);predictions[target+'__'+kind]=guess
            save_logreg(head,folder/(target+'__'+kind.replace(' ','_')+'.npz'))
        predictions[target+'_indices']=np.flatnonzero(test&mask)
    # Residual nuisance decodability: independent supervised probes, evaluated on held-out animals.
    ta,tb=basis.targets(stats[train]),basis.targets(stats[test]);target_scaler=StandardScaler().fit(ta)
    for kind,(tx,vx) in [('Shared',(sa,sb)),('Adjusted shared',(ra,rb))]:
        sx=StandardScaler().fit(tx);linear=Ridge(alpha=10).fit(sx.transform(tx),target_scaler.transform(ta))
        predictions['stats_linear__'+kind]=target_scaler.inverse_transform(linear.predict(sx.transform(vx)))
        tree=ExtraTreesRegressor(n_estimators=64,max_depth=12,min_samples_leaf=20,max_features=1.,n_jobs=1,random_state=42)
        tree.fit(tx,target_scaler.transform(ta));predictions['stats_tree__'+kind]=target_scaler.inverse_transform(tree.predict(vx))
        joblib.dump(dict(scaler=sx,target_scaler=target_scaler,linear=linear,tree=tree),folder/(kind.replace(' ','_')+'_stat_probes.joblib'),compress=3)
    np.savez(folder/'predictions.npz',**predictions)
    if fold==0:
        # Fixed mapping fitted outside these animals; classify known recording identities only.
        identity={};split=StratifiedKFold(3,shuffle=True,random_state=42);labels=animals[test]
        for kind in ('Shared','Adjusted shared','Statistics','Statistics + adjusted'):
            x=features[kind][1];pred=np.full(len(x),'',dtype=labels.dtype)
            for tr,te in split.split(x,labels):pred[te]=fit_logreg(x[tr],labels[tr],np.unique(labels)).predict(x[te])
            identity[kind]=pred
        np.savez(folder/'identity_predictions.npz',truth=labels,**identity)
    write_json(folder/'audit.json',audit);print(f'FOLD {fold} complete',flush=True)
    return audit

def render(stage,result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'svg.fonttype':'none'})
    shown=['Shared','Adjusted shared','Statistics','Statistics + adjusted'];colors=['#2878B5','#009E73','#999999','#CC79A7']
    fig,axes=plt.subplots(1,3,figsize=(14,5.4))
    for ax,target,title in zip(axes[:2],['region','celltype'],['Brain region · 26 classes','Cell type · Pvalb / SST / VIP']):
        metrics={r['representation']:r for r in result[target]}
        for i,(name,c) in enumerate(zip(shown,colors)):
            r=metrics[name];v=100*r['macro_f1'];lo=100*r['macro_f1_low'];hi=100*r['macro_f1_high']
            ax.bar(i,v,color=c,width=.65);ax.vlines(i,lo,hi,color='#333333');ax.hlines([lo,hi],i-.08,i+.08,color='#333333');ax.text(i,hi+1.4,f'{v:.1f}',ha='center',fontsize=9)
        ax.set_xticks(range(4),['Shared','Adjusted\nshared','Spike\nstatistics','Statistics +\nadjusted']);ax.set(title=title,ylabel='Macro F1 (%)',ylim=(0,80))
    ax=axes[2];r=result['variance'];val=100*r['residual_variance_fraction'];lo=100*r['residual_variance_fraction_ci_low'];hi=100*r['residual_variance_fraction_ci_high']
    ax.bar(0,val,width=.55,color='#009E73');ax.vlines(0,lo,hi,color='#333333');ax.hlines([lo,hi],-.07,.07,color='#333333');ax.text(0,hi+2,f'{val:.1f}%',ha='center',fontweight='bold')
    ax.set(xticks=[0],xticklabels=['After spike-statistic adjustment'],ylabel='Shared variance remaining (%)',title='Shared structure remaining',ylim=(0,max(105,hi+10)),xlim=(-.8,.8))
    for ax in axes:ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('Shared VB-only / IBL-only / joint 10.5M structure · VC · E10',fontsize=15,fontweight='bold')
    fig.text(.5,.025,'Five animal-held-out folds · logistic regression · 95% animal-bootstrap intervals, conditional on fitted models\n'
        'Adjustment: 16 measured spike statistics, splines + pairwise interactions. Shared variance measured after mapping to joint coordinates.\n'
        'Joint pretrained on VC; VB-only and IBL-only did not. Adjusted does not imply statistical independence.',ha='center',fontsize=8.7)
    fig.tight_layout(rect=(0,.16,1,.93))
    for ext in ('png','pdf','svg'):fig.savefig(stage/f'shared_beyond_spiking.{ext}',dpi=190,facecolor='white')
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,5.2),gridspec_kw={'width_ratios':[1.65,1]})
    names=result['statistic_names'];lookup={(r['representation'],r['probe'],r['statistic']):r['r2'] for r in result['statistic_decoding']}
    matrix=np.array([[lookup[(kind,probe,n)] for n in names] for kind in ['Shared','Adjusted shared'] for probe in ['linear','tree']])
    im=axes[0].imshow(matrix,vmin=0,vmax=1,cmap='Blues',aspect='auto');axes[0].set_yticks(range(4),['Shared · linear','Shared · nonlinear','Adjusted · linear','Adjusted · nonlinear'])
    axes[0].set_xticks(range(len(names)),['Rate','Mean ISI','Median ISI','ISI CV','CV2','LV','Burst','Refractory','Fano','Silence','Lag-1','Pop. rate','Pop. SD','Pop. coupling','Probe rate','Probe coupling'],rotation=65,ha='right',fontsize=8)
    axes[0].set_title('Can measured spike statistics still be decoded?');fig.colorbar(im,ax=axes[0],label='Held-out R² (negative values shown as 0)',shrink=.7)
    ax=axes[1]
    for i,(name,c) in enumerate(zip(shown,colors)):
        r=next(r for r in result['identity'] if r['representation']==name);v=100*r['balanced_accuracy'];lo=100*r['balanced_accuracy_low'];hi=100*r['balanced_accuracy_high']
        ax.bar(i,v,color=c);ax.vlines(i,lo,hi,color='#333333');ax.text(i,hi+2,f'{v:.1f}',ha='center',fontsize=9)
    ax.axhline(100/result['identity_classes'],color='#666666',ls='--',lw=1);ax.set_xticks(range(4),['Shared','Adjusted\nshared','Spike\nstatistics','Statistics +\nadjusted']);ax.set(ylabel='Balanced accuracy (%)',ylim=(0,106),title='Known animal / session identity')
    ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Checks on the adjusted shared structure',fontweight='bold',fontsize=15)
    fig.text(.5,.025,'Spike-statistic probes hold out animals. Nonlinear probe: extra-trees regression.\nIdentity uses neuron splits within 12 known animals, with a shared map fitted on different animals. Animal and session coincide.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.14,1,.92))
    for ext in ('png','pdf','svg'):fig.savefig(stage/f'shared_spiking_diagnostics.{ext}',dpi=190,facecolor='white')
    plt.close(fig)

def run(args):
    start=time.monotonic();project=args.project;work=args.work;work.mkdir(parents=True,exist_ok=True)
    store=ArtifactStore(project/'artifacts');parent=store.path('analyses',PARENT)
    with (parent/'cohort.csv').open() as f:rows=list(csv.DictReader(f))
    cache=work/'cache';cache.mkdir(exist_ok=True);old=resolve_path(project/'artifacts/analysis_runs/vc-three-view-shared-e10-20261205/cache', root=store.root)
    provenance=json.loads((parent/'provenance.json').read_text());selected=[0,2,3]
    for i,j in enumerate(selected):shutil.copyfile(old/f'{j}.npy',cache/f'{i}.npy')
    data=dict(np.load(resolve_path(project/'artifacts/analysis_runs/vc-residual-characterization-e10-20261205/cache/probe_metadata.npz', root=store.root)))
    labels=project/'artifacts/.working/cache/allen_vc_cell_types/allen_vc_2019.csv';source=json.loads(labels.with_name('source.json').read_text());assert file_digest(labels)==source['sha256']
    typed=[dict(r,firing_rate_hz=float(r['firing_rate_hz'])) for r in rows];annotated=add_coding_labels(typed,labels)
    with labels.open() as f:lookup={(r['session_id'],r['unit_id']):r for r in csv.DictReader(f)}
    ids=select_cells(annotated,lookup,np.array(['Pvalb','Sst','Vip']));mask=np.zeros(len(rows),bool);mask[ids]=True
    data['celltype']=np.array([r['cell_type'] for r in annotated]);data['cell_supported']=mask;data['region']=data['regions']
    np.savez(work/'metadata.npz',**data)
    stats=np.load(work/'statistics/statistics.npz');np.testing.assert_array_equal(stats['uids'],[r['unit_uid'] for r in rows])
    np.testing.assert_allclose(stats['values'][:,0],[float(r['firing_rate_hz']) for r in rows],atol=1e-12)
    recipe=dict(operation='vb_ibl_joint_shared_beyond_spiking_v1',models=[provenance[j]['collection_id'] for j in selected],
        dataset='VC',epoch=10,parent_cohort=PARENT,statistics_sha256=file_digest(work/'statistics/statistics.npz'),
        shared='Three-view regularized SUMCOR, common leading prefix min inner-validation pair correlation >=0.9; thresholds .8/.95 rank sensitivity.',
        adjustment='AFTER fitting raw shared axes: regress concatenated three-view canonical scores on log1p nonnegative statistics, signed correlations, training-median imputation, training .5/99.5 percentiles clipping, five-knot cubic splines and all pairwise interactions; standardized design; ridge alpha=.001*n_train. Average adjusted view scores.',
        probes='Scaled balanced logistic regression C=1; independent linear ridge alpha10 and extra-trees nuisance probes; all fitting restricted to outer training animals. No labels tune shared axes or adjustment.',
        uncertainty='2000 paired animal bootstraps; cell-type bootstrap stratified by type; known identity bootstrap neurons within each class. Conditional on fits.',
        limitations=['Shared space is an operational linear agreement, not an information-theoretic intersection.','Adjusted structure can retain nonlinear dependence on statistics.','Spike statistics themselves can carry biology.','Only joint encoder pretrained on VC.','VC-only cohort: dataset identity not testable; animal and session coincide.','No refit of shared axes after nuisance adjustment; report residual three-view agreement.'],
        runner_sha256=file_digest(__file__),extractor_sha256=file_digest(project/'scripts/extract_vc_spike_statistics.py'))
    with store.build('analyses',recipe,'Shared VB/IBL/joint structure beyond spiking',[dict(kind='collections',id=c) for c in recipe['models']]) as (stage,aid):
        if stage is not None:
            shutil.copyfile(__file__,stage/'runner.py');shutil.copyfile(project/'scripts/extract_vc_spike_statistics.py',stage/'extractor.py')
            shutil.copyfile(parent/'cohort.csv',stage/'cohort.csv');shutil.copytree(work/'statistics',stage/'statistics');shutil.copyfile(work/'metadata.npz',stage/'metadata.npz')
            with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn')) as p:audits=list(p.map(fold_task,[(str(work),str(stage),f) for f in range(5)]))
            result=dict(neurons=len(rows),animals=len(set(data['animals'])),cell_neurons=int(mask.sum()),cell_animals=len(set(data['animals'][mask])),ranks=[a['rank'] for a in audits],folds=audits)
            for target,supported in [('region',data['region_supported']),('celltype',mask)]:
                pred={k:np.full(len(rows),'',dtype=data[target].dtype) for k in KINDS}
                for f in range(5):
                    p=np.load(stage/f'fold_{f}/predictions.npz');idx=p[target+'_indices']
                    for k in KINDS:pred[k][idx]=p[target+'__'+k]
                assert all(np.all(v[supported]!='') for v in pred.values())
                records,differences=paired_classification(data[target][supported],{k:v[supported] for k,v in pred.items()},data['animals'][supported],target=='celltype')
                result[target]=records;result[target+'_differences']=differences;write_csv(stage/(target+'_metrics.csv'),records);write_csv(stage/(target+'_paired_differences.csv'),differences)
                np.savez(stage/(target+'_predictions.npz'),truth=data[target][supported],animals=data['animals'][supported],**{k:v[supported] for k,v in pred.items()})
            shared=np.empty((len(rows),256));remaining=np.empty_like(shared);stat_records=[];transformed=transform_stats(stats['values'])
            for f in range(5):
                saved=np.load(stage/f'fold_{f}/representations.npz');test=data['folds']==f;shared[test]=saved['shared_joint'];remaining[test]=saved['adjusted_joint']
            result['variance']={**variance_metrics(shared,remaining),**bootstrap_metrics(shared,remaining,data['animals'])}
            np.save(stage/'shared_joint_oof.npy',shared);np.save(stage/'adjusted_shared_joint_oof.npy',remaining)
            for k in ('Shared','Adjusted shared'):
                for probe in ('linear','tree'):
                    pred=np.empty_like(transformed)
                    for f in range(5):pred[data['folds']==f]=np.load(stage/f'fold_{f}/predictions.npz')['stats_'+probe+'__'+k]
                    for j,name in enumerate(stats['names']):
                        valid=np.isfinite(transformed[:,j]);stat_records.append(dict(representation=k,probe=probe,statistic=str(name),r2=float(r2_score(transformed[valid,j],pred[valid,j])),neurons=int(valid.sum())))
            result['statistic_decoding']=stat_records;result['statistic_names']=stats['names'].tolist();write_csv(stage/'statistic_decoding.csv',stat_records)
            ident=np.load(stage/'fold_0/identity_predictions.npz');result['identity_classes']=len(set(ident['truth']))
            result['identity']=[dict(representation=k,**bootstrap_known_identity(ident['truth'],ident[k])) for k in ('Shared','Adjusted shared','Statistics','Statistics + adjusted')];write_csv(stage/'identity_metrics.csv',result['identity'])
            write_json(stage/'results.json',result);render(stage,result)
    verified=store.read('analyses',aid,verify=True);shutil.copytree(store.path('analyses',aid),args.export,dirs_exist_ok=True)
    done=dict(state='completed',analysis_id=aid,path=str(store.path('analyses',aid)),export=str(args.export),files_verified=len(verified['files']),elapsed_seconds=time.monotonic()-start)
    write_json(work/'completed.json',done);print(json.dumps(done),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('project','work','export'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--workers',type=int,default=5);a=p.parse_args()
    if not os.environ.get('SLURM_STEP_ID'):p.error('Compute step required')
    run(a)
