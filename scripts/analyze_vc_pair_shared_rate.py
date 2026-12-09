"""VB/IBL E10 VC cloud sharing, shared PCA, and one-direction-at-a-time rate removal."""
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
import numpy as np
from scipy import linalg
from scripts.analyze_shared_complementary_residuals import cca_fit, cca_scores, rank_validation, choose_rank, ols, correlations
from scripts.residualize_joint_vc_embeddings import ridge_path
from scripts.plot_rate_removal_summary import sequential_removal
from scripts.compare_vc_embedding_similarity import linear_cka, write_csv
from src.artifacts.store import ArtifactStore, file_digest, write_json

PARENT='a40d53f135fc8f99642d6bfa8de329fd7d188398f50ce3415a1797e373e912a7'
NAMES=('VB-only','IBL-only')
THRESHOLD=.9

def shared_components(model,x,y,k,maps=None):
    sx,sy=cca_scores(model,x,y,k)
    if maps is None:
        wx,bx=ols(sx,x);wy,by=ols(sy,y);maps=dict(wx=wx,bx=bx,wy=wy,by=by)
    shared=[sx@maps['wx']+maps['bx'],sy@maps['wy']+maps['by']]
    return shared,[x-shared[0],y-shared[1]],maps

def shared_pca(train,test):
    mean=train.mean(0);center=train-mean;cov=center.T@center/len(center)
    val,vec=linalg.eigh(cov);val=np.maximum(val[::-1],0);vec=vec[:,::-1]
    rank=int(np.sum(val>val[0]*1e-10));basis=vec[:,:rank]
    # Only an orthogonal change of coordinates: original feature-space geometry preserved.
    a=(train-mean)@basis;b=(test-mean)@basis
    np.testing.assert_allclose((a@basis.T)+mean,train,atol=1e-8,rtol=1e-8)
    np.testing.assert_allclose((b@basis.T)+mean,test,atol=1e-8,rtol=1e-8)
    return mean,basis,val,a,b

def rate_curve(train,test,target_train,target_test,basis,target_name):
    fitted=sequential_removal(train,target_train,threshold=.01)
    direction=fitted['directions'];count=len(direction);center=test-test.mean(0)
    total=float(np.sum(center**2));energy=np.sum((center@direction.T)**2,axis=0)
    retained=np.maximum(0,np.r_[total,total-np.cumsum(energy)])
    predicted=(test-fitted['mean'])@fitted['coefficients'].T+fitted['rate_mean']
    assert predicted.shape[1]==count+1 and retained.shape==(count+1,)
    assert np.all(np.diff(retained)<=1e-9*total)
    assert fitted['training_r2'][-1]<=.01+1e-10
    fitted['original_directions']=direction@basis.T
    fitted['original_coefficients']=fitted['coefficients']@basis.T
    np.testing.assert_allclose(fitted['original_directions']@fitted['original_directions'].T,np.eye(count),atol=1e-9)
    return fitted,predicted,retained

def fold_task(task):
    work,stage,fold=task;work=Path(work);stage=Path(stage);folder=stage/f'fold_{fold}';folder.mkdir()
    data=np.load(work/'metadata.npz');animals=data['animals'];folds=data['folds'];rates=data['rates'];train=folds!=fold;test=~train
    assert not set(animals[train])&set(animals[test])
    x,y=[np.load(work/f'{i}.npy').astype(float) for i in range(2)]
    curves=rank_validation(x[train],y[train],animals[train]);k=choose_rank(curves,THRESHOLD);model=cca_fit(x[train],y[train])
    if k==0:raise ValueError('No common axes')
    a,ra,maps=shared_components(model,x[train],y[train],k);b,rb,_=shared_components(model,x[test],y[test],k,maps)
    np.savez(folder/'common_map.npz',**model,**maps,rank=k,rank_validation=curves,train_indices=np.flatnonzero(train),test_indices=np.flatnonzero(test))
    sx,sy=cca_scores(model,x[test],y[test],k)
    result=dict(fold=fold,rank=k,rank_sensitivity={str(t):choose_rank(curves,t) for t in (.8,.9,.95)},
        heldout_shared_correlations=correlations(sx,sy).tolist(),train_animals=sorted(set(animals[train])),test_animals=sorted(set(animals[test])),models=[])
    output=dict(test_indices=np.flatnonzero(test))
    for i,(raw,sa,sb,remainder) in enumerate(zip([x[test],y[test]],a,b,rb)):
        mean,basis,spectrum,pa,pb=shared_pca(sa,sb);rank=basis.shape[1];assert rank==k
        raw_total=float(np.sum((raw-raw.mean(0))**2));shared_total=float(np.sum((sb-sb.mean(0))**2));remaining_total=float(np.sum((remainder-remainder.mean(0))**2))
        output[f'shared_{i}']=sb;output[f'remainder_{i}']=remainder
        heldout_pc_energy=np.sum((pb-pb.mean(0))**2,axis=0)
        np.savez(folder/f'pca_{i}.npz',mean=mean,basis=basis,spectrum=spectrum,heldout_pc_energy=heldout_pc_energy)
        rec=dict(model=NAMES[i],raw_total=raw_total,shared_total=shared_total,remainder_total=remaining_total,
            cross_term=float(2*np.sum((sb-sb.mean(0))*(remainder-remainder.mean(0)))),shared_dimension=rank,
            train_effective_rank=float(spectrum.sum()**2/(spectrum@spectrum)),
            pcs50=int(np.searchsorted(np.cumsum(heldout_pc_energy)/shared_total,.5)+1),
            pcs90=int(np.searchsorted(np.cumsum(heldout_pc_energy)/shared_total,.9)+1),
            pcs95=int(np.searchsorted(np.cumsum(heldout_pc_energy)/shared_total,.95)+1),rate={})
        np.testing.assert_allclose(shared_total+remaining_total+rec['cross_term'],raw_total,rtol=1e-10)
        for target_name,target in [('raw_hz',rates),('log1p_hz',np.log1p(rates))]:
            fitted,predicted,retained=rate_curve(pa,pb,target[train],target[test],basis,target_name)
            np.savez(folder/f'rate_{i}_{target_name}.npz',**fitted,predictions=predicted,retained_variance_sum=retained,pca_mean=mean,pca_basis=basis)
            rec['rate'][target_name]=dict(directions_removed=len(fitted['directions']),training_r2_before=float(fitted['training_r2'][0]),training_r2_after=float(fitted['training_r2'][-1]),variance_retained=float(retained[-1]/retained[0]))
        # Full-view prediction is a separate similarity measure, not the common-subspace definition.
        source=[y,x][i];target=[x,y][i]
        _,w,bias=next(ridge_path(source[train],target[train],alphas=(.01,)))
        output[f'full_prediction_{i}']=source[test]@w+bias
        np.savez(folder/f'full_map_{i}.npz',w=w,bias=bias)
        result['models'].append(rec)
    np.savez_compressed(folder/'components.npz',**output);write_json(folder/'audit.json',result)
    print(f'FOLD {fold}: shared rank={k}, rate directions='+str([r['rate']['raw_hz']['directions_removed'] for r in result['models']]),flush=True)
    return result

def bootstrap_ratio(numerators,denominators,animals,repeats=2000):
    unique,g=np.unique(animals,return_inverse=True);n=np.bincount(g,weights=numerators);d=np.bincount(g,weights=denominators)
    weights=np.random.default_rng(42).multinomial(len(unique),np.ones(len(unique))/len(unique),repeats)
    v=weights@n/(weights@d);return dict(value=float(n.sum()/d.sum()),low=float(np.quantile(v,.025)),high=float(np.quantile(v,.975)))

def summarize(stage,work,audits):
    data=np.load(work/'metadata.npz');animals=data['animals'];folds=data['folds'];rates=data['rates'];arrays=[np.load(work/f'{i}.npy').astype(float) for i in range(2)]
    result=dict(neurons=len(rates),animals=len(set(animals)),raw_cka=linear_cka(*arrays),ranks=[a['rank'] for a in audits],models=[],folds=audits)
    curves=[];pca_records=[]
    for i,name in enumerate(NAMES):
        raw_energy=np.empty(len(rates));remain_energy=np.empty(len(rates));shared_energy=np.empty(len(rates));prediction_error=np.empty(len(rates));fold_shared=[];pc_energies=[];centers=[]
        for f in range(5):
            test=folds==f;v=arrays[i][test];c=np.load(stage/f'fold_{f}/components.npz');s=c[f'shared_{i}'];r=c[f'remainder_{i}']
            raw_energy[test]=np.sum((v-v.mean(0))**2,axis=1);remain_energy[test]=np.sum((r-r.mean(0))**2,axis=1);shared_energy[test]=np.sum((s-s.mean(0))**2,axis=1)
            prediction_error[test]=np.sum((v-c[f'full_prediction_{i}'])**2,axis=1)
            pc_energies.append(np.load(stage/f'fold_{f}/pca_{i}.npz')['heldout_pc_energy']);fold_shared.append(shared_energy[test].sum())
            centers.append(s-s.mean(0))
        ratio=bootstrap_ratio(remain_energy,raw_energy,animals);error=bootstrap_ratio(prediction_error,raw_energy,animals)
        rec=dict(model=name,remainder_fraction=ratio,shared_variance_fraction=float(shared_energy.sum()/raw_energy.sum()),
            full_cross_prediction_r2=dict(value=1-error['value'],low=1-error['high'],high=1-error['low']),
            effective_rank_mean=float(np.mean([a['models'][i]['train_effective_rank'] for a in audits])),rate={})
        cumulative=[]
        for k in range(max(map(len,pc_energies))+1):
            fraction=float(sum(e[:k].sum() for e in pc_energies)/sum(fold_shared));cumulative.append(fraction)
            pca_records.append(dict(model=name,pc_count=k,shared_variance_captured=fraction))
        for label,threshold in [('pcs50',.5),('pcs90',.9),('pcs95',.95)]:rec[label]=int(np.searchsorted(cumulative,threshold))
        for target_name,target in [('raw_hz',rates),('log1p_hz',np.log1p(rates))]:
            saved=[np.load(stage/f'fold_{f}/rate_{i}_{target_name}.npz') for f in range(5)];counts=[len(s['directions']) for s in saved]
            denom=float(np.sum((target-target.mean())**2));pred=np.empty(len(rates));series=[]
            for step in range(max(counts)+1):
                retained=np.empty(len(rates))
                for f,s in enumerate(saved):
                    test=folds==f;j=min(step,counts[f]);pred[test]=s['predictions'][:,j]
                    center=centers[f]
                    energy=np.sum((center@s['original_directions'][:j].T)**2,axis=1)
                    retained[test]=np.maximum(shared_energy[test]-energy,0)
                ci=bootstrap_ratio(retained,shared_energy,animals);score=1-float(np.sum((target-pred)**2))/denom
                row=dict(model=name,target=target_name,directions_budget=step,remaining_shared_variance=ci['value'],low=ci['low'],high=ci['high'],heldout_rate_r2=score,
                    actual_directions_mean=float(np.mean(np.minimum(step,counts))),random_expected_fraction=float(sum(total*(1-min(step,k)/k) for total,k in zip(fold_shared,result['ranks']))/sum(fold_shared)))
                series.append(row);curves.append(row)
            rec['rate'][target_name]=dict(directions_min=min(counts),directions_max=max(counts),initial_r2=series[0]['heldout_rate_r2'],final_r2=series[-1]['heldout_rate_r2'],final_retained=series[-1]['remaining_shared_variance'],low=series[-1]['low'],high=series[-1]['high'])
        result['models'].append(rec)
    write_csv(stage/'rate_removal_curves.csv',curves);write_csv(stage/'shared_pca_curves.csv',pca_records)
    write_json(stage/'results.json',result);return result,curves,pca_records

def render(stage,result,curves,pca):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    plt.rcParams.update({'font.size':10.5,'pdf.fonttype':42,'svg.fonttype':'none'})
    colors=['#2459A6','#11867C'];fig,axes=plt.subplots(2,2,figsize=(12,9))
    ax=axes[0,0];values=[result['raw_cka']]+[r['full_cross_prediction_r2']['value'] for r in result['models']]
    ax.bar(range(3),values,color=['#777777',*colors],width=.6)
    for j,v in enumerate(values):ax.text(j,v+.025,f'{v:.3f}',ha='center',fontweight='bold')
    ax.set(xticks=range(3),xticklabels=['Linear CKA','IBL → VB\nheld-out R²','VB → IBL\nheld-out R²'],ylim=(0,1.09),ylabel='Similarity / predictability',title='A   Original VC embedding clouds')
    ax=axes[0,1]
    for j,(r,c) in enumerate(zip(result['models'],colors)):
        m=r['remainder_fraction'];v=100*m['value'];lo=100*m['low'];hi=100*m['high'];ax.bar(j,v,color=c,width=.6);ax.vlines(j,lo,hi,color='#333333');ax.hlines([lo,hi],j-.07,j+.07,color='#333333');ax.text(j,hi+2,f'{v:.1f}%',ha='center',fontweight='bold')
    ax.set(xticks=range(2),xticklabels=NAMES,ylim=(0,100),ylabel='Original variance remaining (%)',title='B   Remainder after common structure removal')
    ax=axes[1,0]
    for name,c,r in zip(NAMES,colors,result['models']):
        records=[p for p in pca if p['model']==name];ax.plot([p['pc_count'] for p in records],[100*p['shared_variance_captured'] for p in records],color=c,label=f'{name}: {r["pcs90"]} PCs for 90%',lw=2)
    ax.axhline(90,color='#999999',ls=':',lw=1);ax.set(xlabel='Number of PCs',ylabel='Shared variance captured (%)',ylim=(0,103),title='C   PCA of shared (“non-unique”) structure');ax.legend(fontsize=9,frameon=False);ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax=axes[1,1];primary=[v for v in curves if v['target']=='raw_hz']
    for name,c in zip(NAMES,colors):
        r=[v for v in primary if v['model']==name];step=np.array([v['directions_budget'] for v in r]);val=np.array([v['remaining_shared_variance'] for v in r])*100
        ax.plot(step,val,color=c,marker='o',ms=3,lw=2,label=name);ax.fill_between(step,[100*v['low'] for v in r],[100*v['high'] for v in r],color=c,alpha=.12)
    longest=max(([v for v in primary if v['model']==name] for name in NAMES),key=len)
    ax.plot([v['directions_budget'] for v in longest],[100*v['random_expected_fraction'] for v in longest],color='#888888',ls='--',lw=1,label='Random directions (expected)')
    ax.set(xlabel='Single rate directions removed (iteration)',ylabel='Shared variance remaining (%)',ylim=(0,103),title='D   Iterative rate removal from shared structure');ax.xaxis.set_major_locator(MaxNLocator(integer=True));ax.legend(fontsize=9,frameon=False)
    for ax in axes.flat:ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
    fig.suptitle('VB-only vs IBL-only · VC neurons · E10 · 10.5M encoders',fontsize=16,fontweight='bold')
    fig.text(.5,.018,'Shared = paired canonical directions with training-animal validation correlation ≥0.90; expressed separately in each encoder’s coordinates.\n'
        'Five animal-held-out folds. Rate removal refits an OLS raw-Hz decoder and removes one orthogonal direction per step.\n'
        'Each fold stops at training rate R² ≤0.01; stopped folds remain unchanged. Shading/error bars: conditional 95% animal-bootstrap intervals.',ha='center',fontsize=8.5)
    fig.tight_layout(rect=(0,.10,1,.95));fig.subplots_adjust(hspace=.4)
    for ext in ('png','pdf','svg'):fig.savefig(stage/f'pair_shared_structure.{ext}',dpi=190,facecolor='white')
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.7))
    for name,c in zip(NAMES,colors):
        for target,ls in [('raw_hz','-'),('log1p_hz','--')]:
            r=[v for v in curves if v['model']==name and v['target']==target];steps=[v['directions_budget'] for v in r]
            axes[0].plot(steps,[v['heldout_rate_r2'] for v in r],color=c,ls=ls,lw=2,label=name+(' · Hz' if target=='raw_hz' else ' · log(1+Hz)'))
            axes[1].plot(steps,[100*v['remaining_shared_variance'] for v in r],color=c,ls=ls,lw=2)
    axes[0].axhline(0,color='#999999',lw=1);axes[0].set(ylabel='Held-out rate R²',title='Rate still decodable after each removal');axes[0].legend(fontsize=9,frameon=False)
    axes[1].set(ylabel='Shared variance remaining (%)',ylim=(0,103),title='Sensitivity to the rate target')
    for ax in axes:ax.set_xlabel('Single rate directions removed (iteration)');ax.xaxis.set_major_locator(MaxNLocator(integer=True));ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15)
    fig.suptitle('Sequential rate removal · shared VB-only / IBL-only VC structure',fontsize=14,fontweight='bold')
    fig.text(.5,.015,'All directions learned on training animals. Removing a rate-decoder direction also removes any other signal along it.\nLow linear rate R² does not establish nonlinear firing-rate independence.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.10,1,.93))
    for ext in ('png','pdf','svg'):fig.savefig(stage/f'pair_shared_rate_checks.{ext}',dpi=190,facecolor='white')
    plt.close(fig)

def run(args):
    start=time.monotonic();store=ArtifactStore(args.project/'artifacts');parent=store.path('analyses',PARENT);args.work.mkdir(parents=True,exist_ok=True)
    manifest=store.read('analyses',PARENT,verify=False);sources=manifest['recipe']['models'][:2]
    old=resolve_path(args.project/'artifacts/analysis_runs/vc-vb-ibl-joint-shared-stats-e10-20261205', root=store.root)
    for i in range(2):shutil.copyfile(old/'cache'/f'{i}.npy',args.work/f'{i}.npy')
    with (parent/'cohort.csv').open() as f:rows=list(csv.DictReader(f))
    data=dict(animals=np.array([r['subject_uid'] for r in rows]),folds=np.array([int(r['outer_fold']) for r in rows]),rates=np.array([float(r['firing_rate_hz']) for r in rows]),uids=np.array([r['unit_uid'] for r in rows]))
    np.savez(args.work/'metadata.npz',**data)
    recipe=dict(operation='vc_vb_ibl_common_pca_rate_v1',models=sources,epoch=10,neurons='Positive-rate matched VC neurons; no joint or VC-only input',
        terminology='User non-unique = common/shared, not the remainder',shared='Regularized two-view CCA (.001 relative covariance ridge), leading prefix with mean three-fold training-animal correlation >=.9. Each encoder reconstructed using its OWN paired canonical scores and train-only OLS; subtract to obtain remainder. Threshold .8/.95 rank sensitivity.',
        validation='Five outer animal folds, same matched VC cohort. Shared maps, PCA and rate removal fit on outer training animals only.',
        pca='Unscaled shared reconstructions in each original encoder geometry; eigenspectrum on training animals, captured variance on held-out animals. Numerical rank relative covariance tolerance1e-10.',
        rate='Primary raw Hz; log1p Hz sensitivity. Refit OLS in remaining orthogonal complement, project one decoder direction each iteration. Stop each fold on training R2<=.01. No test-based stopping.',
        uncertainty='2000 animal bootstrap conditional on models and fixed test-fold centers; variance sums pooled within held-out folds.',
        caveats=['Variance is not an information-theoretic quantity.','Common definition depends on the correlation threshold.','Removing decoder directions can discard other biological information.','Linear rate removal does not guarantee nonlinear independence.'],runner_sha256=file_digest(__file__))
    with store.build('analyses',recipe,'VB/IBL shared VC structure and sequential rate removal',[dict(kind='collections',id=s) for s in sources]) as (stage,aid):
        if stage is not None:
            shutil.copyfile(__file__,stage/'runner.py');shutil.copyfile(parent/'cohort.csv',stage/'cohort.csv');shutil.copyfile(args.work/'metadata.npz',stage/'metadata.npz')
            with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn')) as p:audits=list(p.map(fold_task,[(str(args.work),str(stage),f) for f in range(5)]))
            result,curves,pca=summarize(stage,args.work,audits);render(stage,result,curves,pca)
    verified=store.read('analyses',aid,verify=True);shutil.copytree(store.path('analyses',aid),args.export,dirs_exist_ok=True)
    done=dict(state='completed',analysis_id=aid,path=str(store.path('analyses',aid)),export=str(args.export),files_verified=len(verified['files']),elapsed_seconds=time.monotonic()-start)
    write_json(args.work/'completed.json',done);print(json.dumps(done),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('project','work','export'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--workers',type=int,default=5);a=p.parse_args()
    if not os.environ.get('SLURM_STEP_ID'):p.error('Compute step required')
    run(a)
