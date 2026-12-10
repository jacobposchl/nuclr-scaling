"""Shared/residual, biological, spike-statistic and transfer probes for Allen 50k."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from threadpoolctl import threadpool_limits

from scripts.replicate_allen_research_log import BASE,PARAMS,table,fit,head,logits,score,preserve_provenance
from scripts.compare_e10_visual_regions import read_dataset
from scripts.compare_vc_embedding_similarity import linear_cka
from scripts.decode_allen_inductive_logistic import DATASETS,annotate
from scripts.analyze_shared_complementary_residuals import cca_fit,cca_scores,rank_validation,choose_rank,correlations
from scripts.analyze_vc_pair_shared_rate import shared_components,shared_pca
from scripts.analyze_vc_pair_features import spectrum
from scripts.plot_rate_removal_summary import sequential_removal
from scripts.residualize_joint_vc_embeddings import ridge_path
from src.artifacts.store import ArtifactStore,digest,file_digest,write_json
from src.artifacts.tracking import tracked_execution,read_receipt


def dataset_task(args):
    work,short=args;work=Path(work);store=ArtifactStore();base=store.path('analyses',BASE)
    folder=work/'shared'/short;folder.mkdir(parents=True,exist_ok=True)
    products=json.loads((work/'cross-status.json').read_text())['products']
    rows=json.loads((base/'metadata'/f'{short}_rows.json').read_text())
    reference=json.loads((base/'metadata/reference.json').read_text())[short]
    plans=json.loads((base/'metadata/plans.json').read_text())[short]
    matrices=[];provenance=[];precision=[]
    for encoder,product in zip(['VB','VC'],products):
        manifest=store.read('collections',product['collection_id'],verify=False)
        actual,x,pooling,payloads=read_dataset(store,dict(product,recipe=manifest['recipe']),DATASETS[short])
        actual=annotate(store,actual,short)
        assert dict(rows=digest(actual),pooling=digest(pooling))==reference
        matrices.append(x.astype(float));provenance.append(dict(encoder=encoder,collection_id=product['collection_id'],consumed_payloads=payloads))
        np.save(work/'cache'/short/f'final_encoder_{encoder}.npy',x)
        if short==encoder:
            old=np.load(work/'cache'/short/f'E{112 if short=="VB" else 214}_all.npy')
            precision.append(dict(dataset=short,encoder=encoder,relative_rmse=float(np.linalg.norm(x-old)/np.linalg.norm(old)),
                                  mean_unit_cosine=float(np.mean(np.sum(x*old,axis=1)/(np.linalg.norm(x,axis=1)*np.linalg.norm(old,axis=1))))))
    train=np.array([r['split']=='pretrain' and r['firing_rate_hz']>0 for r in rows])
    test=np.array([r['split']=='eval' and r['firing_rate_hz']>0 for r in rows])
    animals=np.array([r['subject_uid'] for r in rows]);assert not set(animals[train])&set(animals[test])
    x,y=matrices
    with threadpool_limits(limits=10):
        curves=rank_validation(x[train],y[train],animals[train]);rank=choose_rank(curves,.9)
        if rank==0: raise ValueError('No shared components pass the prespecified validation threshold')
        model=cca_fit(x[train],y[train]);_,_,maps=shared_components(model,x[train],y[train],rank)
        shared,residual,_=shared_components(model,x,y,rank,maps)
        for full,common,remainder in zip(matrices,shared,residual): np.testing.assert_allclose(common+remainder,full,atol=1e-10)
        np.savez_compressed(folder/'shared_maps.npz',**model,**maps,rank=rank,rank_validation=curves,train_indices=np.flatnonzero(train),test_indices=np.flatnonzero(test))
        sx,sy=cca_scores(model,x[test],y[test],rank)
        similarity=dict(dataset=short,shared_rank=rank,rank_sensitivity={str(t):choose_rank(curves,t) for t in [.8,.9,.95]},
                        linear_cka=float(linear_cka(x[test],y[test])),heldout_shared_correlations=correlations(sx,sy).tolist(),
                        train_animals=len(set(animals[train])),eval_animals=len(set(animals[test])))
        for source,target,name in [(x,y,'VB_to_VC'),(y,x,'VC_to_VB')]:
            _,w,b=next(ridge_path(source[train],target[train],alphas=(.001,)))
            prediction=source[test]@w+b
            similarity[name+'_embedding_r2']=float(1-np.sum((target[test]-prediction)**2)/np.sum((target[test]-target[test].mean(0))**2))
            np.savez_compressed(folder/f'{name}_map.npz',weights=w,intercept=b)
        statistics=dict(np.load(work/'statistics'/f'{short}.npz'))
        np.testing.assert_array_equal(statistics['unit_uid'],[r['unit_uid'] for r in rows])
        raw_stats=statistics['values'];targets=raw_stats.copy()
        positive=[j for j in range(16) if j not in [10,13,15]]
        assert np.nanmin(targets[:,positive])>=0
        targets[:,positive]=np.log1p(targets[:,positive])
        biological=[];continuous=[];dimensionality=[];pca_curves=[];rate_records=[]
        for i,encoder in enumerate(['VB','VC']):
            for part,values in [('original',matrices[i]),('shared',shared[i]),('residual',residual[i])]:
                prefix=encoder+'_'+part
                spectrum_values,basis,energy=spectrum(values[train],values[test])
                total=float(energy.sum());cumulative=np.cumsum(energy)/total
                raw_variance=np.sum((matrices[i][test]-matrices[i][test].mean(0))**2)
                dimensionality.append(dict(dataset=short,encoder=encoder,part=part,eval_variance_fraction=float(total/raw_variance),
                              train_participation_ratio=float(spectrum_values.sum()**2/(spectrum_values@spectrum_values)),
                              heldout_pcs90=int(np.searchsorted(cumulative,.9)+1)))
                pca_curves.extend(dict(dataset=short,encoder=encoder,part=part,pcs=j+1,heldout_variance_fraction=float(v)) for j,v in enumerate(cumulative))
                np.savez_compressed(folder/(prefix+'_pca.npz'),spectrum=spectrum_values,basis=basis,train_mean=values[train].mean(0),test_energy=energy)
                for task,plan in plans.items():
                    a,b=np.array(plan['train']),np.array(plan['test']);labels=np.array(plan['labels'],dtype=object)
                    fitted=fit(values[a],labels[a].astype(str));truth=labels[b].astype(str)
                    result,pred,prob=score(truth,logits(values[b],head(fitted)),fitted.classes_,animals[b])
                    biological.append(dict(dataset=short,encoder=encoder,part=part,task=task,train_neurons=len(a),eval_neurons=len(b),**result))
                    np.savez_compressed(folder/(prefix+'_'+task+'.npz'),**head(fitted),truth=truth,predictions=pred,probabilities=prob,indices=b,unit_uid=np.array([rows[k]['unit_uid'] for k in b]))
                for j,name in enumerate(statistics['names']):
                    a=train&np.isfinite(targets[:,j]);b=test&np.isfinite(targets[:,j])
                    fitted=Ridge(alpha=1.,solver='cholesky').fit(values[a],targets[a,j])
                    prediction=fitted.predict(values[b])
                    continuous.append(dict(dataset=short,encoder=encoder,part=part,feature=str(name),r2=float(r2_score(targets[b,j],prediction)),
                                           train_observed=int(a.sum()),eval_observed=int(b.sum()),target_transform='identity' if j in [10,13,15] else 'log1p'))
                    np.savez_compressed(folder/(prefix+'_stat_'+str(j)+'.npz'),coef=fitted.coef_,intercept=fitted.intercept_,indices=np.flatnonzero(b),truth=targets[b,j],predicted=prediction)
                if part=='shared':
                    mean,basis,_,a,b=shared_pca(values[train],values[test])
                    for target_name,rates in [('rate_hz',raw_stats[:,0]),('log1p_rate_hz',np.log1p(raw_stats[:,0]))]:
                        fitted=sequential_removal(a,rates[train],threshold=.01)
                        predicted=(b-fitted['mean'])@fitted['coefficients'].T+fitted['rate_mean']
                        centered=b-b.mean(0);total=np.sum(centered**2)
                        energy=np.sum((centered@fitted['directions'].T)**2,axis=0)
                        remaining=np.r_[total,total-np.cumsum(energy)]/total
                        for k in range(predicted.shape[1]):
                            rate_records.append(dict(dataset=short,encoder=encoder,target=target_name,removed_directions=k,
                                          training_r2=float(fitted['training_r2'][k]),eval_r2=float(r2_score(rates[test],predicted[:,k])),
                                          shared_eval_variance_retained=float(remaining[k])))
                        assert fitted['training_r2'][-1]<=.01+1e-10 and np.all(np.diff(remaining)<1e-9)
                        np.savez_compressed(folder/(prefix+'_'+target_name+'_removal.npz'),**fitted,pca_mean=mean,pca_basis=basis,predictions=predicted,truth=rates[test])
    table(folder/'biological_metrics.csv',biological);table(folder/'spike_statistics_metrics.csv',continuous)
    table(folder/'dimensionality.csv',dimensionality);table(folder/'pca_curves.csv',pca_curves);table(folder/'rate_removal.csv',rate_records)
    write_json(folder/'similarity.json',similarity);write_json(folder/'provenance.json',provenance);table(folder/'precision_control.csv',precision)
    write_json(folder/'validation.json',dict(neurons_labels_splits_windows_match=True,train_eval_animals_disjoint=True,
               shared_plus_residual_equals_original=True,rank_selection_training_animals_only=True,rate_stopping_training_only=True,
               matched_cpu_precision_for_both_encoders=True))
    print('SHARED_COMPLETE',short,rank,flush=True)
    return dict(biological=biological,continuous=continuous,dimensionality=dimensionality,pca=pca_curves,rate=rate_records,similarity=similarity,precision=precision)


def render(work,results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder=work/'shared';parts=['original','shared','residual'];colors=['#596675','#247c9c','#d07a35']
    def save(fig,stem):
        fig.tight_layout(rect=(0,.03,1,.94))
        for ext in ['png','pdf','svg']:fig.savefig(folder/(stem+'.'+ext),dpi=170)
        plt.close(fig)
    for metric in ['balanced_accuracy','macro_f1']:
        fig,axes=plt.subplots(2,2,figsize=(12,8))
        for i,result in enumerate(results):
            short=result['similarity']['dataset']
            for j,task in enumerate(['cell_type','visual_region']):
                ax=axes[i,j]
                for p,part in enumerate(parts):
                    rows=[next(r for r in result['biological'] if r['encoder']==e and r['part']==part and r['task']==task) for e in ['VB','VC']]
                    ax.bar(np.arange(2)+(p-1)*.25,[r[metric]*100 for r in rows],width=.25,color=colors[p],label=part)
                ax.set(xticks=[0,1],xticklabels=['VB encoder','VC encoder'],title=short+' · '+task,ylabel=metric.replace('_',' ')+' (%)',ylim=(0,100));ax.legend()
        fig.suptitle('Information in original, shared and residual representations');save(fig,'components_'+metric)
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for i,result in enumerate(results):
        for j,encoder in enumerate(['VB','VC']):
            ax=axes[i,j]
            for part,color in zip(parts,colors):
                rows=[r for r in result['pca'] if r['encoder']==encoder and r['part']==part]
                ax.plot([r['pcs'] for r in rows],[100*r['heldout_variance_fraction'] for r in rows],label=part,color=color)
            ax.axhline(90,ls=':',color='gray');ax.set(title=result['similarity']['dataset']+' · '+encoder+' encoder',xlabel='Training-fitted PCs',ylabel='Held-out variance captured (%)',ylim=(0,100));ax.legend()
    fig.suptitle('Within-component dimensionality');save(fig,'component_dimensionality')
    fig,axes=plt.subplots(2,2,figsize=(13,10))
    for i,result in enumerate(results):
        for j,encoder in enumerate(['VB','VC']):
            ax=axes[i,j];names=list(dict.fromkeys(r['feature'] for r in result['continuous']))
            grid=np.array([[next(r['r2'] for r in result['continuous'] if r['encoder']==encoder and r['part']==part and r['feature']==name) for part in parts] for name in names])
            im=ax.imshow(grid,vmin=-.2,vmax=1,cmap='viridis',aspect='auto');ax.set(xticks=range(3),xticklabels=parts,yticks=range(16),yticklabels=names,title=result['similarity']['dataset']+' · '+encoder+' encoder');fig.colorbar(im,ax=ax,label='Held-out R²')
    fig.suptitle('Readability of 16 spike and population statistics');save(fig,'spike_statistics')
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for i,result in enumerate(results):
        for encoder in ['VB','VC']:
            rows=[r for r in result['rate'] if r['encoder']==encoder and r['target']=='rate_hz']
            axes[i,0].plot([r['removed_directions'] for r in rows],[r['eval_r2'] for r in rows],'-o',label=encoder)
            axes[i,1].plot([r['removed_directions'] for r in rows],[100*r['shared_eval_variance_retained'] for r in rows],'-o',label=encoder)
        axes[i,0].set(title=result['similarity']['dataset']+' · firing rate',ylabel='Held-out R²',xlabel='Removed directions');axes[i,1].set(title='Shared variance retained',ylabel='Variance (%)',xlabel='Removed directions',ylim=(0,100))
        for ax in axes[i]:ax.legend()
    fig.suptitle('Sequential firing-rate direction removal from shared space');save(fig,'shared_rate_removal')


def main(args):
    work=args.work.resolve();store=ArtifactStore();(work/'shared').mkdir(exist_ok=True)
    products=json.loads((work/'cross-status.json').read_text())['products']
    recipe=dict(operation='allen_50k_shared_transfer',collections=[p['collection_id'] for p in products],
                base_analysis=BASE,cca=dict(ridge=.001,rank_threshold=.9,rank_validation='three training-animal folds'),
                split='fixed pretrain/eval; both representation maps and probes fitted on pretrain only',classifier=PARAMS,
                region_task='original VIS-prefixed labels, as requested in this session',spike_statistics='16 log-defined statistics over exact non-opto extraction windows; Ridge alpha=1; fit and score each target only where observed',
                rate_removal='raw Hz primary, log1p sensitivity; orthogonal OLS removal, stop training R2<=.01',
                adaptation='New VB-only and VC-only final encoders replace historical VB-only/IBL-only pair; each target has one in-domain and one out-of-domain encoder',
                source_sha256=file_digest(__file__),log_source_sha256=file_digest(work/'research-log-source.json'),source_manifest_sha256=file_digest(work/'source-manifest.json'))
    with tracked_execution(store,'research_log_replication',recipe,name='Allen 50k · shared/residual and transfer',group='research-log-50k-20261209') as run:
        write_json(work/'shared-status.json',dict(state='running',run_url=run.url if run else None))
        with ProcessPoolExecutor(2,mp_context=mp.get_context('spawn')) as pool: results=list(pool.map(dataset_task,[(str(work),s) for s in ['VB','VC']]))
        render(work,results)
        for name in ['biological','continuous','dimensionality','pca','rate','precision']: table(work/'shared'/(name+'.csv'),[row for r in results for row in r[name]])
        write_json(work/'shared'/'similarity.json',[r['similarity'] for r in results])
        parents=[dict(kind='collections',id=p['collection_id']) for p in products]+[dict(kind='analyses',id=BASE)]
        with store.build('analyses',recipe,label='Allen 50k shared/residual structure and information',parents=parents) as (stage,aid):
            if stage is not None:
                shutil.copytree(work/'shared',stage,dirs_exist_ok=True);shutil.copy2(__file__,stage/'runner.py')
                shutil.copytree(work/'statistics',stage/'statistics');shutil.copy2(work/'research-log-source.json',stage/'research-log-source.json')
                preserve_provenance(work,stage)
        store.read('analyses',aid,verify=True)
        if run:
            import wandb
            for stem in ['components_balanced_accuracy','components_macro_f1','component_dimensionality','spike_statistics','shared_rate_removal']:
                run.log({stem:wandb.Image(str(store.path('analyses',aid)/(stem+'.png')))})
        write_json(work/'shared-status.json',dict(state='completed',artifact_id=aid,output=str(store.path('analyses',aid)),run_url=run.url if run else None,synchronization=read_receipt(store,'analyses',aid)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=Path,required=True);args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):p.error('Authorized compute allocation required')
    main(args)
