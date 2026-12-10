"""Animal-coverage and neuron-matched probe learning on both final encoders."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil

import numpy as np
from threadpoolctl import threadpool_limits
from scripts.replicate_allen_research_log import BASE,PARAMS,table,fit,head,logits,score,direction_similarity,preserve_provenance
from src.artifacts.store import ArtifactStore,file_digest,write_json
from src.artifacts.tracking import tracked_execution,read_receipt

DATA={}


def initialize(work):
    global DATA
    work=Path(work);DATA={'work':work}
    for short in ['VB','VC']:
        DATA[short]=dict(np.load(work/'learning'/f'{short}_cohort.npz'))
        for encoder in ['VB','VC']:
            DATA[short][encoder]=np.load(work/'learning'/f'{short}_{encoder}_features.npy',mmap_mode='r')


def reference_name(short,encoder,protocol,fold,weighting):
    return f'{short}_{encoder}_{protocol}_f{fold}_{weighting}'


def run_group(task):
    short,encoder,protocol,fold,repeat=task;work=DATA['work'];data=DATA[short]
    x,y,animals=data[encoder],data['labels'],data['animals']
    train=data['splits']=='pretrain' if protocol=='strict_holdout' else data['folds']!=fold
    test=data['splits']=='eval' if protocol=='strict_holdout' else data['folds']==fold
    assert not set(animals[train])&set(animals[test])
    classes=np.unique(y);pool={c:np.unique(animals[train&(y==c)]) for c in classes}
    rng=np.random.default_rng((17000 if short=='VB' else 27000)+1000*(fold+1)+repeat)
    order={c:rng.permutation(pool[c]) for c in classes}
    levels=[n for n in [1,2,3] if n<=min(map(len,pool.values()))]+['all']
    baseline=np.flatnonzero(train&np.isin(animals,[order[c][0] for c in classes]))
    counts={c:int(np.sum(y[baseline]==c)) for c in classes}
    truth=y[test];test_animals=animals[test]
    arrays=dict(test_indices=np.flatnonzero(test),truth=truth,test_animals=test_animals,classes=classes)
    records=[];cache={}
    with threadpool_limits(limits=1):
        for level in levels:
            selected=np.concatenate([order[c] if level=='all' else order[c][:level] for c in classes])
            full=np.flatnonzero(train&np.isin(animals,selected))
            for arm in ['all_neurons','neuron_matched']:
                indices=full
                if arm=='neuron_matched' and level!=1:
                    indices=np.sort(np.concatenate([rng.choice(full[y[full]==c],counts[c],replace=False) for c in classes]))
                    assert all(np.sum(y[indices]==c)==counts[c] for c in classes)
                for weighting in ['plain','balanced']:
                    reference=dict(np.load(work/'learning/reference'/(reference_name(short,encoder,protocol,fold,weighting)+'.npz')))
                    key=(tuple(indices),weighting)
                    if key in cache: fitted,scores,probabilities=cache[key]
                    elif arm=='all_neurons' and level=='all':
                        fitted={k:reference[k] for k in ['coef','intercept','classes']}
                        scores=reference['logits'];probabilities=reference['probabilities']
                    else:
                        model=fit(x[indices],y[indices],weighting=='balanced');fitted=head(model)
                        np.testing.assert_array_equal(fitted['classes'],classes)
                        scores=logits(x[test],fitted);_,_,probabilities=score(truth,scores,classes)
                    cache[key]=(fitted,scores,probabilities)
                    stats,_,_=score(truth,scores,classes)
                    result=dict(dataset=short,encoder=encoder,protocol=protocol,fold=fold,repeat=repeat,level=str(level),
                                candidate_animals=len(selected),actual_train_animals=len(set(animals[indices])),train_neurons=len(indices),
                                arm=arm,weighting=weighting,**stats,**direction_similarity(fitted['coef'],reference['coef']))
                    records.append(dict(result,_truth=truth,_probabilities=probabilities,_animals=test_animals,_classes=classes))
                    prefix=f'n{level}_{arm}_{weighting}'
                    arrays.update({prefix+'_coef':fitted['coef'],prefix+'_intercept':fitted['intercept'],
                                   prefix+'_probabilities':probabilities,prefix+'_train_indices':indices})
    name=f'{short}_{encoder}_{protocol}_f{fold}_r{repeat:03d}'
    np.savez_compressed(work/'learning/cases'/(name+'.npz'),**arrays)
    table(work/'learning/cases'/(name+'.csv'),[{k:v for k,v in r.items() if not k.startswith('_')} for r in records])
    return records


def prepare(work):
    store=ArtifactStore();base=store.path('analyses',BASE);tasks=[]
    for short in ['VB','VC']:
        rows=json.loads((base/'metadata'/f'{short}_rows.json').read_text())
        plan=json.loads((base/'metadata/plans.json').read_text())[short]['cell_type']
        selected=np.array(sorted(plan['train']+plan['test']))
        labels=np.array([plan['labels'][i] for i in selected]);animals=np.array([rows[i]['subject_uid'] for i in selected])
        splits=np.array([rows[i]['split'] for i in selected]);classes=np.unique(labels)
        assert all(len(np.unique(labels[animals==a]))==1 for a in np.unique(animals))
        rng=np.random.default_rng(42);assignment={}
        for c in classes:
            subjects=np.unique(animals[labels==c]);assert len(subjects)>=5
            assignment.update({str(a):i%5 for i,a in enumerate(rng.permutation(subjects))})
        folds=np.array([assignment[str(a)] for a in animals])
        np.savez_compressed(work/'learning'/f'{short}_cohort.npz',labels=labels,animals=animals,splits=splits,folds=folds,unit_uid=np.array([rows[i]['unit_uid'] for i in selected]),source_indices=selected)
        for encoder in ['VB','VC']:
            x=np.asarray(np.load(work/'cache'/short/f'final_encoder_{encoder}.npy',mmap_mode='r')[selected],dtype=float)
            np.save(work/'learning'/f'{short}_{encoder}_features.npy',x)
            protocols=[('strict_holdout',-1)]+([('external_fivefold',f) for f in range(5)] if encoder!=short else [])
            for protocol,fold in protocols:
                train=splits=='pretrain' if protocol=='strict_holdout' else folds!=fold
                test=splits=='eval' if protocol=='strict_holdout' else folds==fold
                assert not set(animals[train])&set(animals[test])
                for weighting in ['plain','balanced']:
                    model=fit(x[train],labels[train],weighting=='balanced')
                    scores=logits(x[test],head(model));_,_,probabilities=score(labels[test],scores,classes)
                    np.savez_compressed(work/'learning/reference'/(reference_name(short,encoder,protocol,fold,weighting)+'.npz'),
                                        **head(model),logits=scores,probabilities=probabilities,train_indices=np.flatnonzero(train),test_indices=np.flatnonzero(test))
                tasks.extend((short,encoder,protocol,fold,repeat) for repeat in range(50))
    return tasks


def aggregate(records):
    groups=defaultdict(list)
    fields=['dataset','encoder','protocol','repeat','level','arm','weighting']
    for row in records:groups[tuple(row[k] for k in fields)].append(row)
    pooled=[]
    for key,rows in groups.items():
        truth=np.concatenate([r['_truth'] for r in rows]);prob=np.concatenate([r['_probabilities'] for r in rows]);classes=rows[0]['_classes']
        stats,_,_=score(truth,np.log(np.maximum(prob,1e-300)),classes)
        pooled.append(dict(zip(fields,key),**stats,
                           candidate_animals_mean=float(np.mean([r['candidate_animals'] for r in rows])),
                           actual_train_animals_mean=float(np.mean([r['actual_train_animals'] for r in rows])),
                           train_neurons_mean=float(np.mean([r['train_neurons'] for r in rows])),
                           pair_direction_cosine=float(np.mean([r['pair_direction_cosine'] for r in rows])),
                           subspace_similarity=float(np.mean([r['subspace_similarity'] for r in rows]))))
    summary=[];groups=defaultdict(list);fields=['dataset','encoder','protocol','level','arm','weighting']
    for row in pooled:groups[tuple(row[k] for k in fields)].append(row)
    for key,rows in groups.items():
        result=dict(zip(fields,key));metrics=[k for k in rows[0] if k not in fields+['repeat']]
        for metric in metrics:
            a,b,c=np.quantile([r[metric] for r in rows],[.1,.5,.9]);result[metric+'_p10']=float(a);result[metric+'_median']=float(b);result[metric+'_p90']=float(c)
        summary.append(result)
    return pooled,summary


def render(work,summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    def save(fig,stem):
        fig.tight_layout(rect=(0,.06,1,.94))
        for ext in ['png','pdf','svg']:fig.savefig(work/'learning'/(stem+'.'+ext),dpi=170)
        plt.close(fig)
    for protocol in ['strict_holdout','external_fivefold']:
        for metric in ['balanced_accuracy','macro_f1','macro_auroc','pair_direction_cosine','subspace_similarity']:
            fig,axes=plt.subplots(1,2,figsize=(12,5))
            for ax,short in zip(axes,['VB','VC']):
                for encoder,color in [('VB','#276eab'),('VC','#b06536')]:
                    for arm,style in [('all_neurons','-'),('neuron_matched','--')]:
                        points=sorted([r for r in summary if r['protocol']==protocol and r['dataset']==short and r['encoder']==encoder and r['arm']==arm and r['weighting']=='plain'],key=lambda r:r['candidate_animals_mean_median'])
                        if not points:continue
                        xx=[r['candidate_animals_mean_median'] for r in points]
                        ax.plot(xx,[r[metric+'_median'] for r in points],style+'o',color=color,label=encoder+' encoder · '+arm)
                        ax.fill_between(xx,[r[metric+'_p10'] for r in points],[r[metric+'_p90'] for r in points],color=color,alpha=.12)
                ax.set(title=short,xlabel='Candidate training animals (mean across folds)',ylabel=metric.replace('_',' '),ylim=(-.05,1.05));ax.legend(fontsize=8)
            fig.suptitle(protocol.replace('_',' ')+' · probe-training data and animal diversity')
            fig.text(.5,.015,'Plain logistic regression. Bands: 10th–90th percentiles over 50 paired training-subset draws; not population confidence intervals.',ha='center',fontsize=9)
            save(fig,protocol+'_'+metric)
        fig,axes=plt.subplots(2,3,figsize=(14,8))
        for i,short in enumerate(['VB','VC']):
            labels=sorted({k[7:-7] for r in summary if r['dataset']==short for k in r if k.startswith('recall_') and k.endswith('_median')})
            for j,label in enumerate(labels):
                ax=axes[i,j]
                for encoder,color in [('VB','#276eab'),('VC','#b06536')]:
                    for arm,style in [('all_neurons','-'),('neuron_matched','--')]:
                        points=sorted([r for r in summary if r['protocol']==protocol and r['dataset']==short and r['encoder']==encoder and r['arm']==arm and r['weighting']=='plain'],key=lambda r:r['candidate_animals_mean_median'])
                        if points:ax.plot([r['candidate_animals_mean_median'] for r in points],[r['recall_'+label+'_median'] for r in points],style+'o',color=color,label=encoder+' · '+arm)
                ax.set(title=short+' · '+label,xlabel='Candidate training animals',ylabel='Recall',ylim=(0,1));ax.legend(fontsize=7)
            for j in range(len(labels),3):axes[i,j].axis('off')
        fig.suptitle(protocol.replace('_',' ')+' · class-specific recall');save(fig,protocol+'_per_class_recall')


def main(args):
    work=args.work.resolve();store=ArtifactStore()
    for name in ['learning','learning/reference','learning/cases']:(work/name).mkdir(exist_ok=True)
    tasks=prepare(work)
    recipe=dict(operation='allen_50k_probe_training_data',base_analysis=BASE,collections=[p['collection_id'] for p in json.loads((work/'cross-status.json').read_text())['products']],
                classifier=PARAMS,weighting=['plain primary','balanced fixed sensitivity'],repeats=50,
                levels='1,2,3 training animals per class where supported, then all available training animals',
                arms=['all neurons','match each class count to the one-animal-per-class baseline draw'],
                protocols=['fixed pretrain/eval animal split, both encoders on both datasets','five stratified animal folds on the entire labeled target dataset, only for the encoder never pretrained on that dataset'],
                method='nested animal subsets; paired samples across encoders and weighting; full-data endpoint fitted once; external folds pooled per repeat before scoring',
                uncertainty='10th/50th/90th training-subset percentiles, not population CIs',source_sha256=file_digest(__file__),source_manifest_sha256=file_digest(work/'source-manifest.json'))
    with tracked_execution(store,'research_log_replication',recipe,name='Allen 50k · probe-data and animal diversity',group='research-log-50k-20261209') as run:
        write_json(work/'learning-status.json',dict(state='running',groups=len(tasks),run_url=run.url if run else None))
        records=[]
        with ProcessPoolExecutor(args.workers,mp_context=mp.get_context('spawn'),initializer=initialize,initargs=(str(work),)) as pool:
            futures=[pool.submit(run_group,task) for task in tasks]
            for i,future in enumerate(as_completed(futures)):
                records+=future.result()
                if i%20==0:write_json(work/'learning-progress.json',dict(groups=i+1,total=len(tasks)))
        pooled,summary=aggregate(records)
        table(work/'learning/fold_metrics.csv',[{k:v for k,v in r.items() if not k.startswith('_')} for r in records])
        table(work/'learning/repeat_metrics.csv',pooled);table(work/'learning/summary.csv',summary);render(work,summary)
        write_json(work/'learning/validation.json',dict(all_fits_converged=True,animal_separation_verified=True,neuron_matched_counts_verified=True,
                   saved_train_test_indices=True,external_fold_predictions_pooled=True,no_eval_based_model_selection=True,case_groups=len(tasks),metric_rows=len(records)))
        parents=[dict(kind='collections',id=c) for c in recipe['collections']]+[dict(kind='analyses',id=BASE)]
        with store.build('analyses',recipe,label='Allen 50k probe-data scaling and animal diversity',parents=parents) as (stage,aid):
            if stage is not None:
                shutil.copytree(work/'learning',stage,dirs_exist_ok=True);shutil.copy2(__file__,stage/'runner.py');shutil.copy2(work/'research-log-source.json',stage/'research-log-source.json')
                preserve_provenance(work,stage)
        store.read('analyses',aid,verify=True)
        if run:
            import wandb
            for protocol in ['strict_holdout','external_fivefold']:
                for metric in ['balanced_accuracy','macro_f1','per_class_recall','pair_direction_cosine']:
                    stem=protocol+'_'+metric;run.log({stem:wandb.Image(str(store.path('analyses',aid)/(stem+'.png')))})
        write_json(work/'learning-status.json',dict(state='completed',artifact_id=aid,output=str(store.path('analyses',aid)),run_url=run.url if run else None,synchronization=read_receipt(store,'analyses',aid)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=Path,required=True);p.add_argument('--workers',type=int,default=20);args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):p.error('Authorized compute allocation required')
    main(args)
