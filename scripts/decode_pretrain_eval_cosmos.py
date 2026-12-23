"""Paper's ten broad anatomical classes on the existing inductive VB/IBL split."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import time
import warnings

import numpy as np

from scripts.decode_pretrain_eval_regions import (load_collection, make_plan, fit_decoder,
    score_decoder, write_csv, CONTROL, EPOCHS)
from scripts.plot_inductive_decoding import VARIANTS, draw
from src.artifacts.store import ArtifactStore, digest, file_digest, implementation_stamp, write_json

PARENT='fa86f77d727ae9375b21f3c793897cd79402e039917cb377b6190a0a2b937f5f'
CLASSES=('CB','CNU','CTXsp','HB','HPF','HY','Isocortex','MB','OLF','TH')


def fit_logreg(features,labels,classes,*,C=1.0):
    """Match src/utils/emb_evaluator/classifiers.py with balanced=True."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    if set(labels)!=set(classes) or len(classes)<2 or not np.isfinite(features).all():
        raise ValueError('Invalid training data')
    model=Pipeline([('scaler',StandardScaler()),('classifier',LogisticRegression(
        C=C,max_iter=1000,solver='newton-cg',class_weight='balanced'))])
    with warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning)
        model.fit(np.asarray(features,dtype=np.float64),labels)
    np.testing.assert_array_equal(model.classes_,classes)
    if np.max(model.named_steps['classifier'].n_iter_)>=1000:
        raise RuntimeError('Logistic regression reached iteration limit')
    return model


def cosmos_mapping(tree):
    """Map ORIGINAL Allen acronyms to the specified broad ancestors, not by prefix."""
    with Path(tree).open() as stream:
        rows=list(csv.DictReader(stream))
    ids={int(r['id']):r['acronym'] for r in rows if r['acronym'] in CLASSES}
    if set(ids.values())!=set(CLASSES):
        raise ValueError('Atlas is missing a paper region')
    mapping={}
    for row in rows:
        path=[int(v) for v in row['structure_id_path'].strip('/').split('/') if v]
        matches=[ids[v] for v in path if v in ids]
        if len(matches)>1:
            raise ValueError('Overlapping broad regions')
        mapping[row['acronym']]=matches[0] if matches else None
    return mapping


def paper_plan(rows,mapping):
    # The task fixes ten anatomical categories in advance. Do not keep the old
    # fine-region >=50-neuron/5-animal cutoffs after changing the taxonomy.
    plan=make_plan(rows,mapping,min_neurons=2,min_animals=1)
    plan['training']={k:v for k,v in plan['training'].items() if k in ('VB','IBL')}
    plan['coverage']=[r for r in plan['coverage'] if r['training_cohort'] in ('VB','IBL')]
    plan['eval_coverage']=[r for r in plan['eval_coverage'] if r['training_cohort']==r['eval_dataset']]
    if set(plan['training']['IBL']['classes'])!=set(CLASSES):
        raise ValueError('IBL training does not support all ten paper classes')
    return plan


def fit_pairs(x,rows,plan,entry,stage,decoder='lda'):
    records=[]
    from sklearn.metrics import f1_score
    for dataset in ('VB','IBL'):
        c=plan['training'][dataset]
        ids=np.array(c['indices'])
        y=np.array([plan['labels'][i] for i in ids])
        model=(fit_logreg if decoder=='logreg' else fit_decoder)(x[ids],y,c['classes'])
        folder=Path(stage)/entry['label']/dataset
        folder.mkdir(parents=True)
        if decoder=='logreg':
            scaler=model.named_steps['scaler']; head=model.named_steps['classifier']
            weights=head.coef_/scaler.scale_[None,:]
            bias=head.intercept_-weights@scaler.mean_
            np.savez_compressed(folder/'decoder.npz',classes=model.classes_,coef=head.coef_,
                intercept=head.intercept_,scaler_mean=scaler.mean_,scaler_scale=scaler.scale_,
                raw_coef=weights,raw_intercept=bias,iterations=head.n_iter_)
            write_json(folder/'decoder_parameters.json',dict(classifier=head.get_params(),
                scaler=scaler.get_params(),train_class_counts={s:int(np.sum(y==s)) for s in c['classes']},
                class_weights={s:float(len(y)/(len(c['classes'])*np.sum(y==s))) for s in c['classes']}))
        else:
            weights,bias=model.coef_,model.intercept_
            np.savez_compressed(folder/'decoder.npz',classes=model.classes_,coef=weights,
                                intercept=bias,priors=model.priors_,means=model.means_)
        record=score_decoder(model,x,rows,plan,dataset,dataset,folder/'eval',entry)
        with np.load(folder/'eval'/'predictions.npz') as p:
            test=np.array(plan['targets'][dataset]['indices'])
            raw_scores=x[test]@weights.T+bias
            reproduced=model.classes_[np.argmax(raw_scores,axis=1)]
            np.testing.assert_array_equal(reproduced,p['predictions'])
            np.testing.assert_allclose(raw_scores,model.decision_function(np.asarray(x[test],dtype=np.float64)),atol=1e-8,rtol=1e-8)
            record['macro_f1_fixed_10']=float(f1_score(p['labels'],p['predictions'],labels=CLASSES,
                                                      average='macro',zero_division=0))
        record['decoder']=decoder
        record['iterations']=int(model.named_steps['classifier'].n_iter_.max()) if decoder=='logreg' else 0
        records.append(record)
    return records


def evaluate(task):
    root,entry,reference,plan_path,stage,decoder=task
    rows,x,pooling,payloads=load_collection(ArtifactStore(root),entry)
    if dict(rows=digest(rows),pooling=digest(pooling))!=reference:
        raise ValueError('Cohort or window mismatch')
    if x.shape!=(len(rows),entry['dimension']):
        raise ValueError('Wrong embedding dimensions')
    plan=json.loads(Path(plan_path).read_text())
    records=fit_pairs(x,rows,plan,entry,stage,decoder)
    write_json(Path(stage)/entry['label']/'provenance.json',dict(entry=entry,payloads=payloads))
    print(f'COMPLETE {entry["label"]}: '+json.dumps({r['eval_dataset']:r['balanced_accuracy'] for r in records}),flush=True)
    return records


def render(stage,records,plan,decoder='lda'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'pdf.fonttype':42,'svg.fonttype':'none'})
    for metric,name in (('balanced_accuracy','Balanced accuracy (%)'),('macro_f1','Macro-F1 (%)')):
        fig,axes=plt.subplots(1,2,figsize=(12,5.4))
        fig.subplots_adjust(left=.08,right=.98,bottom=.28,top=.82,wspace=.28)
        for ax,dataset in zip(axes,('VB','IBL')):
            selected=[r for r in records if r['eval_dataset']==dataset]
            curves=[]
            for source,label,color in VARIANTS:
                group=sorted([r for r in selected if r['encoder']==source],key=lambda r:r['epoch'])
                if [r['epoch'] for r in group]!=list(EPOCHS): raise ValueError('Missing epochs')
                curves.append(dict(label=label,color=color,values=[100*r[metric] for r in group]))
            rate=next(r for r in selected if r['model']==CONTROL)
            panel=dict(title=f'{dataset} regions · {rate["eval_regions"]} broad classes',curves=curves,rate=100*rate[metric])
            draw(ax,panel); ax.set_ylabel(name)
            ax.legend(loc='upper center',bbox_to_anchor=(.5,-.20),ncols=2,frameon=False,fontsize=9)
        fig.suptitle(('Logistic regression · ' if decoder=='logreg' else '')+
                     'Region decoding with the paper’s broad categories',fontsize=15,y=.98)
        method=('Standardized, class-balanced logistic regression (C=1)' if decoder=='logreg' else 'LDA')
        fig.text(.5,.015,method+'; pretrain → held-out-animal eval splits.\n'
                 'Original anatomical labels grouped into Cosmos-level regions; VB includes the classes represented in its eval set.',
                 ha='center',fontsize=9)
        for ext in ('png','pdf','svg'):
            fig.savefig(stage/f'cosmos_regions_{metric}.{ext}',dpi=200,facecolor='white')
        plt.close(fig)


def run(args):
    start=time.monotonic(); store=ArtifactStore(args.store)
    parent=store.read('analyses',PARENT,verify=False)
    entries=parent['recipe']['models']
    rows,_,pooling,_=load_collection(store,entries[0],with_embeddings=False)
    reference=dict(rows=digest(rows),pooling=digest(pooling))
    if reference!=parent['recipe']['reference']: raise ValueError('Original cohort changed')
    atlas_hash=file_digest(args.atlas)
    mapping=cosmos_mapping(args.atlas)
    plan=paper_plan(rows,mapping)
    write_json(args.work/'plan.json',plan)
    coverage=[]
    for dataset in ('VB','IBL'):
        for label in CLASSES:
            train=[i for i in plan['training'][dataset]['indices'] if plan['labels'][i]==label]
            test=[i for i in plan['targets'][dataset]['indices'] if plan['labels'][i]==label]
            coverage.append(dict(dataset=dataset,region=label,train_neurons=len(train),
                train_animals=len({rows[i]['subject_uid'] for i in train}),eval_neurons=len(test),
                eval_animals=len({rows[i]['subject_uid'] for i in test})))
    write_csv(args.work/'coverage.csv',coverage)
    print('PREFLIGHT '+json.dumps(coverage),flush=True)
    exclusions=Counter((r['dataset_id'],r['split'],'nonpositive_rate' if r['firing_rate_hz']<=0 else 'outside_10_classes')
                       for r in rows if r['firing_rate_hz']<=0 or mapping[r['brain_region']] is None)
    recipe=dict(operation=f'pretrain_eval_paper_cosmos_{args.decoder}_v2',parent=PARENT,models=entries,reference=reference,
        classes=CLASSES,atlas_sha256=atlas_hash,mapping='Original Allen label ancestor in the ten paper classes; exclude labels with no such ancestor',
        protocol='VB pretrain -> VB eval and IBL pretrain -> IBL eval; original animal partitions; positive-rate neurons',
        eligibility='Fixed paper categories with >=2 training neurons; no former fine-Beryl support cutoffs. Require all ten in IBL training.',
        decoder=('StandardScaler + LogisticRegression(max_iter=1000,solver=newton-cg,class_weight=balanced); '
                 'other sklearn defaults including L2 C=1, tol=1e-4. No tuning or eval adaptation.' if args.decoder=='logreg'
                 else 'LDA lsqr auto shrinkage, equal priors; no tuning or eval adaptation.'),
        original_classifier_sha256=file_digest(Path(__file__).resolve().parents[1]/'src/utils/emb_evaluator/classifiers.py'),
        original_ibl_evaluator_sha256=file_digest(Path(__file__).resolve().parents[1]/'src/datasets/ibl_benchmark/evaluator.py'),
        metrics='Macro recall and macro F1 over training-supported classes present in eval; also fixed-10 macro F1 with absent classes zero',
        uncertainty='2000 paired eval-animal bootstrap draws for macro recall; classes absent from a draw omitted; conditional on fixed models',
        paper='https://papers.nips.cc/paper_files/paper/2025/file/8f7dc9855bb4ae8ae4f2d649f3f4efe6-Paper-Conference.pdf',
        caveat='Retains our encoders and animal splits; not an exact replication of the paper experiment. VB covers five classes.',
        runner_sha256=file_digest(__file__),implementation=implementation_stamp())
    with store.build('analyses',recipe,f'{args.decoder}: paper-region decoding on existing inductive VB and IBL splits',
                     [dict(kind='analyses',id=PARENT)]) as (stage,aid):
        if stage is not None:
            shutil.copyfile(__file__,stage/'runner.py')
            write_json(stage/'plan.json',plan)
            write_json(stage/'mapping.json',mapping)
            write_csv(stage/'coverage.csv',coverage)
            write_csv(stage/'excluded_counts.csv',[dict(dataset=k[0],split=k[1],reason=k[2],neurons=v) for k,v in sorted(exclusions.items())])
            write_csv(stage/'cohort.csv',[dict(unit_uid=r['unit_uid'],dataset=r['dataset_id'],session=r['session_id'],
                animal=r['subject_uid'],split=r['split'],source_region=r['brain_region'],cosmos_region=plan['labels'][i],
                firing_rate_hz=r['firing_rate_hz']) for i,r in enumerate(rows)])
            records=fit_pairs(np.array([[r['firing_rate_hz']] for r in rows]),rows,plan,
                dict(label=CONTROL,variant=CONTROL,epoch=0),stage,args.decoder)
            tasks=[(str(store.root),e,reference,str(args.work/'plan.json'),str(stage),args.decoder) for e in entries]
            with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn')) as pool:
                futures=[pool.submit(evaluate,t) for t in tasks]
                for number,f in enumerate(as_completed(futures),1):
                    records.extend(f.result())
                    write_json(args.work/'status.json',dict(state='running',checkpoints_complete=number,total=18))
            records.sort(key=lambda r:(r['eval_dataset'],r['encoder'],r['epoch']))
            write_csv(stage/'metrics.csv',records)
            render(stage,records,plan,args.decoder)
            if file_digest(args.atlas)!=atlas_hash: raise ValueError('Atlas changed')
            write_json(stage/'index.json',dict(checkpoints=18,decoder_fits=36,rate_fits=2,coverage=coverage,
                animal_overlap=[],source_analysis=PARENT,decoder=args.decoder))
    manifest=store.read('analyses',aid,verify=True)
    shutil.copytree(store.path('analyses',aid),args.export,dirs_exist_ok=True)
    result=dict(state='completed',analysis_id=aid,path=str(store.path('analyses',aid)),export=str(args.export),
                files_verified=len(manifest['files']),elapsed_seconds=time.monotonic()-start)
    write_json(args.work/'completed.json',result)
    write_json(args.work/'status.json',result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('store','atlas','work','export'): parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--decoder',choices=('lda','logreg'),default='lda')
    args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'): parser.error('Authorized compute step required')
    if not 1<=args.workers<=int(os.environ.get('SLURM_CPUS_PER_TASK','1')): parser.error('CPU budget exceeded')
    args.work.mkdir(parents=True,exist_ok=True)
    run(args)
