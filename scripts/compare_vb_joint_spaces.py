"""Held-out geometry and frozen-readout transport between VB-only and joint NuCLR."""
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

from scripts.decode_pretrain_eval_cell_types import VB, TYPES, EPOCHS, make_cohorts, write_csv
from scripts.compare_e10_visual_regions import read_dataset
from scripts.compare_e10_cell_types import bootstrap_scores
from src.artifacts.store import ArtifactStore, digest, file_digest, implementation_stamp, write_json

PARENT='5a30cc7de85e6242a3f7753a3d795513ae510ed5f6ac4356bec392f67f9909db'
ALPHA=.001


def linear_cka(x,y):
    x=x-x.mean(0); y=y-y.mean(0)
    xx=x.T@x; yy=y.T@y; xy=x.T@y
    return float(np.sum(xy*xy)/np.sqrt(np.sum(xx*xx)*np.sum(yy*yy)))


def fit_map(x,y,alpha=ALPHA):
    """Ridge with mean squared error, isotropic variance-relative regularization."""
    mx,my=x.mean(0),y.mean(0)
    xc,yc=x-mx,y-my
    gram=xc.T@xc/len(x)
    ridge=alpha*np.trace(gram)/x.shape[1]
    weights=linalg.solve(gram+ridge*np.eye(x.shape[1]),xc.T@yc/len(x),assume_a='pos')
    return weights,my-mx@weights


def variance_r2(truth,predicted):
    denominator=np.sum((truth-truth.mean(0))**2)
    return float(1-np.sum((truth-predicted)**2)/denominator)


def residualize_rate(x,rates,train):
    design=np.column_stack([np.ones(len(x)),np.log1p(rates)])
    weights=linalg.lstsq(design[train],x[train])[0]
    return x-design@weights


def center_animals(x,animals):
    result=x.copy()
    for animal in np.unique(animals):
        selected=animals==animal
        result[selected]-=result[selected].mean(0)
    return result


def spectrum(x):
    xc=x-x.mean(0)
    values=np.maximum(linalg.eigvalsh(xc.T@xc/len(x))[::-1],0)
    return dict(effective_dimension=float(values.sum()**2/np.sum(values**2)),
                pcs_90=int(np.searchsorted(np.cumsum(values)/values.sum(),.9)+1),
                pc1_fraction=float(values[0]/values.sum()))


def load(store,entry,reference):
    folder=store.path('collections',entry['collection_id'])
    manifest=store.read('collections',entry['collection_id'],verify=False)
    index=json.loads((folder/'index.json').read_text())
    for session in index['sessions']:
        if session['dataset_id']==VB:
            relative=session['shard']+'/embeddings.h5'
            if file_digest(folder/relative)!=manifest['files'][relative]:
                raise ValueError('Embedding checksum mismatch')
    rows,x,pooling,payloads=read_dataset(store,dict(entry,recipe=manifest['recipe']),VB)
    if digest(rows)!=reference['rows'] or digest(pooling)!=reference['pooling']:
        raise ValueError('Mismatched neurons, metadata, or windows')
    if x.shape[1]!=entry['dimension']: raise ValueError('Wrong embedding width')
    return rows,x.astype(np.float64),payloads


def evaluate(task):
    root,entries,reference,destination=task
    store=ArtifactStore(root); folder=Path(destination)/f'E{entries[0]["epoch"]}'
    folder.mkdir()
    epoch=entries[0]['epoch']
    rows,x,px=load(store,entries[0],reference)
    other,y,py=load(store,entries[1],reference)
    if rows!=other: raise ValueError('Unmatched rows')
    del other
    train=np.array([r['split']=='pretrain' for r in rows]); test=~train
    if {r['split'] for r in rows}!={'pretrain','eval'}: raise ValueError('Unexpected split')
    cohorts=make_cohorts(rows) # Includes global animal-leakage audit.
    animals=np.array([r['subject_uid'] for r in rows]); rates=np.array([r['firing_rate_hz'] for r in rows])
    geometry=[]
    for split,mask in (('pretrain',train),('eval',test)):
        geometry.append(dict(epoch=epoch,split=split,control='raw',neurons=int(mask.sum()),
                             animals=len(set(animals[mask])),cka=linear_cka(x[mask],y[mask])))
    rx,ry=residualize_rate(x,rates,train),residualize_rate(y,rates,train)
    geometry.append(dict(epoch=epoch,split='eval',control='log_rate_residual',neurons=int(test.sum()),
                         animals=len(set(animals[test])),cka=linear_cka(rx[test],ry[test])))
    del rx,ry
    centered_x,centered_y=center_animals(x[test],animals[test]),center_animals(y[test],animals[test])
    geometry.append(dict(epoch=epoch,split='eval',control='within_animal',neurons=int(test.sum()),
                         animals=len(set(animals[test])),cka=linear_cka(centered_x,centered_y)))
    # A descriptive shuffled-pair control preserving each animal's population.
    perm=np.arange(test.sum()); rng=np.random.default_rng(42)
    for animal in np.unique(animals[test]):
        ids=np.flatnonzero(animals[test]==animal); perm[ids]=rng.permutation(ids)
    geometry.append(dict(epoch=epoch,split='eval',control='within_animal_shuffled_pairs',neurons=int(test.sum()),
                         animals=len(set(animals[test])),cka=linear_cka(centered_x,centered_y[perm])))
    del centered_x,centered_y
    spectra=[dict(epoch=epoch,model=name,**spectrum(z[train])) for name,z in (('VB-only',x),('Joint',y))]
    xy,bxy=fit_map(x[train],y[train]); yx,byx=fit_map(y[train],x[train])
    xhat=y[test]@yx+byx; yhat=x[test]@xy+bxy
    reconstruction=[dict(epoch=epoch,direction=name,r2=variance_r2(truth,pred),
        eval_neurons=int(test.sum()),eval_animals=len(set(animals[test])))
        for name,truth,pred in (('Joint to VB-only',x[test],xhat),('VB-only to Joint',y[test],yhat))]
    np.savez_compressed(folder/'maps.npz',vb_to_joint=xy,vb_to_joint_intercept=bxy,
                        joint_to_vb=yx,joint_to_vb_intercept=byx)
    cell=cohorts['all_regions']; selected=cell['indices'][cell['splits']=='eval']
    eval_position=np.full(len(rows),-1,dtype=int); eval_position[test]=np.arange(test.sum())
    selected_eval=eval_position[selected]
    labels=cell['labels'][cell['splits']=='eval']; groups=cell['animals'][cell['splits']=='eval']
    predictions={}; arrays={}; score_metrics=[]
    for entry,native,mapped,model_name in ((entries[0],x[test],xhat,'VB-only'),(entries[1],y[test],yhat,'Joint')):
        source=store.path('analyses',PARENT)/'all_regions'/entry['label']
        with np.load(source/'decoder.npz',allow_pickle=False) as head:
            w,b=head['coef'][0],head['intercept'][0]
        native_score=native@w+b; mapped_score=mapped@w+b
        native_pred=np.array(TYPES)[(native_score[selected_eval]>0).astype(int)]
        mapped_pred=np.array(TYPES)[(mapped_score[selected_eval]>0).astype(int)]
        with np.load(source/'predictions.npz',allow_pickle=False) as old:
            np.testing.assert_array_equal(native_pred,old['predictions'])
            np.testing.assert_array_equal(labels,old['labels'])
            np.testing.assert_array_equal(groups,old['animal'])
            np.testing.assert_array_equal(np.array([rows[i]['unit_uid'] for i in selected]),old['unit_uid'])
        predictions[model_name+' native head']=native_pred
        predictions[model_name+' head via other embedding']=mapped_pred
        score_metrics.append(dict(epoch=epoch,head=model_name,
            score_correlation=float(np.corrcoef(native_score,mapped_score)[0,1]),
            score_r2=variance_r2(native_score[:,None],mapped_score[:,None]),
            labeled_score_correlation=float(np.corrcoef(native_score[selected_eval],mapped_score[selected_eval])[0,1]),
            labeled_score_r2=variance_r2(native_score[selected_eval,None],mapped_score[selected_eval,None])))
        arrays[model_name+'_native_score']=native_score[selected_eval]
        arrays[model_name+'_mapped_score']=mapped_score[selected_eval]
    intervals,differences=bootstrap_scores(labels,groups,predictions)
    from sklearn.metrics import balanced_accuracy_score,recall_score
    readouts=[]
    for name,predicted in predictions.items():
        low,high=intervals[name]
        recall=recall_score(labels,predicted,labels=TYPES,average=None,zero_division=0)
        readouts.append(dict(epoch=epoch,readout=name,balanced_accuracy=float(balanced_accuracy_score(labels,predicted)),
            bootstrap_low=low,bootstrap_high=high,sst_recall=float(recall[0]),vip_recall=float(recall[1]),
            eval_neurons=len(labels),eval_animals=len(set(groups))))
        arrays[name]=predicted
    np.savez_compressed(folder/'cell_type_predictions.npz',labels=labels,animal=groups,
                        unit_uid=np.array([rows[i]['unit_uid'] for i in selected]),**arrays)
    write_json(folder/'provenance.json',dict(models=entries,vb_payloads=px,joint_payloads=py,reference=reference))
    result=dict(geometry=geometry,reconstruction=reconstruction,readouts=readouts,
                score_transfer=score_metrics,spectra=spectra,
                differences=[dict(epoch=epoch,**r) for r in differences])
    write_json(folder/'results.json',result)
    print(f'COMPLETED E{epoch}',flush=True)
    return result


def render(stage,tables):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(16,5))
    for control,label,color in (('raw','Raw','#2878b5'),('log_rate_residual','Log-rate residual','#d88b25'),
                                ('within_animal','Within-animal centered','#7b5ca5'),
                                ('within_animal_shuffled_pairs','Shuffled pairs','#999999')):
        rows=sorted([r for r in tables['geometry'] if r['split']=='eval' and r['control']==control],key=lambda r:r['epoch'])
        axes[0].plot(EPOCHS,[r['cka'] for r in rows],'-o',label=label,color=color)
    axes[0].set(title='Shared geometry on eval neurons',ylabel='Linear CKA (similarity, not % variance)',ylim=(0,1.02))
    for name,color in (('Joint to VB-only','#2878b5'),('VB-only to Joint','#d88b25')):
        rows=sorted([r for r in tables['reconstruction'] if r['direction']==name],key=lambda r:r['epoch'])
        axes[1].plot(EPOCHS,[100*r['r2'] for r in rows],'-o',label=name,color=color)
    axes[1].set(title='How much embedding variance transfers?',ylabel='Held-out variance explained (%)')
    for name,color,style in (('VB-only native head','#d88b25','-'),('VB-only head via other embedding','#d88b25','--'),
                            ('Joint native head','#2878b5','-'),('Joint head via other embedding','#2878b5','--')):
        rows=sorted([r for r in tables['readouts'] if r['readout']==name],key=lambda r:r['epoch'])
        axes[2].plot(EPOCHS,[100*r['balanced_accuracy'] for r in rows],marker='o',ls=style,label=name,color=color)
    axes[2].set(title='Frozen cell-type readout transfer',ylabel='SST/VIP balanced accuracy (%)',ylim=(40,100))
    for ax in axes:
        ax.set(xlabel='Pretraining epoch',xticks=EPOCHS)
        ax.spines[['top','right']].set_visible(False); ax.grid(axis='y',alpha=.2)
        ax.legend(fontsize=7,loc='best')
    fig.suptitle('VB-only 256D vs joint 512D: same VB neurons, all regions',fontsize=15)
    fig.text(.5,.015,'Mappings and rate regressions fit on pretrain neurons only, without cell-type labels. Scored on fixed eval animals.\n'
             'Cell-type heads frozen from the original pretrain-only fit. No few-shot adaptation or eval-label tuning.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.09,1,.92))
    for ext in ('png','pdf','svg'): fig.savefig(stage/f'shared_embedding_space.{ext}',dpi=190)
    plt.close(fig)


def run(args):
    started=time.monotonic(); store=ArtifactStore(args.store)
    parent=store.read('analyses',PARENT,verify=True)
    reference=parent['recipe']['reference']
    entries=parent['recipe']['models']
    pairs=[]
    for epoch in EPOCHS:
        pair=[next(e for e in entries if e['epoch']==epoch and e['variant']==name)
              for name in ('VB-only 10.5M','Joint 42M')]
        pairs.append(pair)
    recipe=dict(operation='vb_joint_heldout_shared_space_v1',parent_analysis=PARENT,epochs=EPOCHS,models=pairs,
        geometry='Centered linear CKA on matched VB neurons; eval raw, train-fit log1p(rate) residual, within-animal centered and single within-animal shuffled-pair control',
        geometry_reference='https://proceedings.mlr.press/v97/kornblith19a.html',
        maps='Bidirectional linear ridge; pretrain neurons only, labels unused; alpha=.001 times mean source feature variance',
        mapping_alpha=ALPHA,heldout_r2='1 - sum squared prediction error / total eval-centered variance',
        readout='Original frozen all-region SST/VIP LDA heads on native or linearly mapped eval embeddings; no adaptation',
        uncertainty='2000 paired eval-animal bootstrap draws within cell type for readout accuracy; geometry descriptive',
        runner_sha256=file_digest(__file__),reader_sha256=file_digest(Path(__file__).with_name('compare_e10_visual_regions.py')),
        bootstrap_sha256=file_digest(Path(__file__).with_name('compare_e10_cell_types.py')),
        cohort_sha256=file_digest(Path(__file__).with_name('decode_pretrain_eval_cell_types.py')),implementation=implementation_stamp())
    status=dict(state='running',completed_epochs=0,total_epochs=6); write_json(args.work/'status.json',status)
    with store.build('analyses',recipe,'Shared VB embedding geometry and cell-type readout transfer',
                     [dict(kind='analyses',id=PARENT)]) as (stage,aid):
        if stage is not None:
            shutil.copyfile(__file__,stage/'runner.py')
            tables={name:[] for name in ('geometry','reconstruction','readouts','score_transfer','spectra','differences')}
            with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn')) as pool:
                futures=[pool.submit(evaluate,(str(store.root),pair,reference,str(stage))) for pair in pairs]
                for future in as_completed(futures):
                    result=future.result()
                    for name in tables: tables[name].extend(result[name])
                    status['completed_epochs']+=1; write_json(args.work/'status.json',status)
            for name,records in tables.items():
                records.sort(key=lambda r:r['epoch']); write_csv(stage/f'{name}.csv',records)
            render(stage,tables)
            write_json(stage/'index.json',dict(epochs=EPOCHS,parent_analysis=PARENT,
                caveats=['CKA is similarity, not a fraction of shared dimensions.',
                    'Reconstruction is linear predictability of total variance, not proof of shared biology.',
                    'All VB neurons included; labeled readout uses the original 212 eval neurons from five animals.',
                    'Ridge strength fixed without eval tuning; transfer limits do not prove missing information.',
                    'Model size and pretraining dataset both differ; only one encoder seed per variant.']))
    store.read('analyses',aid,verify=True)
    folder=store.path('analyses',aid); shutil.copytree(folder,args.export,dirs_exist_ok=True)
    result=dict(state='completed',analysis_id=aid,path=str(folder),export=str(args.export),elapsed_seconds=time.monotonic()-started)
    for path in (args.work/'completed.json',args.work/'status.json',args.export/'completed.json'): write_json(path,result)
    print(json.dumps(result),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('store','work','export'): parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        parser.error('An authorized compute allocation is required')
    if not 1<=args.workers<=int(os.environ.get('SLURM_CPUS_PER_TASK','1')): parser.error('CPU budget exceeded')
    args.work.mkdir(parents=True,exist_ok=True)
    try: run(args)
    except Exception as error:
        write_json(args.work/'status.json',dict(state='failed',error=f'{type(error).__name__}: {error}')); raise


if __name__=='__main__': main()
