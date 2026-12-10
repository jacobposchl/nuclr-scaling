"""Refit default and threshold-tuned cell-type probes using VIS neurons only."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import socket
import time
import traceback

import numpy as np
from scipy.special import softmax
from sklearn.metrics import confusion_matrix, f1_score
from threadpoolctl import threadpool_limits

from scripts.compare_e10_visual_regions import read_dataset
from scripts.decode_allen_inductive_logistic import (
    DATASETS, CLASSIFIER, LABEL_ID, annotate, atomic_json, now, make_plans, fit_score)
from scripts.decode_pretrain_eval_regions import bootstrap_draws, write_csv
from scripts.tune_allen_logistic_thresholds import (
    BASE, balanced, make_cv_plan, fit_thresholds, logits_from_head, tune_offsets, validate_optimizer)
from src.artifacts.store import ArtifactStore, digest, implementation_stamp, write_json
from src.artifacts.tracking import tracked_execution, read_receipt


def vis_plan(rows, dataset):
    original = make_plans(rows, dataset)['cell_type']
    plan = dict(original)
    for split, key in [('pretrain', 'train'), ('eval', 'test')]:
        plan[key] = [i for i in original[key] if rows[i]['brain_region'].startswith('VIS')]
        if set(plan['labels'][i] for i in plan[key]) != set(plan['classes']):
            raise ValueError(f'Missing cell type after VIS selection: {dataset}/{split}')
        if any(rows[i]['split'] != split for i in plan[key]):
            raise ValueError('Incorrect split')
    selected = plan['train'] + plan['test']
    plan['coverage'] = [dict(split=split, label=c,
        neurons=sum(rows[i]['split'] == split and plan['labels'][i] == c for i in selected),
        animals=len({rows[i]['subject_uid'] for i in selected if rows[i]['split'] == split and plan['labels'][i] == c}))
        for split in ['pretrain','eval'] for c in plan['classes']]
    assert all(rows[i]['brain_region'].startswith('VIS') and rows[i]['firing_rate_hz'] > 0 for i in selected)
    assert not ({rows[i]['subject_uid'] for i in plan['train']} & {rows[i]['subject_uid'] for i in plan['test']})
    return plan


def evaluate(args):
    root, entry, reference, plan, cv, output = args
    with threadpool_limits(limits=1):
        start = time.monotonic()
        store = ArtifactStore(root)
        manifest = store.read('collections',entry['collection_id'],verify=False)
        rows,x,pooling,payloads = read_dataset(store,dict(entry,recipe=manifest['recipe']),DATASETS[entry['dataset']])
        rows = annotate(store,rows,entry['dataset'])
        if dict(rows=digest(rows),pooling=digest(pooling)) != reference or x.shape != (len(rows),256):
            raise ValueError('Cohort, labels, windows or dimensions changed')
        if vis_plan(rows,entry['dataset']) != plan:
            raise ValueError('VIS selection changed between epochs')
        folder = Path(output)/entry['dataset']/f"E{entry['epoch']}"
        # Fit the baseline afresh on VIS-only training neurons. Previously fitted
        # all-region heads are deliberately not inputs to either decision rule.
        default = fit_score(x,rows,plan,folder/'default',entry,'VIS_cell_type')
        default['mode'] = 'default'
        atomic_json(folder/'default/metrics.json',default)
        tuned_folder = folder/'threshold_tuned';tuned_folder.mkdir(parents=True)
        train,test = np.asarray(plan['train']),np.asarray(plan['test'])
        labels = np.asarray(plan['labels'],dtype=object)
        classes = np.asarray(plan['classes'])
        offsets,parameters = fit_thresholds(np.asarray(x[train],dtype=np.float64),labels[train].astype(str),classes,cv,tuned_folder)
        with np.load(folder/'default/decoder.npz',allow_pickle=False) as head:
            coef,intercept,iterations = head['coef'].copy(),head['intercept'].copy(),head['iterations'].copy()
        scores = logits_from_head(x[test],coef,intercept,classes)
        predicted = classes[(scores+offsets).argmax(1)]
        with np.load(folder/'default/predictions.npz',allow_pickle=False) as base:
            np.testing.assert_array_equal(classes[scores.argmax(1)],base['predicted'])
            np.testing.assert_allclose(softmax(scores,axis=1),base['probabilities'],atol=1e-10,rtol=1e-10)
            truth,animals,unit_ids = base['truth'].copy(),base['animal'].copy(),base['unit_uid'].copy()
            original_predicted = base['predicted'].copy()
        draws = bootstrap_draws(truth,animals,predicted)
        baseline_draws = bootstrap_draws(truth,animals,original_predicted)
        low,high = np.quantile(draws,[.025,.975])
        delta_low,delta_high = np.quantile(draws-baseline_draws,[.025,.975])
        record = dict(default,mode='threshold_tuned',
            balanced_accuracy=balanced(np.searchsorted(classes,truth),np.searchsorted(classes,predicted),len(classes)),
            macro_f1=float(f1_score(truth,predicted,labels=classes,average='macro',zero_division=0)),
            bootstrap_low=float(low),bootstrap_high=float(high),fit_seconds=time.monotonic()-start)
        atomic_json(tuned_folder/'metrics.json',record)
        np.savez_compressed(tuned_folder/'decoder.npz',classes=classes,coef=coef,intercept=intercept,iterations=iterations,offsets=offsets)
        np.savez_compressed(tuned_folder/'predictions.npz',classes=classes,truth=truth,predicted=predicted,
            animal=animals,unit_uid=unit_ids,logits=scores,adjusted_softmax_scores=softmax(scores+offsets,axis=1),
            confusion=confusion_matrix(truth,predicted,labels=classes),bootstrap_balanced_accuracy=draws)
        write_csv(tuned_folder/'class_recall.csv',[dict(label=c,eval_neurons=int(sum(truth==c)),
            recall=float(np.mean(predicted[truth==c]==c))) for c in classes])
        write_json(folder/'comparison.json',dict(balanced_accuracy_difference=record['balanced_accuracy']-default['balanced_accuracy'],
            macro_f1_difference=record['macro_f1']-default['macro_f1'],paired_bootstrap_low=float(delta_low),paired_bootstrap_high=float(delta_high)))
        write_json(folder/'provenance.json',dict(collection_id=entry['collection_id'],reference=reference,
            consumed_payloads=payloads,selection='positive labeled and active neurons with brain_region.startswith(VIS) in train and eval',
            selected_unit_uids={key:[rows[i]['unit_uid'] for i in plan[key]] for key in ['train','test']},
            elapsed_seconds=time.monotonic()-start))
        print('VIS_CELL_COMPLETE',entry['dataset'],entry['epoch'],
              f"BA {default['balanced_accuracy']:.4f} -> {record['balanced_accuracy']:.4f}",flush=True)
        return [default,record]


def validate_results(output,records,plans,rows,cvs):
    for record in records:
        d,e,mode = record['dataset'],record['epoch'],record['mode']
        plan = plans[d];folder = output/d/f'E{e}'/mode
        selected = plan['train']+plan['test']
        assert all(rows[d][i]['brain_region'].startswith('VIS') and rows[d][i]['cell_type'] in plan['classes'] for i in selected)
        with np.load(folder/'predictions.npz',allow_pickle=False) as pred,np.load(folder/'decoder.npz',allow_pickle=False) as head:
            classes = head['classes']
            np.testing.assert_array_equal(pred['classes'],classes)
            np.testing.assert_array_equal(pred['unit_uid'],[rows[d][i]['unit_uid'] for i in plan['test']])
            np.testing.assert_array_equal(pred['truth'],[plan['labels'][i] for i in plan['test']])
            np.testing.assert_array_equal(pred['animal'],[rows[d][i]['subject_uid'] for i in plan['test']])
            np.testing.assert_array_equal(pred['confusion'],confusion_matrix(pred['truth'],pred['predicted'],labels=classes))
            ba = balanced(np.searchsorted(classes,pred['truth']),np.searchsorted(classes,pred['predicted']),len(classes))
            np.testing.assert_allclose(ba,record['balanced_accuracy'],atol=1e-12)
            np.testing.assert_allclose(record['macro_f1'],f1_score(pred['truth'],pred['predicted'],labels=classes,average='macro',zero_division=0),atol=1e-12)
            assert np.isfinite(head['coef']).all() and head['iterations'].max()<1000
            with (folder/'class_recall.csv').open() as stream:
                for r in csv.DictReader(stream):
                    mask=pred['truth']==r['label']
                    assert int(r['eval_neurons']) == int(mask.sum())
                    np.testing.assert_allclose(float(r['recall']),np.mean(pred['predicted'][mask]==r['label']),atol=1e-12)
            if mode == 'threshold_tuned':
                np.testing.assert_array_equal(pred['predicted'],classes[(pred['logits']+head['offsets']).argmax(1)])
                np.testing.assert_allclose(pred['adjusted_softmax_scores'].sum(axis=1),1.,atol=1e-12)
                with np.load(folder.parent/'default/decoder.npz',allow_pickle=False) as base:
                    np.testing.assert_array_equal(head['coef'],base['coef'])
                    np.testing.assert_array_equal(head['intercept'],base['intercept'])
                with np.load(folder/'threshold_cv.npz',allow_pickle=False) as cv:
                    np.testing.assert_array_equal(cv['labels'],[plan['labels'][i] for i in plan['train']])
                    np.testing.assert_array_equal(cv['folds'],cvs[d]['folds'])
                    assert np.all(cv['folds'] >= 0)
                    yy=np.searchsorted(classes,cv['labels'])
                    offsets,score,_=tune_offsets(cv['logits'],yy,cvs[d]['tunable_indices'])
                    np.testing.assert_array_equal(offsets,head['offsets'])
                    np.testing.assert_allclose(score,json.loads((folder/'thresholds.json').read_text())['oof_tuned'],atol=1e-12)
            else:
                np.testing.assert_array_equal(pred['predicted'],classes[pred['probabilities'].argmax(axis=1)])
    return dict(checkpoints=66,readouts=132,default_fits=66,threshold_tuned_readouts=66,
        all_train_eval_and_cv_neurons_are_positive_labeled_VIS=True,
        all_fits_converged=True,train_eval_animal_overlap=False,cv_animal_leakage=False,
        all_saved_predictions_metrics_and_recalls_verified=True,threshold_selection_reproduced=True,
        fitted_models_retrained_on_VIS_only=True,metadata_checksums_verified=True,
        consumed_embedding_checksums_recorded=True,full_collection_hdf5_bytes_rehashed=False)


def render(output,records):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
    for metric,title in [('balanced_accuracy','Balanced accuracy'),('macro_f1','Macro F1')]:
        fig,axes=plt.subplots(1,2,figsize=(12,5))
        for ax,d in zip(axes,['VB','VC']):
            for mode,color,style,label in [('default','#777777','--','Default decisions'),('threshold_tuned','#2166ac' if d=='VB' else '#b35806','-o','Threshold tuned')]:
                points=sorted([r for r in records if r['dataset']==d and r['mode']==mode],key=lambda r:r['epoch'])
                ax.plot([r['epoch'] for r in points],[100*r[metric] for r in points],style,color=color,markersize=3,label=label)
            first=points[0]
            ax.set(title=f"{d} · VIS-only labeled neurons\n{first['train_neurons']} train / {first['eval_neurons']} eval · {first['train_classes']} cell types",xlabel='Pretraining epoch',ylabel=title+' (%)',ylim=(0,100))
            ax.grid(axis='y',alpha=.18);ax.legend(frameon=False,fontsize=9)
        fig.suptitle('Cell-type decoding restricted to VIS regions',fontsize=15)
        fig.text(.5,.01,'Both fitting and evaluation restricted to VIS-prefixed regions. Thresholds selected on pretraining animals only.\nRaw embeddings · L2 logistic regression, C=1 · no class weighting or C/scaling search.',ha='center',fontsize=9)
        fig.tight_layout(rect=(0,.09,1,.94))
        for ext in ['png','pdf','svg']:fig.savefig(output/f'vis_cell_type_{metric}.{ext}',dpi=180)
        plt.close(fig)
    recalls=[]
    for record in records:
        with (output/record['dataset']/f"E{record['epoch']}"/record['mode']/'class_recall.csv').open() as stream:
            for r in csv.DictReader(stream):
                recalls.append(dict(dataset=record['dataset'],epoch=record['epoch'],mode=record['mode'],
                    label=r['label'],eval_neurons=int(r['eval_neurons']),recall=float(r['recall'])))
    write_csv(output/'per_class_recall.csv',recalls)
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for ax,d in zip(axes,['VB','VC']):
        points=[r for r in recalls if r['dataset']==d]
        for i,c in enumerate(sorted({r['label'] for r in points})):
            for mode,style in [('default','--'),('threshold_tuned','-o')]:
                line=sorted([r for r in points if r['label']==c and r['mode']==mode],key=lambda r:r['epoch'])
                ax.plot([r['epoch'] for r in line],[100*r['recall'] for r in line],style,color=plt.get_cmap('tab10')(i),
                    markersize=3,alpha=.5 if mode=='default' else 1.,label=f"{c} (n={line[0]['eval_neurons']})" if mode=='threshold_tuned' else None)
        ax.set(title=f'{d} · VIS-only labeled neurons',xlabel='Pretraining epoch',ylabel='Held-out recall (%)',ylim=(0,100))
        ax.legend(frameon=False,fontsize=9);ax.grid(axis='y',alpha=.18)
    fig.suptitle('VIS-only cell-type recall by class',fontsize=15)
    fig.text(.5,.01,'Solid: threshold tuned. Dashed: default decisions. Both probes fitted exclusively on labeled VIS pretraining neurons.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.06,1,.94))
    for ext in ['png','pdf','svg']:fig.savefig(output/f'vis_cell_type_per_class_recall.{ext}',dpi=180)
    plt.close(fig)
    final=[r for r in records if r['epoch']==(112 if r['dataset']=='VB' else 214)]
    write_csv(output/'final_checkpoint_metrics.csv',final)
    write_csv(output/'final_checkpoint_recall.csv',[r for r in recalls if r['epoch']==(112 if r['dataset']=='VB' else 214)])
    return recalls,final


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=20)
    args=parser.parse_args();work=args.work.resolve()
    if not os.environ.get('SLURM_JOB_ID') or args.workers>len(os.sched_getaffinity(0)):
        raise RuntimeError('Authorized CPU allocation required')
    store=ArtifactStore();parent=store.read('analyses',BASE,verify=True);base=store.path('analyses',BASE)
    original=store.read('analyses',parent['recipe']['input_analysis'],verify=False)
    entries=original['recipe']['entries']
    expected={'VB':list(range(5,111,5))+[112],'VC':list(range(5,211,5))+[214]}
    assert {d:sorted(e['epoch'] for e in entries if e['dataset']==d) for d in DATASETS}==expected
    rows={d:json.loads((base/'metadata'/f'{d}_rows.json').read_text()) for d in DATASETS}
    references=json.loads((base/'metadata/reference.json').read_text())
    plans={d:vis_plan(rows[d],d) for d in DATASETS}
    cvs={d:make_cv_plan(rows[d],plans[d]) for d in DATASETS}
    assert all(not cv['anchored_animals'] and not cv['fixed_offset_classes'] for cv in cvs.values())
    assert {d:(len(p['train']),len(p['test'])) for d,p in plans.items()}=={'VB':(627,119),'VC':(181,62)}
    (work/'metadata').mkdir(exist_ok=True)
    write_json(work/'metadata/plans.json',plans);write_json(work/'metadata/cv_plans.json',cvs)
    write_json(work/'metadata/reference.json',references)
    for d in DATASETS:
        p=plans[d]
        selected=p['train']+p['test']
        write_json(work/'metadata'/f'{d}_selected_rows.json',[rows[d][i] for i in selected])
        write_csv(work/'metadata'/f'{d}_coverage.csv',p['coverage'])
        write_csv(work/'metadata'/f'{d}_cohort.csv',[{k:rows[d][i][k] for k in ['unit_uid','session_id','subject_uid','split','cell_type','brain_region','firing_rate_hz']} for i in selected])
        print('VIS_COHORT',d,len(p['train']),len(p['test']),p['coverage'],'CV folds',cvs[d]['nfolds'],flush=True)
    recipe=dict(operation='allen_VIS_only_cell_type_decoding',entries=entries,metadata_parent=BASE,
        classifier=CLASSIFIER,cell_type_scope='positive labeled, firing_rate_hz > 0, literal brain_region.startswith(VIS) for both pretrain and eval',
        label_artifact=LABEL_ID,final_models='fresh full-VIS-training fit at every checkpoint; shared coefficients for default and threshold-tuned rules',
        threshold=dict(objective='pooled pretraining-animal OOF balanced accuracy',cv_plans_sha256=digest(cvs),
                       method='same binary cutoff / multiclass three coordinate sweeps as preceding threshold-only analysis',
                       regularization_and_scaling_search=False),
        evaluation='original held-out eval animals; no eval data enters fitting or threshold selection',
        reported_metrics=['balanced_accuracy','per_class_recall','macro_f1'],
        implementation=implementation_stamp(),source_manifest=json.loads((work/'source-manifest.json').read_text()))
    write_json(work/'recipe.json',recipe)
    write_json(work/'environment.json',dict(job=os.environ['SLURM_JOB_ID'],host=socket.gethostname(),workers=args.workers,
        threads_per_worker=1,started_at=now(),affinity=sorted(os.sched_getaffinity(0))))
    output=work/'completed';output.mkdir(exist_ok=True)
    records=[]
    with tracked_execution(store,'VIS_cell_type_decoding',recipe,name='VB + VC · VIS-only cell type · all epochs',group='allen-inductive-50k-20261209') as run:
        url=run.url if run else None
        atomic_json(work/'status.json',dict(state='running',job=os.environ['SLURM_JOB_ID'],run_url=url,started_at=now()))
        optimizer=validate_optimizer()
        write_json(work/'optimizer_validation.json',optimizer)
        with ProcessPoolExecutor(args.workers,mp_context=mp.get_context('spawn')) as pool:
            futures=[pool.submit(evaluate,(str(store.root),e,references[e['dataset']],plans[e['dataset']],cvs[e['dataset']],str(output))) for e in sorted(entries,key=lambda e:(e['epoch'],e['dataset']))]
            for future in as_completed(futures):
                records.extend(future.result())
                atomic_json(work/'progress.json',dict(completed_checkpoints=len(records)//2,total_checkpoints=66,completed_readouts=len(records),updated_at=now()))
                if run:run.log({'completed_checkpoints':len(records)//2})
        assert len(records)==132 and len({(r['dataset'],r['epoch'],r['mode']) for r in records})==132
        records.sort(key=lambda r:(r['dataset'],r['epoch'],r['mode']))
        atomic_json(work/'status.json',dict(state='validating',job=os.environ['SLURM_JOB_ID'],run_url=url))
        validation=validate_results(output,records,plans,rows,cvs);validation['optimizer']=optimizer
        write_json(output/'validation.json',validation);write_csv(output/'metrics.csv',records)
        recalls,final=render(output,records)
        atomic_json(work/'status.json',dict(state='publishing',computation='completed',run_url=url))
        parents=[dict(kind='analyses',id=BASE),dict(kind='analyses',id=LABEL_ID)]+[dict(kind='collections',id=e['collection_id']) for e in entries]
        with store.build('analyses',recipe,label='VIS-only cell type: default and threshold-tuned logistic probes across all VB/VC epochs',parents=parents) as (stage,aid):
            if stage is not None:
                shutil.copytree(output,stage,dirs_exist_ok=True)
                shutil.copytree(work/'metadata',stage/'metadata')
                shutil.copytree(work/'source',stage/'source',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
                for name in ['source-manifest.json','git-status.txt','git-diff.patch','git-commit.txt','environment.json']:
                    shutil.copy2(work/name,stage/name)
        destination=store.path('analyses',aid);store.read('analyses',aid,verify=True)
        if run:
            import wandb
            for name,table in [('metrics',records),('per_class_recall',recalls)]:
                columns=list(table[0]);run.log({name:wandb.Table(columns=columns,data=[[r[k] for k in columns] for r in table])})
            for metric in ['balanced_accuracy','macro_f1','per_class_recall']:
                run.log({metric:wandb.Image(str(destination/f'vis_cell_type_{metric}.png'))})
            for r in final:
                for metric in ['balanced_accuracy','macro_f1']:run.summary[f"final/{r['dataset']}/{r['mode']}/{metric}"]=r[metric]
        atomic_json(work/'status.json',dict(state='completed',job=os.environ['SLURM_JOB_ID'],artifact_id=aid,output=str(destination),
            run_url=url,completed_at=now(),validation=validation,synchronization=read_receipt(store,'analyses',aid)))
        print('COMPLETED',destination,flush=True)
        print('FINAL_METRICS',json.dumps(final),flush=True)


if __name__=='__main__':
    try:main()
    except BaseException:
        traceback.print_exc()
        raise
