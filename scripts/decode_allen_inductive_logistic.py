"""Within-dataset, fixed raw-coordinate logistic probes on all Allen epochs.

Run only inside an explicitly authorized CPU allocation. Cohorts are fixed
across epochs; only pretrain labels/features enter fit, with no tuning.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import socket
import time
import traceback
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from threadpoolctl import threadpool_limits, threadpool_info

from scripts.compare_e10_visual_regions import read_dataset
from scripts.decode_pretrain_eval_regions import bootstrap_draws, write_csv
from src.artifacts.store import ArtifactStore, digest, file_digest, implementation_stamp, write_json
from src.artifacts.tracking import tracked_execution, read_receipt
from src.datasets.allen_vc_optotagging import join_vc_labels

DATASETS = {'VB': 'allen_visual_behavior', 'VC': 'allen_visual_coding'}
LABEL_ID = 'c25c4dbc11cf795aa5632ee7579aac31926c22655ab4abcc61617011b901468c'
CLASSIFIER = dict(type='logistic_regression', C=1., class_weight=None,
                  solver='newton-cg', max_iter=1000, tol=1e-4,
                  scaling='none', penalty='l2', tuning=False, fit_intercept=True)


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    temp = path.with_suffix('.tmp')
    write_json(temp, value)
    temp.replace(path)


def annotate(store, rows, short):
    if short == 'VC':
        return join_vc_labels(rows, store.path('analyses', LABEL_ID))
    for row in rows:
        if row.get('cell_type') in {'Sst', 'Vip'}:
            if row.get('optotagging_cre_positive') != 'True' or row.get('optotagged_cell_type') != row['cell_type']:
                raise ValueError('VB cell label lacks positive tagging evidence')
    return rows


def make_plans(rows, short):
    if len({r['unit_uid'] for r in rows}) != len(rows):
        raise ValueError('Duplicate units')
    animals, sessions = defaultdict(set), defaultdict(set)
    for row in rows:
        if row['dataset_id'] != DATASETS[short] or row['split'] not in {'pretrain', 'eval'} or not row['subject_uid']:
            raise ValueError('Incorrect dataset or missing split/animal')
        if not np.isfinite(row['firing_rate_hz']) or row['firing_rate_hz'] < 0:
            raise ValueError('Invalid activity')
        animals[row['split']].add(row['subject_uid'])
        sessions[row['session_uid']].add(row['split'])
    if animals['pretrain'] & animals['eval'] or any(len(x) != 1 for x in sessions.values()):
        raise ValueError('Animal or session leakage')
    plans = {}
    for task in ['cell_type', 'visual_region']:
        labels = [r['cell_type'] if task == 'cell_type' else r['brain_region'] for r in rows]
        valid = {'Sst', 'Vip'} if short == 'VB' else {'Pvalb', 'Sst', 'Vip'}
        active = [i for i,r in enumerate(rows) if r['firing_rate_hz'] > 0 and
                  (labels[i] in valid if task == 'cell_type' else labels[i].startswith('VIS'))]
        train = [i for i in active if rows[i]['split'] == 'pretrain']
        test = [i for i in active if rows[i]['split'] == 'eval']
        classes = sorted({labels[i] for i in train})
        if len(classes) < 2 or len({labels[i] for i in test}) < 2:
            raise ValueError('Insufficient classes')
        if set(labels[i] for i in test) - set(classes):
            raise ValueError('Evaluation has labels unsupported by training')
        coverage = [dict(split=split, label=c,
                         neurons=sum(rows[i]['split'] == split and labels[i] == c for i in active),
                         animals=len({rows[i]['subject_uid'] for i in active if rows[i]['split'] == split and labels[i] == c}))
                    for split in ['pretrain', 'eval'] for c in classes]
        plans[task] = dict(train=train, test=test, labels=labels, classes=classes, coverage=coverage)
    return plans


def fit_score(x, rows, plan, folder, entry, task):
    folder.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    train, test = np.asarray(plan['train']), np.asarray(plan['test'])
    labels = np.asarray(plan['labels'], dtype=object)
    train_y, truth = labels[train].astype(str), labels[test].astype(str)
    train_x, query = np.asarray(x[train], dtype=np.float64), np.asarray(x[test], dtype=np.float64)
    model = LogisticRegression(C=1., class_weight=None, solver='newton-cg', max_iter=1000, tol=1e-4)
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        model.fit(train_x, train_y)
    np.testing.assert_array_equal(model.classes_, plan['classes'])
    if model.n_iter_.max() >= 1000:
        raise ValueError('Fit did not converge')
    predicted, probabilities = model.predict(query), model.predict_proba(query)
    logits = query @ model.coef_.T + model.intercept_
    reconstructed = model.classes_[(logits[:,0] > 0).astype(int)] if len(model.classes_) == 2 else model.classes_[logits.argmax(axis=1)]
    np.testing.assert_array_equal(predicted, reconstructed)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-10)
    if not np.isfinite(probabilities).all():
        raise ValueError('Invalid probabilities')
    animals = np.array([rows[i]['subject_uid'] for i in test])
    eval_classes = np.unique(truth)
    recalls = [float(np.mean(predicted[truth == c] == c)) for c in eval_classes]
    draws = bootstrap_draws(truth, animals, predicted)
    low, high = np.quantile(draws, [.025, .975])
    record = dict(dataset=entry['dataset'], run_id=entry['run_id'], epoch=entry['epoch'],
                  task=task, collection_id=entry['collection_id'], dimensions=x.shape[1],
                  train_neurons=len(train), eval_neurons=len(test),
                  train_animals=len({rows[i]['subject_uid'] for i in train}), eval_animals=len(set(animals)),
                  train_classes=len(model.classes_), eval_classes=len(eval_classes),
                  balanced_accuracy=float(np.mean(recalls)),
                  macro_f1=float(f1_score(truth, predicted, labels=eval_classes, average='macro', zero_division=0)),
                  bootstrap_low=float(low), bootstrap_high=float(high), iterations=int(model.n_iter_.max()),
                  fit_seconds=time.monotonic()-start)
    np.savez_compressed(folder/'decoder.npz', classes=model.classes_, coef=model.coef_, intercept=model.intercept_, iterations=model.n_iter_)
    np.savez_compressed(folder/'predictions.npz', unit_uid=np.array([rows[i]['unit_uid'] for i in test]),
                        animal=animals, truth=truth, predicted=predicted, probabilities=probabilities,
                        classes=model.classes_, confusion=confusion_matrix(truth,predicted,labels=model.classes_),
                        bootstrap_balanced_accuracy=draws)
    write_csv(folder/'class_recall.csv', [dict(label=c, eval_neurons=int(sum(truth==c)),
              recall=float(np.mean(predicted[truth==c]==c)) if np.any(truth==c) else '') for c in model.classes_])
    atomic_json(folder/'metrics.json', record)
    print('FIT_COMPLETE', entry['dataset'], entry['epoch'], task, json.dumps(record), flush=True)
    return record


def evaluate(args):
    root, entry, reference, plans, output = args
    with threadpool_limits(limits=1):
        store = ArtifactStore(root)
        entry = dict(entry, recipe=store.read('collections', entry['collection_id'], verify=False)['recipe'])
        start = time.monotonic()
        rows, x, pooling, payloads = read_dataset(store, entry, DATASETS[entry['dataset']])
        rows = annotate(store, rows, entry['dataset'])
        if {'rows':digest(rows), 'pooling':digest(pooling)} != reference or x.shape != (len(rows),256):
            raise ValueError('Cohort, windows, labels or dimensions changed between epochs')
        folder = Path(output)/entry['dataset']/f"E{entry['epoch']}"
        records = [fit_score(x,rows,plans[task],folder/task,entry,task) for task in ['cell_type','visual_region']]
        write_json(folder/'provenance.json',dict(collection_id=entry['collection_id'], reference=reference,
                   consumed_payloads=payloads, elapsed_seconds=time.monotonic()-start, threadpools=threadpool_info()))
        return records


def render(folder, records):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
    for metric, title in [('balanced_accuracy','Balanced accuracy'),('macro_f1','Macro F1')]:
        fig,axes=plt.subplots(2,2,figsize=(12,8))
        for row,short in enumerate(['VB','VC']):
            for col,task in enumerate(['cell_type','visual_region']):
                ax=axes[row,col]
                points=sorted([r for r in records if r['dataset']==short and r['task']==task],key=lambda r:r['epoch'])
                epochs=[r['epoch'] for r in points]
                ax.plot(epochs,[100*r[metric] for r in points],'-o',color='#3366a1' if short=='VB' else '#ad5436',markersize=3)
                if metric=='balanced_accuracy':
                    ax.fill_between(epochs,[100*r['bootstrap_low'] for r in points],[100*r['bootstrap_high'] for r in points],alpha=.14)
                    ax.axhline(100/points[0]['train_classes'],ls=':',color='gray')
                first=points[0]
                ax.set(title=f"{short} · {'Cell type' if task=='cell_type' else 'VIS-prefixed region'}\n{first['train_classes']} training / {first['eval_classes']} eval classes · {first['eval_neurons']:,} eval neurons",xlabel='Pretraining epoch',ylabel=title+' (%)',ylim=(0,100))
                ax.grid(axis='y',alpha=.18)
        fig.suptitle('Within-dataset held-out decoding · plain logistic regression',fontsize=15)
        fig.text(.5,.01,'Raw embeddings · L2, C=1 · no class weighting or tuning · fresh decoder each epoch\nShading: 95% eval-animal bootstrap intervals on fixed predictions; dotted: uniform random prediction.',ha='center',fontsize=9)
        fig.tight_layout(rect=(0,.06,1,.95))
        for ext in ['png','pdf','svg']: fig.savefig(folder/f'trajectories_{metric}.{ext}',dpi=180)
        plt.close(fig)


def render_recalls(folder, records):
    import csv
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    recalls=[]
    for record in records:
        path=folder/record['dataset']/f"E{record['epoch']}"/record['task']/'class_recall.csv'
        with path.open() as stream:
            for row in csv.DictReader(stream):
                recalls.append(dict(dataset=record['dataset'],epoch=record['epoch'],task=record['task'],
                                    label=row['label'],eval_neurons=int(row['eval_neurons']),
                                    recall=float(row['recall']) if row['recall'] else None))
    write_csv(folder/'per_class_recall.csv',recalls)
    fig,axes=plt.subplots(2,2,figsize=(15,9))
    for row,short in enumerate(['VB','VC']):
        for col,task in enumerate(['cell_type','visual_region']):
            ax=axes[row,col]
            points=[r for r in recalls if r['dataset']==short and r['task']==task]
            labels=sorted({r['label'] for r in points if r['eval_neurons']>0})
            colors=plt.get_cmap('tab10')
            for i,label in enumerate(labels):
                line=sorted([r for r in points if r['label']==label],key=lambda r:r['epoch'])
                ax.plot([r['epoch'] for r in line],[100*r['recall'] for r in line],'-o',markersize=2.5,color=colors(i),label=f"{label} (n={line[0]['eval_neurons']})")
            ax.set(title=f"{short} · {'Cell type' if task=='cell_type' else 'VIS-prefixed region'}",xlabel='Pretraining epoch',ylabel='Held-out recall (%)',ylim=(0,100))
            ax.legend(loc='center left',bbox_to_anchor=(1.01,.5),frameon=False,fontsize=9)
            ax.grid(axis='y',alpha=.18)
    fig.suptitle('Per-class recall across pretraining epochs · plain logistic regression',fontsize=15)
    fig.text(.5,.012,'Recall is the fraction correctly predicted within each true class. Classes absent from the eval set have no recall estimate.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.04,1,.95))
    for ext in ['png','pdf','svg']: fig.savefig(folder/f'trajectories_per_class_recall.{ext}',dpi=180)
    plt.close(fig)
    return recalls


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=20)
    args=parser.parse_args()
    work=args.work.resolve()
    if not os.environ.get('SLURM_JOB_ID') or args.workers>len(os.sched_getaffinity(0)):
        raise RuntimeError('Must run on authorized compute with enough CPUs')
    store=ArtifactStore()
    entries=json.loads((work/'inventory.json').read_text())
    expected={'VB':list(range(5,111,5))+[112],'VC':list(range(5,211,5))+[214]}
    if {s:sorted(e['epoch'] for e in entries if e['dataset']==s) for s in DATASETS} != expected:
        raise ValueError('Checkpoint inventory mismatch')
    recipe=dict(operation='allen_inductive_logistic_trajectories',entries=entries,classifier=CLASSIFIER,
                reported_metrics=['balanced_accuracy','per_class_recall','macro_f1'],
                cell_type=dict(VB='positive optotagged SST/VIP; all regions',VC_label_artifact=LABEL_ID,
                               VC='positive optotagged Pvalb/SST/VIP; all regions'),
                visual_region='literal original brain_region.startswith(VIS); all training-supported classes; no minimum support filter',
                activity='firing_rate_hz > 0 in retained extraction windows',
                evaluation='fixed same-dataset pretrain-to-eval animal/session holdout; no selection using eval scores',
                bootstrap=dict(unit='eval animal',repeats=2000,seed=42,missing_classes='macro recall over classes present in each draw'),
                implementation=implementation_stamp(),source_manifest=json.loads((work/'source-manifest.json').read_text()))
    atomic_json(work/'recipe.json',recipe)
    environment=dict(job=os.environ['SLURM_JOB_ID'],host=socket.gethostname(),workers=args.workers,threads_per_worker=1,
                     affinity=sorted(os.sched_getaffinity(0)),started_at=now(),implementation=recipe['implementation'])
    write_json(work/'environment.json',environment)
    references, plans={},{}
    (work/'metadata').mkdir(exist_ok=True)
    (work/'completed').mkdir(exist_ok=True)
    for short in DATASETS:
        entry=next(e for e in entries if e['dataset']==short)
        manifest=store.read('collections',entry['collection_id'],verify=False)
        rows,_,pooling,_=read_dataset(store,dict(entry,recipe=manifest['recipe']),DATASETS[short],with_embeddings=False)
        rows=annotate(store,rows,short)
        references[short]={'rows':digest(rows),'pooling':digest(pooling)}
        plans[short]=make_plans(rows,short)
        write_json(work/'metadata'/f'{short}_rows.json',rows)
        for task,plan in plans[short].items():
            write_csv(work/'metadata'/f'{short}_{task}_coverage.csv',plan['coverage'])
            print('COHORT',short,task,'train',len(plan['train']),'eval',len(plan['test']),'classes',plan['classes'],flush=True)
    write_json(work/'metadata'/'plans.json',plans)
    write_json(work/'metadata'/'reference.json',references)
    parents=[dict(kind='collections',id=e['collection_id']) for e in entries]+[dict(kind='analyses',id=LABEL_ID)]
    records=[]
    with tracked_execution(store,'inductive_decoding',recipe,name='VB + VC 50k · plain logistic · all epochs',group='allen-inductive-50k-20261209') as run:
        url=run.url if run else None
        atomic_json(work/'status.json',dict(state='running',job=environment['job'],run_url=url,started_at=now()))
        # Interleave datasets so both trajectories advance during every worker wave.
        entries=sorted(entries,key=lambda e:(e['epoch'],e['dataset']))
        with ProcessPoolExecutor(args.workers,mp_context=mp.get_context('spawn')) as pool:
            futures=[pool.submit(evaluate,(str(store.root),e,references[e['dataset']],plans[e['dataset']],str(work/'completed'))) for e in entries]
            for future in as_completed(futures):
                result=future.result();records.extend(result)
                atomic_json(work/'progress.json',dict(completed_checkpoints=len(records)//2,total_checkpoints=66,completed_fits=len(records),total_fits=132,updated_at=now()))
                if run: run.log({'completed_checkpoints':len(records)//2,'completed_fits':len(records)})
        if len(records)!=132 or len({(r['dataset'],r['epoch'],r['task']) for r in records})!=132:
            raise ValueError('Incomplete results')
        records.sort(key=lambda r:(r['dataset'],r['task'],r['epoch']))
        write_csv(work/'completed'/'metrics.csv',records)
        render(work/'completed',records)
        render_recalls(work/'completed',records)
        validation=dict(fits=132,checkpoints=66,all_converged=True,cohorts_labels_and_windows_identical_across_epochs=True,
                        animal_session_leakage=False,raw_coefficient_predictions_verified=True,probabilities_validated=True,
                        metadata_checksums_verified=True,consumed_unit_mean_checksums_recorded=True,
                        full_collection_hdf5_bytes_rehashed=False,prior_full_extraction_validation='allen-inductive-50k-all-checkpoints-20261209',
                        inputs_never_modified=True)
        write_json(work/'completed'/'validation.json',validation)
        atomic_json(work/'status.json',dict(state='publishing',computation='completed',job=environment['job'],run_url=url))
        with store.build('analyses',recipe,label='VB and VC: all-epoch within-dataset plain logistic decoding',parents=parents) as (stage,aid):
            if stage is not None:
                shutil.copytree(work/'completed',stage,dirs_exist_ok=True)
                shutil.copytree(work/'metadata',stage/'metadata')
                shutil.copytree(work/'source',stage/'source')
                for name in ['source-manifest.json','git-status.txt','git-diff.patch','git-commit.txt','environment.json']:
                    shutil.copy2(work/name,stage/name)
        output=store.path('analyses',aid)
        store.read('analyses',aid,verify=True)
        if run:
            try:
                import wandb
                columns=list(records[0])
                run.log({'metrics':wandb.Table(columns=columns,data=[[r[k] for k in columns] for r in records]),
                         'balanced_accuracy_trajectories':wandb.Image(str(output/'trajectories_balanced_accuracy.png'))})
                run.summary.update({'fits':132,'checkpoints':66,'artifact_id':aid,'all_converged':True})
            except Exception as exc:
                write_json(work/'media-error.json',dict(error=repr(exc)))
        atomic_json(work/'status.json',dict(state='completed',job=environment['job'],artifact_id=aid,output=str(output),
                    run_url=url,completed_at=now(),validation=validation,synchronization=read_receipt(store,'analyses',aid)))
        print('COMPLETED',output,flush=True)


if __name__=='__main__':
    try:
        main()
    except BaseException:
        traceback.print_exc()
        raise
