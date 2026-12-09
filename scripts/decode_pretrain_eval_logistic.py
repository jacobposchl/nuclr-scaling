"""Fixed balanced logistic probes on the original all-region VB cell-type split."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import time
import warnings

import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, recall_score, roc_auc_score

from scripts.compare_vb_joint_spaces import PARENT, load
from scripts.decode_pretrain_eval_cell_types import TYPES, EPOCHS, make_cohorts, write_csv
from scripts.compare_e10_cell_types import bootstrap_scores
from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json

PARAMETERS = dict(solver='newton-cg', C=1.0, max_iter=1000, class_weight='balanced')


def fit_logistic(train_x, train_y, query_x):
    """No eval labels enter fitting; preserve the original raw feature scale."""
    train_x = np.asarray(train_x, dtype=np.float64)
    query_x = np.asarray(query_x, dtype=np.float64)
    if set(train_y) != set(TYPES):
        raise ValueError('Both SST and VIP training labels required')
    if not np.isfinite(train_x).all() or not np.isfinite(query_x).all():
        raise ValueError('Nonfinite embeddings')
    model = LogisticRegression(**PARAMETERS)
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        model.fit(train_x, train_y)
    np.testing.assert_array_equal(model.classes_, TYPES)
    if np.max(model.n_iter_) >= PARAMETERS['max_iter']:
        raise RuntimeError('Iteration limit reached')
    return model, model.predict(query_x)


def evaluate(task):
    root, entry, reference, destination = task
    store = ArtifactStore(root)
    rows, x, payloads = load(store, entry, reference)
    cohort = make_cohorts(rows)['all_regions']
    x = x[cohort['indices']]
    train = cohort['splits']=='pretrain'
    y, groups = cohort['labels'], cohort['animals']
    model, predictions = fit_logistic(x[train],y[train],x[~train])
    unit_ids = np.array([r['unit_uid'] for r in cohort['records']])
    source = store.path('analyses',PARENT)/'all_regions'/entry['label']
    with np.load(source/'predictions.npz',allow_pickle=False) as old:
        for key, expected in (('labels',y[~train]),('animal',groups[~train]),('unit_uid',unit_ids[~train])):
            np.testing.assert_array_equal(old[key],expected)
        lda_predictions = old['predictions'].copy()
    with np.load(source/'decoder.npz',allow_pickle=False) as head:
        reproduced = np.array(TYPES)[((x[~train]@head['coef'][0]+head['intercept'][0])>0).astype(int)]
        np.testing.assert_array_equal(reproduced,lda_predictions)
    intervals, differences = bootstrap_scores(y[~train],groups[~train],dict(LDA=lda_predictions,Logistic=predictions))
    scores = model.decision_function(x[~train])
    recalls = recall_score(y[~train],predictions,labels=TYPES,average=None)
    lda_ba = float(balanced_accuracy_score(y[~train],lda_predictions))
    ba = float(balanced_accuracy_score(y[~train],predictions))
    record = dict(variant=entry['variant'],epoch=entry['epoch'],model=entry['label'],dimensions=x.shape[1],
        train_neurons=int(train.sum()),train_animals=len(set(groups[train])),
        eval_neurons=int((~train).sum()),eval_animals=len(set(groups[~train])),
        balanced_accuracy=ba,lda_balanced_accuracy=lda_ba,delta_lda=ba-lda_ba,
        bootstrap_low=intervals['Logistic'][0],bootstrap_high=intervals['Logistic'][1],
        delta_bootstrap_low=differences[0]['bootstrap_low'],delta_bootstrap_high=differences[0]['bootstrap_high'],
        sst_recall=float(recalls[0]),vip_recall=float(recalls[1]),
        roc_auc=float(roc_auc_score(y[~train]=='Vip',scores)),iterations=int(model.n_iter_[0]),converged=True,
        train_mean_norm=float(np.mean(np.linalg.norm(x[train],axis=1))))
    folder = Path(destination)/entry['label']; folder.mkdir()
    np.savez_compressed(folder/'predictions.npz',unit_uid=unit_ids[~train],labels=y[~train],animal=groups[~train],
        predictions=predictions,lda_predictions=lda_predictions,probabilities=model.predict_proba(x[~train]),
        decision_scores=scores,confusion_counts=confusion_matrix(y[~train],predictions,labels=TYPES),classes=model.classes_)
    np.savez_compressed(folder/'decoder.npz',coef=model.coef_,intercept=model.intercept_,classes=model.classes_,n_iter=model.n_iter_)
    np.testing.assert_array_equal(predictions,np.array(TYPES)[((x[~train]@model.coef_[0]+model.intercept_[0])>0).astype(int)])
    write_json(folder/'provenance.json',dict(entry=entry,payloads=payloads,sklearn_version=sklearn.__version__,
        effective_parameters=model.get_params(),train_class_counts={c:int(np.sum(y[train]==c)) for c in TYPES},
        train_class_weights={c:float(train.sum()/(2*np.sum(y[train]==c))) for c in TYPES},
        preprocessing='None: raw full-dimensional embeddings; no PCA, scaling, oversampling, or eval adaptation'))
    write_json(folder/'metrics.json',record)
    print(f'COMPLETED {entry["label"]}: LR={ba:.4f} LDA={lda_ba:.4f} iterations={model.n_iter_[0]}',flush=True)
    return record


def render(stage,metrics):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(13,5.5))
    for variant,color in (('Joint 42M','#2878b5'),('VB-only 10.5M','#d88b25'),('IBL-only 10.5M','#7b5ca5')):
        records=sorted([r for r in metrics if r['variant']==variant],key=lambda r:r['epoch'])
        axes[0].plot(EPOCHS,[100*r['balanced_accuracy'] for r in records],'-o',color=color,label=variant+' logistic')
        axes[0].plot(EPOCHS,[100*r['lda_balanced_accuracy'] for r in records],'--',color=color,label=variant+' LDA')
        axes[1].plot(EPOCHS,[100*r['delta_lda'] for r in records],'-o',color=color,label=variant)
        axes[1].fill_between(EPOCHS,[100*r['delta_bootstrap_low'] for r in records],
                            [100*r['delta_bootstrap_high'] for r in records],color=color,alpha=.12)
    axes[0].set(title='Same embeddings and animals, different probe',ylabel='Eval balanced accuracy (%)',ylim=(45,100))
    axes[0].axhline(50,color='#999999',ls=':'); axes[0].legend(fontsize=8)
    axes[1].set(title='Logistic regression minus original LDA',ylabel='Change in balanced accuracy (percentage points)')
    axes[1].axhline(0,color='#999999',ls=':'); axes[1].legend(fontsize=8)
    for ax in axes:
        ax.set(xlabel='Pretraining epoch',xticks=EPOCHS); ax.grid(axis='y',alpha=.2)
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('All-region VB SST/VIP: balanced logistic regression, C=1, newton-cg',fontsize=14)
    fig.text(.5,.015,'Train: 1,190 labeled neurons / 27 animals. Eval: 212 neurons / 5 held-out animals. Raw full embeddings.\n'
             'No hyperparameter tuning or eval adaptation. Shading: paired 95% animal-bootstrap intervals, conditional on fitted heads.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.09,1,.94))
    for ext in ('png','pdf','svg'): fig.savefig(stage/f'logistic_vs_lda.{ext}',dpi=180)
    plt.close(fig)


def run(args):
    started=time.monotonic(); store=ArtifactStore(args.store)
    parent=store.read('analyses',PARENT,verify=True)
    entries=parent['recipe']['models']
    if len(entries)!=18: raise ValueError('Expected eighteen checkpoints')
    recipe=dict(operation='pretrain_eval_balanced_logistic_v1',parent=PARENT,models=entries,parameters=PARAMETERS,
        preprocessing='None; raw full-dimensional embeddings, original all-region positive-rate optotagged SST/VIP cohort',
        protocol='Fit all labeled pretrain neurons; fixed held-out eval animals; no tuning or adaptation; balanced class weights from training counts only',
        uncertainty='2000 paired animal-bootstrap draws within cell type; fixed fitted heads',
        runner_sha256=file_digest(__file__),sklearn_version=sklearn.__version__,implementation=implementation_stamp())
    with store.build('analyses',recipe,'Fixed balanced logistic regression versus original LDA',[dict(kind='analyses',id=PARENT)]) as (stage,aid):
        if stage is not None:
            shutil.copyfile(__file__,stage/'runner.py'); metrics=[]
            with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn')) as pool:
                futures=[pool.submit(evaluate,(str(store.root),entry,parent['recipe']['reference'],str(stage))) for entry in entries]
                for future in as_completed(futures):
                    metrics.append(future.result())
                    write_json(args.work/'status.json',dict(state='running',completed_checkpoints=len(metrics),total_checkpoints=18))
            metrics.sort(key=lambda r:(r['variant'],r['epoch']))
            write_csv(stage/'metrics.csv',metrics); render(stage,metrics)
            write_json(stage/'index.json',dict(checkpoints=18,parameters=PARAMETERS,
                caveats=['Fixed C=1 is scale dependent; features are not standardized.',
                         'Same previously inspected eval set; analysis is exploratory.',
                         'Only five labeled eval animals, including two VIP animals and fourteen VIP neurons.',
                         'One encoder seed per variant; model size and pretraining datasets differ.',
                         'Default L2 logistic regression is a linear probe; performance is not a bound on all possible decoders.']))
    store.read('analyses',aid,verify=True)
    shutil.copytree(store.path('analyses',aid),args.export,dirs_exist_ok=True)
    result=dict(state='completed',analysis_id=aid,completed_checkpoints=18,elapsed_seconds=time.monotonic()-started,export=str(args.export))
    for path in (args.work/'status.json',args.work/'completed.json',args.export/'completed.json'): write_json(path,result)
    print(json.dumps(result),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('store','work','export'): parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'): parser.error('Authorized compute step required')
    if not 1<=args.workers<=int(os.environ.get('SLURM_CPUS_PER_TASK','1')): parser.error('CPU budget exceeded')
    args.work.mkdir(parents=True,exist_ok=True)
    write_json(args.work/'status.json',dict(state='running',completed_checkpoints=0,total_checkpoints=18))
    try: run(args)
    except Exception as error:
        write_json(args.work/'status.json',dict(state='failed',error=f'{type(error).__name__}: {error}')); raise


if __name__=='__main__': main()
