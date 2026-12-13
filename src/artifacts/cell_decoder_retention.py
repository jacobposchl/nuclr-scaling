"""Cell-type decoder retention curves on matched, unseen evaluation animals."""

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score

from .collections import load_unit_means
from .newton_epoch_decoding import fit_logistic
from .store import ArtifactStore, digest, file_digest, write_json
from .vb_pretrain_epoch_decoding import write_table
from .vc_region_decoding import verify_pooling


def analyze(collections_path, reference, output, epochs):
    output, reference = Path(output), Path(reference)
    if output.exists():
        raise ValueError('Choose a new output directory')
    entries = {r['epoch']: r for r in json.loads(Path(collections_path).read_text())}
    store = ArtifactStore()
    matrices, models, identity = {}, {}, None
    for epoch in epochs:
        entry = entries[epoch]
        verify_pooling(store, entries[epochs[0]]['collection_id'], entry['collection_id'], dataset=None)
        x, rows = load_unit_means(store, [entry['collection_id']], max_rows=10000,
            row_filter=lambda r: r['cell_type'] in {'Sst', 'Vip'} and r['firing_rate_hz'] > 0)
        for row in rows:
            row.pop('collection_id')
        if identity is not None and digest(rows) != identity:
            raise ValueError('Neuron identity, order, or metadata differs across epochs')
        identity = digest(rows)
        labels = np.array([r['cell_type'] for r in rows])
        train = np.array([r['split'] == 'pretrain' for r in rows])
        test = np.array([r['split'] == 'eval' for r in rows])
        animals = np.array([r['subject_uid'] for r in rows])
        if not np.all(train | test) or set(animals[train]) & set(animals[test]):
            raise ValueError('Invalid animal split')
        models[epoch] = fit_logistic(x[train], labels[train])
        matrices[epoch] = x[test].astype(float)
    with (reference/'predictions.csv').open() as stream:
        previous = {(int(r['epoch']),r['method'],r['unit_uid']): r['prediction'] for r in csv.DictReader(stream)}
    metrics, predictions = [], []
    selected_rows = [r for r, keep in zip(rows,test) if keep]
    truth = labels[test]
    for epoch in epochs:
        methods = [('refit',epoch)] + [(f'frozen_e{source}',source) for source in epochs if source <= epoch]
        for method,source in methods:
            predicted = models[source].predict(matrices[epoch])
            score = float(balanced_accuracy_score(truth,predicted))
            metrics.append(dict(epoch=epoch,method=method,decoder_epoch=source,balanced_accuracy=score,
                                neurons=len(truth),animals=len(set(animals[test]))))
            for row,prediction in zip(selected_rows,predicted):
                key = epoch,method,row['unit_uid']
                if method in ('refit','frozen_e5','frozen_e10') and previous[key] != prediction:
                    raise ValueError('Previously computed predictions changed')
                predictions.append(dict(epoch=epoch,method=method,decoder_epoch=source,
                    unit_uid=row['unit_uid'],animal=row['subject_uid'],true_label=row['cell_type'],prediction=prediction))
            print(f'E{epoch} {method}: {100*score:.2f}%',flush=True)
    output.mkdir(parents=True)
    write_table(output/'metrics.csv',metrics)
    write_table(output/'predictions.csv',predictions)
    write_json(output/'provenance.json',dict(collections=[entries[e] for e in epochs],epochs=epochs,
        protocol='Newton-CG logistic regression; L2 C=1; balanced class weights; raw embeddings; fitted on pretraining animals only',
        retention='Freeze weights and intercept; show only source epoch and later embedding checkpoints',
        metadata_identity=identity,reference_predictions_sha256=file_digest(reference/'predictions.csv')))
    render(output,metrics,epochs)


def render(output,metrics,epochs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator
    fig,ax=plt.subplots(figsize=(10,5.7),layout='constrained')
    refit=[r for r in metrics if r['method']=='refit']
    ax.plot([r['epoch'] for r in refit],[100*r['balanced_accuracy'] for r in refit],
            'o-',color='#777777',linewidth=2.8,markersize=6,label='Refit decoder',zorder=2)
    colors=['#0072B2','#E69F00','#009E73','#CC79A7','#D55E00','#6A3D9A']
    for source,color in zip(epochs,colors):
        table=[r for r in metrics if r['method']==f'frozen_e{source}']
        ax.plot([r['epoch'] for r in table],[100*r['balanced_accuracy'] for r in table],
                color=color,linewidth=2,marker='D' if len(table)==1 else 'o',
                markerfacecolor='none' if len(table)==1 else color,
                markeredgewidth=2 if len(table)==1 else 1,markersize=9 if len(table)==1 else 5,
                label=f'Retain E{source}',zorder=3)
    values=[100*r['balanced_accuracy'] for r in metrics]
    ax.set(xlabel='Embedding checkpoint epoch',ylabel='Balanced accuracy (%)',
           title='Cell-type decoding · logistic regression · unseen animals',xticks=epochs,
           xlim=(3,52),ylim=(np.floor(min(values)-2),np.ceil(max(values)+2)))
    ax.yaxis.set_major_locator(MultipleLocator(5))
    ax.grid(axis='y',alpha=.18)
    ax.spines[['top','right']].set_visible(False)
    ax.legend(frameon=False,loc='upper left',bbox_to_anchor=(1.01,1))
    fig.savefig(Path(output)/'cell_decoder_retention.png',dpi=220,facecolor='white')
    plt.close(fig)
