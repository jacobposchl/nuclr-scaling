"""Held-out class covariance diagnostics in training-defined directions."""

import csv
import json
from pathlib import Path

import numpy as np

from .collections import load_unit_means
from .region_probe_directions import fit_region_readout
from .store import ArtifactStore, digest, file_digest, implementation_stamp, write_json
from .vb_pretrain_epoch_decoding import write_table
from .vc_region_decoding import verify_pooling


def covariance_samples(values, groups, draws):
    """Unbiased pooled neuron covariance after resampling whole animals."""
    animals = np.unique(groups)
    counts = np.array([np.sum(groups == animal) for animal in animals])
    sums = np.array([values[groups == animal].sum(axis=0) for animal in animals])
    products = np.array([values[groups == animal].T @ values[groups == animal] for animal in animals])
    weights = np.vstack([np.ones(len(animals), dtype=int), draws])
    n = weights @ counts
    total = weights @ sums
    cross = np.einsum('ba,aij->bij', weights, products)
    if np.any(n <= 1):
        raise ValueError('Insufficient observations for a covariance')
    cov = (cross - np.einsum('bi,bj->bij', total, total)/n[:,None,None])/(n[:,None,None]-1)
    return (cov + cov.transpose(0,2,1))/2


def covariance_metrics(sst, vip):
    sst_trace, vip_trace = np.trace(sst,axis1=1,axis2=2), np.trace(vip,axis1=1,axis2=2)
    if np.any(sst_trace <= 0) or np.any(vip_trace <= 0):
        raise ValueError('Nonpositive projected variance')
    norm = lambda x: np.linalg.norm(x,axis=(1,2))
    a, b = sst/sst_trace[:,None,None], vip/vip_trace[:,None,None]
    return dict(variance_ratio=vip_trace/sst_trace,
                covariance_difference=norm(vip-sst)/norm((vip+sst)/2),
                shape_difference=norm(b-a)/norm((a+b)/2))


def training_directions(x, labels):
    classes=np.unique(labels)
    model=fit_region_readout(x.astype(float),labels,classes)
    covariance=sum(np.cov(x[labels==label].astype(float),rowvar=False,ddof=1) for label in classes)/len(classes)
    eigenvalues,basis=np.linalg.eigh(covariance)
    order=np.argsort(eigenvalues)[::-1]
    eigenvalues,basis=eigenvalues[order],basis[:,order]
    if eigenvalues[4] <= 0:
        raise ValueError('Training covariance has fewer than five positive directions')
    readout=model.coef_[0]/np.linalg.norm(model.coef_[0])
    # Common within-class PCA axes; whitening uses training variances only.
    return readout,basis[:,:5]/np.sqrt(eigenvalues[:5]),eigenvalues


def analyze(config):
    output=Path(config['output'])
    if output.exists():
        raise ValueError('Choose a new output directory')
    entries=sorted(json.loads(Path(config['collections']).read_text()),key=lambda r:r['epoch'])
    store=ArtifactStore(config['store'])
    matrices,readouts,subspaces,eigenvalues={}, {}, {}, {}
    identity=None
    for entry in entries:
        epoch=entry['epoch']
        verify_pooling(store,entries[0]['collection_id'],entry['collection_id'],dataset=None)
        x,rows=load_unit_means(store,[entry['collection_id']],max_rows=10000,
            row_filter=lambda r:r['cell_type'] in {'Sst','Vip'} and r['firing_rate_hz']>0)
        for row in rows: row.pop('collection_id')
        if identity is not None and digest(rows)!=identity:
            raise ValueError('Neuron identity/order/metadata changed')
        identity=digest(rows)
        labels=np.array([r['cell_type'] for r in rows]); groups=np.array([r['subject_uid'] for r in rows])
        train=np.array([r['split']=='pretrain' for r in rows]); test=np.array([r['split']=='eval' for r in rows])
        if not np.all(train|test) or set(groups[train])&set(groups[test]):
            raise ValueError('Invalid animal partitions')
        readouts[epoch],subspaces[epoch],eigenvalues[epoch]=training_directions(x[train],labels[train])
        matrices[epoch]=x[test].astype(float)
    labels,groups=labels[test],groups[test]
    rng=np.random.default_rng(config['seed'])
    draws={}
    cohort=[]
    for label in ('Sst','Vip'):
        animals=np.unique(groups[labels==label]); count=len(animals)
        draws[label]=rng.multinomial(count,np.full(count,1/count),size=config['bootstrap_draws'])
        for animal in animals:
            cohort.append(dict(label=label,animal=animal,neurons=int(np.sum((groups==animal)&(labels==label)))))
    records,per_animal,cache,covariances=[],[],{},{}
    for epoch,x in matrices.items():
        projections=[('readout',method,1,readouts[source][:,None]) for method,source in
                     [('refit_lda',epoch),('frozen_e5_lda',5),('frozen_e10_lda',10)]]
        projections += [('subspace',method,rank,subspaces[source][:,:rank])
                        for method,source in [('epoch_pca',epoch),('frozen_e5_pca',5)] for rank in config['ranks']]
        for kind,method,rank,basis in projections:
            z=x@basis
            class_cov={label:covariance_samples(z[labels==label],groups[labels==label],draws[label]) for label in ('Sst','Vip')}
            stats=covariance_metrics(class_cov['Sst'],class_cov['Vip'])
            for label in ('Sst','Vip'):
                covariances[f'e{epoch}_{method}_k{rank}_{label}']=class_cov[label][0]
            for metric,values in stats.items():
                if kind=='readout' and metric!='variance_ratio': continue
                low,high=np.quantile(values[1:],[.025,.975])
                records.append(dict(epoch=epoch,kind=kind,method=method,rank=rank,metric=metric,
                                    value=float(values[0]),bootstrap_low=float(low),bootstrap_high=float(high)))
                cache[kind,method,rank,metric,epoch]=values
            if kind=='readout':
                for label in ('Sst','Vip'):
                    for animal in np.unique(groups[labels==label]):
                        values=z[(labels==label)&(groups==animal),0]
                        per_animal.append(dict(epoch=epoch,method=method,label=label,animal=animal,
                            neurons=len(values),mean=float(values.mean()),variance=float(values.var(ddof=1)) if len(values)>1 else ''))
            print(f"E{epoch} {method} k={rank}: VIP/SST variance {stats['variance_ratio'][0]:.3f}"+
                  (f", covariance difference {stats['covariance_difference'][0]:.3f}" if kind=='subspace' else ''),flush=True)
    differences=[]
    first=entries[0]['epoch']
    for (kind,method,rank,metric,epoch),values in cache.items():
        if epoch==first: continue
        base=cache[kind,method,rank,metric,first]
        change=np.log2(values/base) if metric=='variance_ratio' else values-base
        low,high=np.quantile(change[1:],[.025,.975])
        differences.append(dict(epoch=epoch,reference_epoch=first,kind=kind,method=method,rank=rank,metric=metric,
            change_scale='log2_ratio' if metric=='variance_ratio' else 'difference',change=float(change[0]),
            bootstrap_low=float(low),bootstrap_high=float(high)))
    output.mkdir(parents=True)
    for name,table in [('metrics',records),('epoch_changes',differences),('animal_readout_variances',per_animal),('cohort',cohort)]:
        write_table(output/f'{name}.csv',table)
    np.savez_compressed(output/'projected_covariances.npz',**covariances)
    np.savez_compressed(output/'training_directions.npz',**{f'readout_e{e}':v for e,v in readouts.items()},
                        **{f'whitened_pca_e{e}':v for e,v in subspaces.items()},
                        **{f'within_class_eigenvalues_e{e}':v for e,v in eigenvalues.items()})
    write_json(output/'provenance.json',dict(config=config,collections=entries,metadata_identity=identity,
        implementation=implementation_stamp(),runner_sha256=file_digest(__file__),
        readout='Equal-prior auto-shrinkage LDA on pretraining animals; unit-norm coefficient direction',
        subspace='PCA of equally weighted class-centered sample covariances on pretraining animals; divide by square roots of training eigenvalues',
        evaluation='Center each evaluation class by its own mean; unbiased neuron covariance; no eval fitting of projection',
        covariance_difference='Frobenius(VIP-SST)/Frobenius((VIP+SST)/2); zero iff projected covariance matrices agree',
        shape_difference='Same relative difference after separately normalizing each covariance to unit trace',
        bootstrap='Whole animals resampled independently within each cell type; same resamples across epochs/methods; projections fixed',
        caveats=['VIP: two evaluation animals; SST: three. Intervals have very limited cluster support and exclude direction-fitting uncertainty.',
                 'Covariance distance is positively biased by finite samples; a nonzero value alone does not reject equal population covariance.',
                 'Class and animal effects are confounded; this measures observed class-conditional clouds.',
                 'Low-dimensional comparisons cannot establish equality of full 256-dimensional covariances.']))
    render(output,records,config['primary_rank'])


def render(output,records,rank):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    colors=['#555555','#0072B2','#E69F00']
    for method,label,color in zip(('refit_lda','frozen_e5_lda','frozen_e10_lda'),('Refitted LDA direction','Frozen E5 direction','Frozen E10 direction'),colors):
        table=[r for r in records if r['kind']=='readout' and r['method']==method]
        epochs=[r['epoch'] for r in table]
        axes[0].plot(epochs,[r['value'] for r in table],'o-',color=color,label=label)
        axes[0].fill_between(epochs,[r['bootstrap_low'] for r in table],[r['bootstrap_high'] for r in table],color=color,alpha=.1)
    axes[0].axhline(1,color='#999999',linestyle=':');axes[0].set(yscale='log',ylabel='VIP / SST variance',title='Variance along cell-type readout')
    for method,label,color in [('epoch_pca','Epoch-specific PCA','#0072B2'),('frozen_e5_pca','Frozen E5 PCA','#E69F00')]:
        table=[r for r in records if r['kind']=='subspace' and r['method']==method and r['rank']==rank and r['metric']=='covariance_difference']
        epochs=[r['epoch'] for r in table]
        axes[1].plot(epochs,[r['value'] for r in table],'o-',color=color,label=label)
        axes[1].fill_between(epochs,[r['bootstrap_low'] for r in table],[r['bootstrap_high'] for r in table],color=color,alpha=.12)
    axes[1].set(title=f'Covariance difference in {rank} dimensions',ylabel='Relative covariance difference',ylim=(0,2))
    for ax in axes:
        ax.set(xlabel='Embedding checkpoint epoch',xticks=list(range(5,51,5)))
        ax.spines[['top','right']].set_visible(False);ax.legend(fontsize=8)
    fig.savefig(Path(output)/'covariance_epochs.png',dpi=220);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for method,style in [('epoch_pca','-'),('frozen_e5_pca','--')]:
        for k,color in zip((2,3,5),('#0072B2','#009E73','#CC79A7')):
            for ax,metric in zip(axes,('variance_ratio','shape_difference')):
                table=[r for r in records if r['kind']=='subspace' and r['method']==method and r['rank']==k and r['metric']==metric]
                ax.plot([r['epoch'] for r in table],[r['value'] for r in table],color=color,linestyle=style,label=f"{k}D · {'epoch PCA' if method=='epoch_pca' else 'E5 PCA'}")
    axes[0].axhline(1,color='#999999',linestyle=':');axes[0].set(title='Total projected variance',ylabel='VIP / SST trace',yscale='log')
    axes[1].set(title='Covariance shape after removing scale',ylabel='Relative shape difference',ylim=(0,2))
    for ax in axes:
        ax.set(xlabel='Embedding checkpoint epoch');ax.spines[['top','right']].set_visible(False);ax.legend(fontsize=8)
    fig.savefig(Path(output)/'covariance_rank_sensitivity.png',dpi=220);plt.close(fig)
