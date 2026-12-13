"""Native full-dimensional class covariances and neuron-subsampling stability."""

import json
from pathlib import Path

import numpy as np

from .collections import load_unit_means
from .store import ArtifactStore, digest, implementation_stamp, write_json
from .vb_pretrain_epoch_decoding import write_table
from .vc_region_decoding import verify_pooling


def covariance(x):
    centered=x-x.mean(axis=0)
    return centered.T@centered/(len(x)-1)


def comparison(a,b):
    norm=lambda x:np.linalg.norm(x,'fro')
    at,bt=np.trace(a),np.trace(b)
    return dict(relative_difference=norm(a-b)/norm((a+b)/2),
                covariance_cosine=float(np.sum(a*b)/(norm(a)*norm(b))),
                trace_ratio=bt/at,
                shape_difference=norm(a/at-b/bt)/norm((a/at+b/bt)/2))


def analyze(config):
    output=Path(config['output'])
    if output.exists(): raise ValueError('Choose a new output directory')
    store=ArtifactStore(config['store'])
    entries=sorted(json.loads(Path(config['collections']).read_text()),key=lambda r:r['epoch'])
    matrices={};identity=None
    for entry in entries:
        verify_pooling(store,entries[0]['collection_id'],entry['collection_id'],dataset=None)
        x,rows=load_unit_means(store,[entry['collection_id']],max_rows=10000,
            row_filter=lambda r:r['cell_type'] in {'Sst','Vip'} and r['firing_rate_hz']>0)
        for row in rows:row.pop('collection_id')
        if identity is not None and identity!=digest(rows):raise ValueError('Neuron order or metadata changed')
        identity=digest(rows);matrices[entry['epoch']]=x.astype(float)
    dimensions=x.shape[1]
    if dimensions!=256:raise ValueError('Expected full 256-dimensional embeddings')
    labels=np.array([r['cell_type'] for r in rows]);splits=np.array([r['split'] for r in rows])
    animals=np.array([r['subject_uid'] for r in rows])
    if set(animals[splits=='pretrain'])&set(animals[splits=='eval']):raise ValueError('Animal overlap')
    rng=np.random.default_rng(config['seed'])
    selections={};permutations={};counts=[]
    for split in ('pretrain','eval'):
        for label in ('Sst','Vip'):
            selected=np.flatnonzero((splits==split)&(labels==label))
            selections[split,label]=selected
            permutations[split,label]=np.stack([rng.permutation(len(selected)) for _ in range(config['repeats'])])
            counts.append(dict(split=split,label=label,neurons=len(selected),animals=len(set(animals[selected])),dimensions=dimensions,
                               maximum_sample_covariance_rank=min(len(selected)-1,dimensions)))
    full,examples,spectra={}, {}, {}
    summaries,subsamples,pairs,selection_rows=[],[],[],[]
    for split in ('pretrain','eval'):
        for label in ('Sst','Vip'):
            selected=selections[split,label]
            for size in config['example_sizes']:
                if size<=len(selected):
                    for i in selected[permutations[split,label][0,:size]]:
                        selection_rows.append(dict(split=split,label=label,sample_size=size,unit_uid=rows[i]['unit_uid'],animal=animals[i]))
        for epoch,x in matrices.items():
            data={label:x[selections[split,label]] for label in ('Sst','Vip')}
            for label,values in data.items():
                c=covariance(values);key=f'{split}_{label}_e{epoch}'
                full[key]=c
                eig=np.maximum(np.linalg.eigvalsh(c)[::-1],0);spectra[key]=eig
                summaries.append(dict(split=split,label=label,epoch=epoch,neurons=len(values),
                    trace=float(np.trace(c)),participation_rank=float(np.trace(c)**2/np.sum(c*c)),
                    empirical_rank=int(np.sum(eig>eig[0]*1e-10)),top1_fraction=float(eig[0]/eig.sum()),
                    top10_fraction=float(eig[:10].sum()/eig.sum()),top30_fraction=float(eig[:30].sum()/eig.sum())))
                for size in config['example_sizes']:
                    if size<=len(values):examples[f'{key}_n{size}']=covariance(values[permutations[split,label][0,:size]])
                sizes=sorted(set(n for n in config['sample_sizes'] if n<=len(values))|{len(values)})
                for size in sizes:
                    for repeat in range(config['repeats']):
                        part=c if size==len(values) else covariance(values[permutations[split,label][repeat,:size]])
                        distance=np.linalg.norm(part-c,'fro')/np.linalg.norm(c,'fro')
                        subsamples.append(dict(split=split,label=label,epoch=epoch,sample_size=size,repeat=repeat,
                            relative_error_to_full=float(distance),trace=float(np.trace(part)),
                            participation_rank=float(np.trace(part)**2/np.sum(part*part))))
            pairs.append(dict(split=split,epoch=epoch,sample_size=0,repeat=-1,comparison='all_available',
                              **comparison(full[f'{split}_Sst_e{epoch}'],full[f'{split}_Vip_e{epoch}'])))
            for size in config['matched_sizes']:
                if size>len(data['Vip']):continue
                for repeat in range(config['repeats']):
                    sidx=permutations[split,'Sst'][repeat];vidx=permutations[split,'Vip'][repeat]
                    a=covariance(data['Sst'][sidx[:size]]);b=covariance(data['Vip'][vidx[:size]])
                    control=covariance(data['Sst'][sidx[size:2*size]])
                    for name,other in [('SST_vs_VIP',b),('SST_vs_SST',control)]:
                        pairs.append(dict(split=split,epoch=epoch,sample_size=size,repeat=repeat,comparison=name,**comparison(a,other)))
                    if 2*size<=len(data['Vip']):
                        control=covariance(data['Vip'][vidx[size:2*size]])
                        pairs.append(dict(split=split,epoch=epoch,sample_size=size,repeat=repeat,comparison='VIP_vs_VIP',**comparison(b,control)))
            print(f'Completed {split} E{epoch}: full 256x256 covariances and {config["repeats"]} matched neuron subsamples',flush=True)
    output.mkdir(parents=True)
    for name,table in [('full_summary',summaries),('sample_size_stability',subsamples),('class_comparisons',pairs),('cohort',counts),('example_neurons',selection_rows)]:
        write_table(output/f'{name}.csv',table)
    np.savez_compressed(output/'full_covariances.npz',**full)
    np.savez_compressed(output/'example_subsample_covariances.npz',**examples)
    np.savez_compressed(output/'full_eigenvalues.npz',**spectra)
    write_json(output/'provenance.json',dict(config=config,collections=entries,metadata_identity=identity,implementation=implementation_stamp(),
        estimator='Unbiased sample covariance, each class centered by its own sample mean; all 256 native coordinates; no shrinkage, PCA, whitening, rotation, or coordinate reordering',
        resampling='Uniform neuron subsampling without replacement within class and split; nested sizes; identical selected neuron IDs across epochs; same-class comparisons use disjoint subsets',
        uncertainty='Displayed 5th–95th percentiles across neuron subsamples, conditional on these animals; not population confidence intervals',
        limitations=['All-available covariance is a finite-sample reference, not ground truth.',
                     'Empirical covariance rank cannot exceed n-1; small VIP samples cannot identify a full-rank population covariance.',
                     'Within-SST/VIP comparisons illustrate finite-sample instability; they are not a formal equal-covariance null test.',
                     'Native-coordinate covariance changes can reflect rotations as well as spectrum changes.']))
    render(output,full,examples,spectra,summaries,subsamples,pairs,counts,config)


def render_geometry_slide(reference, output):
    """Separate covariance magnitude from spectral concentration, with sample matching."""
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    reference, output = Path(reference), Path(output)
    summary = pd.read_csv(reference / 'full_summary.csv')
    subsamples = pd.read_csv(reference / 'sample_size_stability.csv')
    covariances = np.load(reference / 'full_covariances.npz', allow_pickle=False)
    # Verify the displayed summaries against the underlying full covariance matrices.
    for row in summary.itertuples():
        matrix = covariances[f'{row.split}_{row.label}_e{row.epoch}']
        np.testing.assert_allclose(row.trace, np.trace(matrix))
        np.testing.assert_allclose(row.participation_rank, np.trace(matrix)**2 / np.sum(matrix**2))
    colors = {'Sst': '#287DB5', 'Vip': '#7C5BA7'}
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 13,
                         'text.color': '#292929', 'axes.labelcolor': '#333333',
                         'xtick.color': '#505050', 'ytick.color': '#505050'}):
        fig, axes = plt.subplots(2, 2, figsize=(12, 8.6))
        fig.subplots_adjust(left=.09, right=.98, top=.83, bottom=.18, hspace=.45, wspace=.27)
        fig.suptitle('VB cell-type geometry · SST / VIP', fontsize=23, y=.97)
        plot_rows = []
        for i, (split, name) in enumerate([('pretrain', 'Pretraining animals'), ('eval', 'Held-out animals')]):
            sizes = summary.query('split == @split').groupby('label').neurons.first()
            for label in ('Sst', 'Vip'):
                table = summary.query('split == @split and label == @label').sort_values('epoch')
                for j, metric in enumerate(('trace', 'participation_rank')):
                    values = table[metric].to_numpy()
                    if metric == 'trace':
                        values = values / values[0]
                    axes[i, j].plot(table.epoch, values, color=colors[label], label=f'{label.upper()} · all neurons',
                                    linewidth=2.8, marker='o', markersize=5.5,
                                    markeredgecolor='white', markeredgewidth=.8)
                    plot_rows.extend(dict(split=split, group=label, metric=metric, epoch=int(e),
                                          value=float(v), low=float(v), high=float(v)) for e, v in zip(table.epoch, values))
            sample_size = int(sizes['Vip'])
            selected = subsamples.query('split == @split and label == "Sst" and sample_size == @sample_size')
            for j, metric in enumerate(('trace', 'participation_rank')):
                values = selected.pivot(index='epoch', columns='repeat', values=metric).sort_index()
                if metric == 'trace':
                    # The same neuron subset is tracked over epochs in every repeat.
                    values = values / values.loc[5]
                quantiles = values.quantile([.05, .5, .95], axis=1).T
                axes[i, j].plot(values.index, quantiles[.5], '--', color=colors['Sst'], alpha=.7,
                                linewidth=2, label='SST · matched VIP count')
                axes[i, j].fill_between(values.index, quantiles[.05], quantiles[.95],
                                        color=colors['Sst'], alpha=.10, linewidth=0)
                plot_rows.extend(dict(split=split, group='Sst_matched', metric=metric, epoch=int(e),
                                      value=float(row[.5]), low=float(row[.05]), high=float(row[.95]))
                                 for e, row in quantiles.iterrows())
            for j, ax in enumerate(axes[i]):
                ax.set_title(f'{name} · SST {sizes["Sst"]:,} / VIP {sizes["Vip"]}', fontsize=13, pad=12)
                ax.set(xlim=(3, 52), xticks=[5, 10, 20, 30, 40, 50],
                       xlabel='Pretraining epoch' if i == 1 else '',
                       ylabel='Total variance / E5 variance' if j == 0 else 'Effective number of directions')
                ax.set_ylim(bottom=0)
                ax.grid(axis='y', color='#E8E8E8', linewidth=1)
                ax.set_axisbelow(True)
                ax.spines[['top', 'right']].set_visible(False)
                for side in ('left', 'bottom'):
                    ax.spines[side].set_color('#B0B0B0')
                ax.tick_params(color='#B0B0B0', pad=6)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, .035),
                   ncol=3, frameon=False, fontsize=13, handlelength=2.8)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=220, facecolor='white')
        plt.close(fig)
    pd.DataFrame(plot_rows).to_csv(output.with_suffix('.csv'), index=False)


def render(output,full,examples,spectra,summaries,subsamples,pairs,counts,config):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import SymLogNorm
    plot_epochs=config['plot_epochs']
    vmax=max(np.abs(c).max() for c in (*full.values(),*examples.values()))
    norm=SymLogNorm(linthresh=vmax/1000,vmin=-vmax,vmax=vmax,base=10)
    for split in ('pretrain','eval'):
        fig,axes=plt.subplots(2,len(plot_epochs),figsize=(18,6),layout='constrained')
        for i,label in enumerate(('Sst','Vip')):
            n=next(r['neurons'] for r in counts if r['split']==split and r['label']==label)
            for j,epoch in enumerate(plot_epochs):
                ax=axes[i,j]
                im=ax.imshow(full[f'{split}_{label}_e{epoch}'],cmap='RdBu_r',norm=norm,origin='lower',extent=(.5,256.5,.5,256.5),interpolation='nearest')
                ax.set(xticks=[1,128,256],yticks=[1,128,256],title=f'E{epoch}' if i==0 else None)
                if j==0:ax.set_ylabel(f'{label.upper()} · n={n}\nEmbedding coordinate')
                if i==1:ax.set_xlabel('Embedding coordinate')
        fig.suptitle(f'Full 256 × 256 sample covariance · {"pretraining" if split=="pretrain" else "evaluation"} animals',fontsize=16)
        fig.colorbar(im,ax=axes,shrink=.8,label='Covariance (shared symmetric log scale)')
        fig.savefig(output/f'full_covariance_{split}.png',dpi=200);plt.close(fig)
        fig,axes=plt.subplots(4,4,figsize=(12,11),layout='constrained')
        for i,(epoch,label) in enumerate([(5,'Sst'),(5,'Vip'),(50,'Sst'),(50,'Vip')]):
            n=next(r['neurons'] for r in counts if r['split']==split and r['label']==label)
            for j,size in enumerate([None,14,8,4]):
                key=f'{split}_{label}_e{epoch}'
                c=full[key] if size is None else examples[f'{key}_n{size}']
                ax=axes[i,j];im=ax.imshow(c,cmap='RdBu_r',norm=norm,origin='lower',extent=(.5,256.5,.5,256.5),interpolation='nearest')
                ax.set(xticks=[1,128,256],yticks=[1,128,256],title=f'n={n if size is None else size}')
                if j==0:ax.set_ylabel(f'E{epoch} · {label.upper()}\nEmbedding coordinate')
                if i==3:ax.set_xlabel('Embedding coordinate')
        fig.suptitle(f'Full covariance under neuron subsampling · {split}',fontsize=16)
        fig.colorbar(im,ax=axes,shrink=.8,label='Covariance (same symmetric log scale)')
        fig.savefig(output/f'covariance_sample_sizes_{split}.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    colors=plt.get_cmap('viridis')(np.linspace(.1,.9,len(plot_epochs)))
    for i,split in enumerate(('pretrain','eval')):
        for j,label in enumerate(('Sst','Vip')):
            for epoch,color in zip(plot_epochs,colors):
                eig=spectra[f'{split}_{label}_e{epoch}'];valid=eig>eig[0]*1e-10
                axes[i,j].plot(np.arange(1,257)[valid],(eig/eig.sum())[valid],color=color,label=f'E{epoch}')
            axes[i,j].set(title=f'{split.capitalize()} · {label.upper()}',xlabel='Eigenvalue rank (all 256 coordinates)',ylabel='Fraction of total variance',yscale='log',xlim=(1,256))
            axes[i,j].legend(fontsize=8,ncol=2);axes[i,j].spines[['top','right']].set_visible(False)
    fig.savefig(output/'full_covariance_spectra.png',dpi=220);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for i,split in enumerate(('pretrain','eval')):
        for j,label in enumerate(('Sst','Vip')):
            for epoch,color in zip(plot_epochs,colors):
                table=[r for r in subsamples if r['split']==split and r['label']==label and r['epoch']==epoch]
                sizes=sorted({r['sample_size'] for r in table});q=np.array([np.quantile([r['relative_error_to_full'] for r in table if r['sample_size']==n],[.05,.5,.95]) for n in sizes])
                axes[i,j].plot(sizes,q[:,1],'o-',color=color,label=f'E{epoch}',markersize=3)
                axes[i,j].fill_between(sizes,q[:,0],q[:,2],color=color,alpha=.07)
            axes[i,j].set(title=f'{split.capitalize()} · {label.upper()}',xlabel='Neurons used',ylabel='Relative error to all-available covariance',xscale='log')
            axes[i,j].legend(fontsize=8,ncol=2);axes[i,j].spines[['top','right']].set_visible(False)
    fig.savefig(output/'sample_size_stability.png',dpi=220);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for i,split in enumerate(('pretrain','eval')):
        for j,size in enumerate((8,14)):
            for name,label,color in [('SST_vs_VIP','SST vs VIP','#0072B2'),('SST_vs_SST','Two SST subsets','#777777'),('VIP_vs_VIP','Two VIP subsets','#D55E00')]:
                table=[r for r in pairs if r['split']==split and r['sample_size']==size and r['comparison']==name]
                if not table:continue
                epochs=sorted({r['epoch'] for r in table});q=np.array([np.quantile([r['relative_difference'] for r in table if r['epoch']==e],[.05,.5,.95]) for e in epochs])
                axes[i,j].plot(epochs,q[:,1],'o-',color=color,label=label,markersize=4)
                axes[i,j].fill_between(epochs,q[:,0],q[:,2],color=color,alpha=.12)
            axes[i,j].set(title=f'{split.capitalize()} · {size} neurons per subset',xlabel='Embedding checkpoint epoch',ylabel='Relative full-covariance difference',ylim=(0,2),xticks=plot_epochs)
            axes[i,j].legend(fontsize=8);axes[i,j].spines[['top','right']].set_visible(False)
    fig.savefig(output/'matched_covariance_comparison.png',dpi=220);plt.close(fig)
