"""Minimal inductive LDA figures from verified, existing decoding results."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import zipfile

from src.artifacts.store import ArtifactStore, file_digest, write_json
from scripts.decoding_plot_style import label_peaks, zoom_decoding_axis
from scripts.publish_output import publish_output

CELL = '5a30cc7de85e6242a3f7753a3d795513ae510ed5f6ac4356bec392f67f9909db'
REGION = 'fa86f77d727ae9375b21f3c793897cd79402e039917cb377b6190a0a2b937f5f'
EPOCHS = (5, 10, 15, 20, 25, 30)
VARIANTS = (
    ('Joint 42M', 'Joint 42M', '#2878B5'),
    ('VB-only 10.5M', 'VB-only 10M', '#D88B25'),
    ('IBL-only 10.5M', 'IBL-only 10M', '#7B5CA5'),
)


def read_verified(store, analysis):
    manifest = store.read('analyses', analysis, verify=False)
    path = store.path('analyses', analysis)/'metrics.csv'
    if file_digest(path) != manifest['files']['metrics.csv']:
        raise ValueError('Metric checksum mismatch')
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    return rows, manifest


def select(rows, variant_field, rate_name):
    if len(rows) != 19:
        raise ValueError(f'Expected eighteen checkpoint scores and one rate baseline, got {len(rows)}')
    curves = []
    for source, label, color in VARIANTS:
        records = sorted([r for r in rows if r[variant_field] == source], key=lambda r:int(r['epoch']))
        if tuple(int(r['epoch']) for r in records) != EPOCHS:
            raise ValueError(f'Missing or duplicate epochs for {source}')
        curves.append(dict(label=label,color=color,values=[100*float(r['balanced_accuracy']) for r in records]))
    rate = [r for r in rows if r['model'] == rate_name]
    if len(rate) != 1:
        raise ValueError('Ambiguous rate baseline')
    for field in ('train_neurons','train_animals','eval_neurons','eval_animals'):
        if len({r[field] for r in rows}) != 1:
            raise ValueError('Cohort mismatch across plotted models')
    for field in ('train_regions','eval_regions','eval_coverage_fraction'):
        if field in rows[0] and len({r[field] for r in rows}) != 1:
            raise ValueError('Region coverage mismatch')
    return dict(curves=curves, rate=100*float(rate[0]['balanced_accuracy']), rows=rows)


def draw(ax, panel):
    for curve in panel['curves']:
        ax.plot(EPOCHS,curve['values'],color=curve['color'],label=curve['label'],
                lw=2.2,marker='o',ms=4.8,mec='white',mew=.65,zorder=3)
    ax.set(title=panel['title'],xlabel='Pretraining epoch',xlim=(4,31),xticks=EPOCHS)
    curves=[dict(x=EPOCHS,y=c['values'],color=c['color']) for c in panel['curves']]
    zoom_decoding_axis(ax,curves,panel['rate'])
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#E8E8E8',lw=.7)
    ax.spines[['top','right']].set_visible(False)
    for name in ('left','bottom'):
        ax.spines[name].set_color('#AAAAAA'); ax.spines[name].set_linewidth(.7)
    ax.tick_params(axis='both',length=3,width=.7,color='#AAAAAA',pad=5)
    ax.title.set_fontsize(12); ax.title.set_fontweight('normal'); ax.title.set_y(1.02)
    label_peaks(ax,curves)


def save(fig, output, name):
    for ext in ('png','pdf','svg'):
        fig.savefig(output/f'{name}.{ext}',dpi=240,facecolor='white')


def run(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':10,
        'axes.labelcolor':'#333333','text.color':'#222222','xtick.color':'#444444','ytick.color':'#444444',
        'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','axes.titlepad':12})
    store=ArtifactStore(args.store)
    cells, cm=read_verified(store,CELL); regions, rm=read_verified(store,REGION)
    identities=lambda m:{e['label']:e['collection_id'] for e in m['recipe']['models']}
    if identities(cm)!=identities(rm): raise ValueError('Different encoder collections between analyses')
    panels=[dict(name='vb_cell_type',title='VB cell type · SST / VIP',analysis=CELL,
                 **select([r for r in cells if r['cohort']=='all_regions'],'variant','Firing rate only'))]
    for dataset in ('VB','IBL'):
        panels.append(dict(name=f'{dataset.lower()}_regions',title=f'{dataset} regions',analysis=REGION,
            **select([r for r in regions if r['training_cohort']==dataset and r['eval_dataset']==dataset],
                     'encoder','Firing-rate-only')))
    args.output.mkdir(parents=True,exist_ok=True)
    for panel in panels:
        fig,ax=plt.subplots(figsize=(5.2,4.2))
        fig.subplots_adjust(left=.16,right=.96,bottom=.26,top=.86)
        draw(ax,panel); ax.set_ylabel('Balanced accuracy (%)',labelpad=9)
        handles,labels=ax.get_legend_handles_labels()
        fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.53,.015),ncols=2,
                   frameon=False,columnspacing=1.8,handlelength=2.2,fontsize=9)
        save(fig,args.output,panel['name']); plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13.5,4.05))
    fig.subplots_adjust(left=.065,right=.985,bottom=.25,top=.84,wspace=.18)
    for ax,panel in zip(axes,panels):
        draw(ax,panel)
        if panel['rate']<ax.get_ylim()[0]:
            ax.text(.98,.04,f'Rate {panel["rate"]:.1f}% (below axis)',transform=ax.transAxes,
                    ha='right',fontsize=8,color='#777777')
    axes[0].set_ylabel('Balanced accuracy (%)',labelpad=10)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.52,.02),ncols=4,frameon=False,
               columnspacing=2.6,handlelength=2.2,fontsize=10)
    save(fig,args.output,'inductive_overview'); plt.close(fig)
    with (args.output/'plot_data.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['figure','variant','epoch','balanced_accuracy_percent','source_analysis','source_model'])
        writer.writeheader()
        for panel in panels:
            for row in panel['rows']:
                source=row.get('variant',row.get('encoder'))
                label=next((label for name,label,_ in VARIANTS if name==source),'Rate')
                writer.writerow(dict(figure=panel['name'],variant=label,epoch=row['epoch'],
                    balanced_accuracy_percent=100*float(row['balanced_accuracy']),source_analysis=panel['analysis'],source_model=row['model']))
    shutil.copyfile(__file__,args.output/'plot_inductive_decoding.py')
    shutil.copyfile(Path(__file__).with_name('decoding_plot_style.py'),args.output/'decoding_plot_style.py')
    write_json(args.output/'provenance.json',dict(
        sources={CELL:dict(metrics_sha256=cm['files']['metrics.csv']),REGION:dict(metrics_sha256=rm['files']['metrics.csv'])},
        decoder='LDA, lsqr, automatic covariance shrinkage, equal class priors; original full embeddings',
        protocol='Inductive: pretrain-only encoders and probes; fixed held-out eval animals. No eval adaptation.',
        cohorts='All labeled VB regions for SST/VIP. Region probes: VB pretrain -> VB eval; IBL pretrain -> IBL eval, identical across encoder variants.',
        region_definition='All eligible Beryl gray-matter regions with >=50 neurons and >=5 pretrain animals. Score averages recall over supported regions present in eval.',
        region_coverage={p['name']:{k:p['rows'][0][k] for k in ('train_regions','eval_regions','eval_neurons','eval_animals','eval_coverage_fraction')}
                         for p in panels[1:]},
        display='Separate zoomed y ranges with 2- or 5-point ticks; off-axis rate values shown in legend. Peak labels at observed maxima, earliest exact tie; no error bars.',
        sizes='10M labels abbreviate the 10.5M single-dataset encoders.',
        epochs=EPOCHS,script_sha256=file_digest(__file__)))
    files={p.name:file_digest(p) for p in args.output.iterdir() if p.is_file() and p.suffix in ('.png','.pdf','.svg','.csv','.json','.py') and p.name!='files.json'}
    write_json(args.output/'files.json',files)
    with zipfile.ZipFile(args.output/'inductive_figures.zip','w',compression=zipfile.ZIP_DEFLATED) as archive:
        for name in sorted([*files,'files.json']): archive.write(args.output/name,arcname=name)
    args.output = publish_output(args.output, 'plot_inductive_decoding', artifact_root=args.store,
                                 parents=[dict(kind='analyses', id=CELL), dict(kind='analyses', id=REGION)])
    print(json.dumps(dict(state='completed',output=str(args.output),figures=4,formats=['png','pdf','svg'],plotted_rows=57)),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'): parser.error('Run in an authorized compute step')
    run(args)
