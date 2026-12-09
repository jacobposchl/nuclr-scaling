"""Render rate-explained residual fractions with precision appropriate to small effects."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.artifacts.lifecycle import resolve_path
from scripts.publish_output import publish_output
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metrics',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.metrics = resolve_path(args.metrics)
    rows=list(csv.DictReader(args.metrics.open()))
    rows=[r for r in rows if r['rate_model']=='spline']
    lower=min(0,min(float(r['rate_explained_ci_low'])*100 for r in rows)*1.2)
    upper=max(.05,max(float(r['rate_explained_ci_high'])*100 for r in rows)*1.35)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,2,figsize=(9.5,5.2),sharey=True)
    for i,(ax,slug,label,color) in enumerate(zip(axes,('vb','ibl'),('VB','IBL'),('#2459A6','#11867C'))):
        selected=sorted([r for r in rows if r['slug']==slug],key=lambda r:int(r['epoch']))
        assert [int(r['epoch']) for r in selected]==[5,15,30]
        values=np.array([float(r['rate_explained_fraction']) for r in selected])*100
        lo=np.array([float(r['rate_explained_ci_low']) for r in selected])*100
        hi=np.array([float(r['rate_explained_ci_high']) for r in selected])*100
        ax.bar(range(3),values,width=.62,color=color,zorder=3)
        ax.errorbar(range(3),values,yerr=[values-lo,hi-values],fmt='none',ecolor='#29323D',capsize=4,zorder=4)
        for j,(v,h) in enumerate(zip(values,hi)):
            ax.text(j,h+.025*(upper-lower),f'{v:.3f}%',ha='center',va='bottom',fontweight='bold',fontsize=11)
        ax.text(-.10,1.10,'AB'[i],transform=ax.transAxes,fontweight='bold',fontsize=15)
        ax.set_title(f'{label} residual structure',loc='left',pad=29,fontsize=12,fontweight='bold')
        ax.text(0,1.035,f'After {label}-only → joint subtraction',transform=ax.transAxes,color='#555555',fontsize=10)
        ax.set_xticks(range(3),['E5','E15','E30']);ax.set_xlabel('Pretraining checkpoint',labelpad=9)
        ax.set_ylim(lower,upper);ax.grid(axis='y',color='#E5E8EB',zorder=0);ax.axhline(0,color='#999999',linewidth=.8)
        ax.spines['left'].set_color('#AAAAAA');ax.spines['bottom'].set_color('#AAAAAA')
    axes[0].set_ylabel('Residual variance explained by rate (%)',labelpad=10)
    fig.suptitle('Firing-rate information in the remaining joint structure',x=.085,y=.97,ha='left',fontsize=15,fontweight='bold')
    fig.text(.085,.083,'Smooth rate-only prediction; denominator is the remaining embedding variance.',fontsize=9.5,color='#555555')
    fig.text(.085,.045,'Animals held out through both steps; 95% animal-bootstrap intervals.',fontsize=9.5,color='#555555')
    fig.subplots_adjust(left=.085,right=.98,bottom=.23,top=.75,wspace=.18)
    args.output.mkdir(parents=True,exist_ok=True)
    for ext in ('png','pdf','svg'):fig.savefig(args.output/f'residual_rate_fraction.{ext}',dpi=240,facecolor='white')
    plt.close(fig)
    (args.output/'provenance.json').write_text(json.dumps(dict(source=str(args.metrics.resolve()),
        source_sha256=hashlib.sha256(args.metrics.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),rate_model='spline'),indent=2)+'\n')
    args.output = publish_output(args.output, "plot_residual_rate_fraction", inputs=[args.metrics])
    print(json.dumps(dict(output=str(args.output))))


if __name__=='__main__':main()
