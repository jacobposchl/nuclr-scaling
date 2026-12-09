"""Single-panel raw VC embedding similarity across pretraining epochs."""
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


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metrics',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.metrics = resolve_path(args.metrics)
    with args.metrics.open() as stream: rows=list(csv.DictReader(stream))
    pairs=[('VB-only 10.5M','IBL-only 10.5M','VB-only vs IBL-only','#285CA5'),
           ('IBL-only 10.5M','Joint 42M','IBL-only vs joint','#15958B'),
           ('VB-only 10.5M','Joint 42M','VB-only vs joint','#D88A25')]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,ax=plt.subplots(figsize=(7,4.8))
    plotted=[]
    for a,b,label,color in pairs:
        selected=sorted([r for r in rows if r['mode']=='raw' and {r['encoder_a'],r['encoder_b']}=={a,b}],key=lambda r:int(r['epoch']))
        assert [int(r['epoch']) for r in selected]==[5,10,15,20,25,30]
        assert all(int(r['neurons'])==39376 and int(r['sessions'])==57 for r in selected)
        ax.plot([int(r['epoch']) for r in selected],[float(r['linear_cka']) for r in selected],
                '-o',color=color,label=label,lw=2.5,markersize=5.5)
        plotted.extend(dict(comparison=label,epoch=int(r['epoch']),linear_cka=float(r['linear_cka'])) for r in selected)
    ax.set(xlabel='Pretraining epoch',ylabel='Embedding similarity (linear CKA)',
           xticks=[5,10,15,20,25,30],xlim=(4,31),ylim=(0,1))
    ax.set_title('VC embedding similarity',loc='left',fontweight='bold',fontsize=15,pad=16)
    ax.grid(axis='y',color='#E5E8EB',linewidth=.9)
    ax.spines[['top','right']].set_visible(False)
    ax.spines[['bottom','left']].set_color('#AEB3B8')
    ax.tick_params(colors='#30343B')
    ax.legend(loc='lower left',frameon=False,fontsize=10,handlelength=2.6,labelspacing=.65)
    fig.subplots_adjust(left=.14,right=.97,bottom=.16,top=.86)
    args.output.mkdir(parents=True,exist_ok=True)
    for ext in ('png','pdf','svg'):fig.savefig(args.output/f'vc_shared_structure.{ext}',dpi=250,facecolor='white')
    plt.close(fig)
    with (args.output/'plotted_metrics.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(plotted[0]));writer.writeheader();writer.writerows(plotted)
    (args.output/'provenance.json').write_text(json.dumps(dict(source=str(args.metrics.resolve()),
        source_sha256=hashlib.sha256(args.metrics.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),mode='raw',
        metric='linear_cka',comparisons=[p[2] for p in pairs],neurons=39376,sessions=57),indent=2)+'\n')
    (args.output/'caption.txt').write_text('Linear CKA between original VC embeddings at matched pretraining epochs. All curves use the same 39,376 positive-rate VC neurons from 57 sessions. VB-only and IBL-only encoders did not pretrain on VC; the joint encoder did. Single-dataset encoders have 10.5M parameters; joint has 42M. No session/rate adjustment or shuffle-control curves are shown. This figure renders previously computed metrics without recomputing embeddings or similarity.\n')
    args.output = publish_output(args.output, "plot_vc_shared_structure_single", inputs=[args.metrics])
    print(str(args.output),flush=True)


if __name__=='__main__':main()
