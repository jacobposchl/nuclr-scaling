"""Within-area dataset mixing with count and firing-rate matching on fixed cohorts."""
import argparse
from datetime import datetime, timezone
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import time

from scripts.analyze_42m_epochs import COLORS, EPOCHS, VARIANTS, load_entries
from scripts.analyze_42m_rates_centroids import load_cohorts
from scripts.analyze_model_size_neighbors import (
    CONDITIONS, K, NAMES, neighborhood_arrays, search_neighbors, summarize_neighbors,
)
from scripts.compare_e10_visual_regions import DATASETS, REGIONS, read_dataset
from scripts.plot_visual_region_decoding_epochs import write_csv

MODES = ('region_count', 'region_rate')
MODE_NAMES = {'region_count': 'Same area + equal dataset counts',
              'region_rate': 'Same area + equal counts + matched firing rates'}
WIDTH = .05  # log10 Hz; any two positive rates in a bin differ by less than 12.3%.
REPEATS = 20
SUMMARY_METRICS = ('same_fraction', 'chance_same_fraction', 'adjusted_same_enrichment',
                   'no_cross_fraction', 'mixed_fraction', 'cross_over_same_distance_mixed')


def make_matches(rows, mapping, repeats=REPEATS, width=WIDTH):
    """Select using metadata only; preserve these selections across all models/epochs."""
    import numpy as np
    from scipy.stats import ks_2samp
    if repeats < 1 or width <= 0:
        raise ValueError('Invalid matching parameters')
    if len({r['unit_uid'] for r in rows}) != len(rows):
        raise ValueError('Duplicate neuron identity')
    rates = np.asarray([r['firing_rate_hz'] for r in rows], dtype=float)
    if not np.isfinite(rates).all() or (rates < 0).any():
        raise ValueError('Invalid firing rates')
    datasets = np.asarray([r['dataset_id'] for r in rows])
    regions = np.asarray([mapping[r['brain_region']] for r in rows])
    bins = np.zeros(len(rows), dtype=int)
    bins[rates > 0] = np.floor(np.log10(rates[rates > 0])/width).astype(int)
    matches, coverage, quotas, balance = [], [], [], []
    for ri, region in enumerate(REGIONS):
        pools = {d: np.flatnonzero((datasets == d) & (regions == region) & (rates > 0)) for d in DATASETS}
        support = sorted(set(bins[np.concatenate(list(pools.values()))].tolist()))
        grouped = {d: {b: p[bins[p] == b] for b in support} for d, p in pools.items()}
        quota = {b: min(len(grouped[d][b]) for d in DATASETS) for b in support}
        n = sum(quota.values())
        if n < K+1:
            raise ValueError(f'Insufficient common support: {region}, {n}')
        for b in support:
            quotas.append(dict(region=region, log10_bin=b, low_hz=10**(b*width), high_hz=10**((b+1)*width),
                               selected_per_dataset=quota[b], **{NAMES[d]: len(grouped[d][b]) for d in DATASETS}))
        for d, pool in pools.items():
            coverage.append(dict(region=region, dataset=d, positive_available=len(pool), selected=n,
                retained_fraction=n/len(pool), available_animals=len({rows[i]['subject_uid'] for i in pool}),
                zero_rate_excluded=int(((datasets == d) & (regions == region) & (rates == 0)).sum())))
        for repeat in range(repeats):
            for mi, mode in enumerate(MODES):
                rng = np.random.default_rng(np.random.SeedSequence([20261127, ri, repeat, mi]))
                selected = []
                for d in DATASETS:
                    picked = (rng.choice(pools[d], n, replace=False) if mode == 'region_count' else
                              np.concatenate([rng.choice(grouped[d][b], q, replace=False)
                                              for b, q in quota.items() if q]))
                    selected.extend(sorted(picked.tolist()))
                selected = np.asarray(selected, dtype=int)
                if len(set(selected)) != 3*n:
                    raise ValueError('Repeated neuron in matched cohort')
                key = f'{mode}_r{repeat:02d}_{region}'
                matches.append(dict(key=key, mode=mode, repeat=repeat, region=region, indices=selected))
                log_rates = {d: np.log10(rates[selected[datasets[selected] == d]]) for d in DATASETS}
                if mode == 'region_rate':
                    expected = np.sort(bins[selected[datasets[selected] == DATASETS[0]]])
                    for d in DATASETS[1:]:
                        np.testing.assert_array_equal(expected, np.sort(bins[selected[datasets[selected] == d]]))
                for a, b in combinations(DATASETS, 2):
                    x, y = log_rates[a], log_rates[b]
                    pooled_sd = np.sqrt((x.var()+y.var())/2)
                    balance.append(dict(mode=mode, repeat=repeat, region=region, pair=f'{NAMES[a]}–{NAMES[b]}',
                        n_per_dataset=n, log_rate_ks=float(ks_2samp(x, y, method='asymp').statistic),
                        abs_log_rate_smd=float(abs(x.mean()-y.mean())/pooled_sd) if pooled_sd else 0.))
    return matches, coverage, quotas, balance


def aggregate_regions(records):
    """Equal-area means per dataset, keeping each matching repeat paired across epochs."""
    import numpy as np
    groups = {}
    keys = ('variant', 'epoch', 'mode', 'condition', 'repeat', 'dataset')
    for r in records:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    output = []
    for key, group in groups.items():
        if sorted(r['region'] for r in group) != sorted(REGIONS):
            raise ValueError('Need all six areas once per aggregate')
        row = dict(zip(keys, key))
        for metric in SUMMARY_METRICS:
            values = [r[metric] for r in group]
            row[metric] = float(np.mean(values)) if all(v is not None for v in values) else None
        row['neurons'] = sum(r['neurons'] for r in group)
        output.append(row)
    return output


def repeat_summary(records, per_region=False):
    import numpy as np
    keys = ['variant', 'epoch', 'mode', 'condition', 'dataset'] + (['region'] if per_region else [])
    groups, output = {}, []
    for r in records:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    for key, group in groups.items():
        row = dict(zip(keys, key), repeats=len(group))
        for metric in SUMMARY_METRICS:
            values = [r[metric] for r in group if r[metric] is not None]
            for suffix, value in [('mean', np.mean(values) if values else None),
                                  ('p10', np.quantile(values, .1) if values else None),
                                  ('p90', np.quantile(values, .9) if values else None)]:
                row[metric+'_'+suffix] = float(value) if value is not None else None
        output.append(row)
    return output


def render(folder, summary, region_summary, rows, matches):
    import numpy as np
    import matplotlib.pyplot as plt
    plots = []
    for condition in CONDITIONS:
        fig, axes = plt.subplots(2, 3, figsize=(13, 8.5), sharex=True, sharey=True)
        fig.subplots_adjust(left=.085, right=.98, top=.80, bottom=.16, hspace=.33, wspace=.12)
        for mi, mode in enumerate(MODES):
            for di, d in enumerate(DATASETS):
                ax = axes[mi, di]
                for variant in VARIANTS:
                    items = sorted([r for r in summary if r['condition'] == condition and r['dataset'] == d
                                    and r['mode'] == mode and r['variant'] == variant], key=lambda r:r['epoch'])
                    if [r['epoch'] for r in items] != list(EPOCHS):
                        raise ValueError('Missing trajectory')
                    ax.plot(EPOCHS, [r['adjusted_same_enrichment_mean'] for r in items],
                            color=COLORS[variant], marker='o', label=variant, lw=2)
                    ax.fill_between(EPOCHS, [r['adjusted_same_enrichment_p10'] for r in items],
                                    [r['adjusted_same_enrichment_p90'] for r in items], color=COLORS[variant], alpha=.16)
                rate = next(r for r in summary if r['condition'] == condition and r['dataset'] == d
                            and r['mode'] == mode and r['variant'] == 'Firing rate only')
                ax.axhline(rate['adjusted_same_enrichment_mean'], color='#777777', ls=':', lw=1.3)
                ax.axhline(0, color='#aaaaaa', ls='--', lw=1)
                ax.set(xticks=EPOCHS, ylim=(-.1, 1.02), xlim=(4,31))
                ax.grid(axis='y', alpha=.2)
                ax.spines[['top', 'right']].set_visible(False)
                if mi == 0:
                    ax.set_title(NAMES[d], fontsize=14)
                if mi == 1:
                    ax.set_xlabel('Epoch')
                if di == 0:
                    ax.set_ylabel(('Region + counts\n' if mi == 0 else 'Region + counts + rate\n')+'Same-dataset enrichment')
        title = 'Same-animal neurons excluded' if condition == 'other_animals' else 'Self excluded; same-animal neurons allowed'
        fig.suptitle('Dataset separation after matching\n'+title, fontsize=18, y=.98)
        handles, labels = axes[0,0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5,.89), frameon=False, ncols=2)
        fig.text(.5, .035, '10 nearest neighbors within the same visual area; equal dataset counts; equal weight for each of six areas.\n'
                 '0 = random mixing given eligible dataset counts; 1 = all neighbors from own dataset. Dotted gray: firing-rate-only neighbors.\n'
                 'Shading: 10th–90th percentiles over 20 matching draws, not confidence intervals. Fixed selections across checkpoints.',
                 ha='center', va='bottom', fontsize=9, linespacing=1.5)
        stem = f'matched_mixing_{condition}'
        for suffix in ('png','pdf','svg'):
            fig.savefig(folder/f'{stem}.{suffix}', dpi=200, facecolor='white')
        plt.close(fig)
        plots.append(stem+'.png')

    fig, axes = plt.subplots(1, 2, figsize=(10, 6.5), sharey=True)
    fig.subplots_adjust(left=.10, right=.86, bottom=.20, top=.80, wspace=.22)
    for ax, variant in zip(axes, VARIANTS):
        matrix = np.array([[next(r['same_fraction_mean'] for r in region_summary
            if r['variant']==variant and r['epoch']==30 and r['mode']=='region_rate'
            and r['condition']=='other_animals' and r['dataset']==d and r['region']==region)
            for d in DATASETS] for region in REGIONS])*100
        im=ax.imshow(matrix, vmin=0, vmax=100, cmap='YlOrRd', aspect='auto')
        for (i,j), value in np.ndenumerate(matrix):
            ax.text(j,i,f'{value:.1f}%',ha='center',va='center',color='white' if value>72 else '#222222')
        ax.set(xticks=range(3), xticklabels=[NAMES[d] for d in DATASETS], yticks=range(6), yticklabels=REGIONS, title=variant)
    fig.colorbar(im, cax=fig.add_axes([.89,.21,.022,.58]), label='Same-dataset neighbors (%)')
    fig.suptitle('E30: dataset separation within each visual area\nRegion, counts and firing rate matched; same animal excluded', fontsize=15, y=.97)
    fig.text(.5,.045,'Mean over 20 matching draws. Dataset-count baseline is approximately one third (adjusted for excluded animals).\n'
             'IBL limits matching to 1,525 neurons per dataset; VISal has only 3 IBL animals. Cortical layers are pooled.',
             ha='center', va='bottom', fontsize=9, linespacing=1.5)
    for suffix in ('png','pdf','svg'):
        fig.savefig(folder/f'matched_regions_E30.{suffix}', dpi=200, facecolor='white')
    plt.close(fig)
    plots.append('matched_regions_E30.png')

    fig, axes = plt.subplots(2,3,figsize=(12,7.5))
    fig.subplots_adjust(left=.07,right=.98,top=.80,bottom=.14,wspace=.24,hspace=.34)
    palette=('#0072B2','#D55E00','#009E73')
    for ax, region in zip(axes.flat,REGIONS):
        for mode in MODES:
            match=next(m for m in matches if m['region']==region and m['repeat']==0 and m['mode']==mode)
            for d, color in zip(DATASETS,palette):
                rates=sorted(rows[i]['firing_rate_hz'] for i in match['indices'] if rows[i]['dataset_id']==d)
                ax.plot(rates,np.arange(1,len(rates)+1)/len(rates),color=color,
                        ls='-' if mode=='region_rate' else '--',alpha=1 if mode=='region_rate' else .45,
                        label=NAMES[d] if mode=='region_rate' else None)
        ax.set(xscale='log',xlabel='Firing rate (Hz)',ylabel='Cumulative fraction',title=region,ylim=(0,1))
        ax.spines[['top','right']].set_visible(False)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.89),ncols=3,frameon=False)
    fig.suptitle('Firing-rate balance within each visual area\nSolid: rate matched; dashed: count matched only',fontsize=16,y=.98)
    fig.text(.5,.035,'Example matching draw 0; all 20 draws are audited. Identical counts in 0.05-log10-Hz bins across datasets.\n'
             'Bin width corresponds to a rate ratio below 1.123. Positive-rate neurons only; matching never uses embeddings.',
             ha='center',va='bottom',fontsize=9,linespacing=1.5)
    for suffix in ('png','pdf','svg'):
        fig.savefig(folder/f'matching_rate_balance.{suffix}',dpi=200,facecolor='white')
    plt.close(fig)
    plots.append('matching_rate_balance.png')
    return plots


def main():
    parser=argparse.ArgumentParser(__doc__)
    for name in ('store','extractions','work'):
        parser.add_argument('--'+name,required=True,type=Path)
    parser.add_argument('--source',required=True)
    args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        raise RuntimeError('Use an existing allocation, never the login node')
    import numpy as np
    import torch
    import matplotlib
    matplotlib.use('Agg')
    from src.artifacts.store import ArtifactStore,digest,file_digest,implementation_stamp,write_json
    if not torch.cuda.is_available():
        raise RuntimeError('Existing GPU allocation required')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    start=time.monotonic()
    args.work.mkdir(parents=True,exist_ok=True)

    def status(state,**extra):
        record=dict(state=state,updated_at=datetime.now(timezone.utc).isoformat(),
                    elapsed_seconds=time.monotonic()-start,job_id=os.environ['SLURM_JOB_ID'],
                    step_id=os.environ['SLURM_STEP_ID'])
        record.update(extra)
        write_json(args.work/'status.tmp.json',record)
        (args.work/'status.tmp.json').replace(args.work/'status.json')
        print(json.dumps(record),flush=True)

    try:
        status('matching')
        store=ArtifactStore(args.store)
        _,cohorts,_,cohort_hashes=load_cohorts(store,args.source)
        rows=cohorts['visual']
        manifest=store.read('analyses',args.source,verify=False)
        cohort_id=manifest['recipe']['cohorts']['visual']
        mapping=store.read('analyses',cohort_id,verify=False)['recipe']['selection']['raw_to_area']
        matches,coverage,quotas,balance=make_matches(rows,mapping)
        entries=load_entries(store,args.extractions)
        source=implementation_stamp()
        recipe=dict(operation='nuclr_within_area_rate_matched_dataset_mixing_v1',source_cohorts=args.source,
            collections=[dict(label=e['label'],collection_id=e['collection_id'],variant=e['variant'],epoch=e['epoch']) for e in entries],
            cohorts_sha256=cohort_hashes,regions=REGIONS,k=K,conditions=CONDITIONS,modes=MODES,
            matching=dict(log10_hz_width=WIDTH,repeats=REPEATS,base_seed=20261127,positive_rates_only=True,
                quotas='minimum dataset count per area/log-rate bin; identical counts across three datasets',
                control='random within-area equal-count samples with the same N as rate-matched samples',
                identity=digest([{**m,'indices':m['indices'].tolist()} for m in matches])),
            geometry='original Euclidean embeddings; neighbor candidates restricted to same area within each matched draw',
            aggregation='equal-neuron means within each area/dataset; equal-area macro mean within each dataset',
            uncertainty='20 random matching draws; 10th-90th percentile reflects sampling sensitivity, not animal-bootstrap confidence',
            caveat='observational control, not causal attribution; cortical layers, cell types and recording conditions not matched; IBL VISal has three animals',
            implementation=source,script_sha256=file_digest(__file__),
            helpers={name:file_digest(Path(__file__).with_name(name+'.py')) for name in
                ('analyze_model_size_neighbors','analyze_42m_rates_centroids','analyze_42m_epochs','compare_e10_visual_regions')})
        parents=[dict(kind='analyses',id=args.source)]+[dict(kind='collections',id=e['collection_id']) for e in entries]
        with store.build('analyses',recipe,'Within-area dataset mixing after rate matching',parents) as (stage,aid):
            if stage is not None:
                write_json(stage/'cohort.json',rows)
                write_json(stage/'region_mapping.json',mapping)
                np.savez_compressed(stage/'matched_indices.npz',**{m['key']:m['indices'] for m in matches})
                write_csv(stage/'matching_coverage.csv',coverage)
                write_csv(stage/'matching_quotas.csv',quotas)
                write_csv(stage/'matching_balance.csv',balance)
                write_csv(args.work/'matching_coverage.csv',coverage)
                write_csv(args.work/'matching_balance.csv',balance)
                datasets=np.array([r['dataset_id'] for r in rows])
                animals=np.array([r['subject_uid'] for r in rows])
                records,audits,provenance=[],[],[]

                def measure(matrix,variant,epoch,label):
                    for mi,m in enumerate(matches):
                        selected=m['indices']
                        x=matrix[selected]
                        ds,an=datasets[selected],animals[selected]
                        found,audit=search_neighbors(x,ds,an,verify_queries=4)
                        audits.append(dict(label=label,match=m['key'],results=audit))
                        for condition in CONDITIONS:
                            f=found[condition]
                            arrays=neighborhood_arrays(f['indices'],f['distances'],ds,an,condition)
                            for result in summarize_neighbors(arrays,ds):
                                records.append(dict(variant=variant,epoch=epoch,mode=m['mode'],repeat=m['repeat'],
                                                    region=m['region'],condition=condition,**result))
                            if epoch==30 and m['repeat']==0:
                                np.savez_compressed(stage/f'{label}_{m["key"]}_{condition}.npz',
                                    cohort_indices=selected,neighbor_indices=f['indices'],distances=f['distances'],**arrays)
                        if (mi+1)%40==0:
                            status('searching',checkpoint=label,draws_done=mi+1,draws=len(matches))
                    write_csv(args.work/'partial_metrics.csv',records)

                rate=np.asarray([max(r['firing_rate_hz'],1e-30) for r in rows])
                measure(np.log10(rate)[:,None].astype(np.float32),'Firing rate only',0,'Rate-only')
                reference_pooling=None
                for number,entry in enumerate(entries,1):
                    status('loading_embeddings',checkpoint=entry['label'],number=number,total=len(entries))
                    dimension=256 if entry['variant']==VARIANTS[0] else 512
                    matrix=np.empty((len(rows),dimension),dtype=np.float32)
                    pooling,payloads={},[]
                    for dataset in DATASETS:
                        population,x,windows,consumed=read_dataset(store,entry,dataset)
                        lookup={r['unit_uid']:i for i,r in enumerate(population)}
                        if len(lookup)!=len(population) or x.shape[1]!=dimension:
                            raise ValueError('Changed identities or dimension')
                        targets=np.flatnonzero(datasets==dataset)
                        selected=[]
                        for target in targets:
                            row=rows[target]
                            i=lookup.get(row['unit_uid'])
                            if i is None or population[i]!=row:
                                raise ValueError('Changed cohort metadata')
                            selected.append(i)
                        matrix[targets]=x[selected]
                        pooling[dataset]=digest(windows)
                        payloads.append(dict(dataset=dataset,consumed_payloads=consumed))
                        del x,population
                    if reference_pooling is not None and pooling!=reference_pooling:
                        raise ValueError('Changed averaging windows')
                    reference_pooling=pooling
                    measure(matrix,entry['variant'],entry['epoch'],entry['label'])
                    provenance.append(dict(label=entry['label'],collection_id=entry['collection_id'],
                        selected_means_sha256=hashlib.sha256(matrix.tobytes()).hexdigest(),consumed_payloads=payloads))
                    del matrix
                    torch.cuda.empty_cache()
                status('rendering')
                aggregates=aggregate_regions(records)
                summary=repeat_summary(aggregates)
                region_summary=repeat_summary(records,per_region=True)
                plots=render(stage,summary,region_summary,rows,matches)
                for name,table in [('metrics',records),('equal_area_metrics',aggregates),
                                   ('summary',summary),('region_summary',region_summary)]:
                    write_csv(stage/f'{name}.csv',table)
                write_json(stage/'input_provenance.json',provenance)
                write_json(stage/'search_audits.json',audits)
                write_json(stage/'index.json',dict(plots=plots,epochs=EPOCHS,variants=VARIANTS,
                    k=K,repeats=REPEATS,rate_bin_width_log10=WIDTH,regions=REGIONS,
                    selected_per_dataset=sum(r['selected'] for r in coverage if r['dataset']==DATASETS[0]),
                    caveat=recipe['caveat'],aggregation=recipe['aggregation']))
                if source!=implementation_stamp():
                    raise ValueError('Runtime source changed')
        result=dict(analysis_id=aid,directory=str(store.path('analyses',aid)),elapsed_seconds=time.monotonic()-start)
        write_json(args.work/'completed.json',result)
        status('complete',**result)
    except Exception as exc:
        status('failed',error=repr(exc))
        raise


if __name__=='__main__':
    main()
