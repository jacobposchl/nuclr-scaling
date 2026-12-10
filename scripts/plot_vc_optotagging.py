"""Scientific diagnostics for a complete, versioned VC optotagging artifact."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
CLASSES = ['Pvalb', 'Sst', 'Vip', 'wt']
NAMES = {'Pvalb': 'PV', 'Sst': 'SST', 'Vip': 'VIP', 'wt': 'WT control'}
COLORS = {'Pvalb': '#2474ad', 'Sst': '#d47224', 'Vip': '#9255a6', 'wt': '#697984'}
COHORTS = ['published_pretrain42', 'published_heldout16']
COHORT_NAMES = ['Pretrain animals (42)', 'Held-out animals (16)']
RATIO = 'optotagging_response_ratio'
REL = 'optotagging_trial_reliability'
POS = 'optotagging_cre_positive'
OLD = 'old_optotagging_cre_positive'
PASS = 'response_criteria_pass'


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--artifact-id', required=True)
    parser.add_argument('--artifact-root', type=Path, default=ROOT / 'artifacts')
    parser.add_argument('--work', type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        parser.error('Use an existing authorized allocation, not the login node')
    sys.path.insert(0, str(ROOT))
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.patches import Rectangle
    from src.artifacts.store import ArtifactStore, file_digest, write_json
    from src.artifacts.tracking import tracked_execution, read_receipt

    plt.rcParams.update({'font.size': 10, 'axes.titlesize': 12, 'axes.labelsize': 10,
                         'figure.dpi': 110, 'savefig.dpi': 170, 'pdf.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False})
    store = ArtifactStore(args.artifact_root)
    manifest = store.read('analyses', args.artifact_id)
    if manifest['recipe']['operation'] != 'allen_vc_optotagging_v1' or manifest['recipe']['purpose'] != 'labeling':
        parser.error('Expected production VC v1 labels')
    source = store.path('analyses', args.artifact_id)
    resolved = json.loads((source / 'resolved_config.json').read_text())
    if not resolved['selected_entire_inventory'] or not resolved.get('diagnostics'):
        parser.error('Expected the entire inventory with saved pulse diagnostics')
    work = args.work.resolve()
    if not work.is_relative_to(store.root / '.working'):
        parser.error('--work must be under artifacts/.working')
    work.mkdir(parents=True, exist_ok=False)
    product = work / 'product'
    product.mkdir()
    shutil.copy2(__file__, product / 'plot_vc_optotagging.py')
    tag = resolved['protocol']['tagging']
    rmin, pmin = tag['response_ratio_min'], tag['trial_reliability_min']
    config = dict(operation='allen_vc_optotagging_diagnostics_v1', purpose='analysis',
                  label_artifact_id=args.artifact_id, region='VIS prefix', ratio_min=rmin,
                  reliability_min=pmin, sensitivity_cohort=COHORTS[0],
                  source_sha256=file_digest(__file__), psth_bin_ms=1.,
                  prelight_control=dict(baseline_window_ms=[-20,-12],response_window_ms=[-10,-2],cohorts=COHORTS,
                                        purpose='Descriptive control, fixed thresholds; no held-out tuning'),
                  light_source_rule=dict(laser_min_session_id=789848216,
                      reference='https://allensdk.readthedocs.io/en/stable/_static/examples/nb/ecephys_optotagging.html'),
                  heatmap_normalization='baseline-subtracted rate / maximum absolute baseline-subtracted rate per unit')
    write_json(product / 'resolved_config.json', config)
    execution = dict(started_utc=datetime.now(timezone.utc).isoformat(), host=socket.gethostname(),
                     job_id=os.environ['SLURM_JOB_ID'], step_id=os.environ['SLURM_STEP_ID'],
                     command=sys.argv, python=sys.version, numpy=np.__version__, pandas=pd.__version__,
                     matplotlib=matplotlib.__version__, git_head=subprocess.check_output(
                         ['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip())
    write_json(work / 'status.json', dict(computation_status='running', tracking_status='pending'))
    try:
        with tracked_execution(store, 'analysis', config, name='VC tagging diagnostic figures', group='allen_vc_optotagging_v1'):
            labels = pd.read_csv(source / 'labels.csv', dtype={key: str for key in ['session_id', 'subject_id', 'unit_id']})
            for key in [POS, OLD, PASS, 'measured', 'unit_qc_pass']:
                if labels[key].dtype != bool:
                    raise ValueError(f'Expected boolean column: {key}')
            vis = labels[labels.ecephys_structure_acronym.fillna('').str.startswith('VIS')].copy()
            measured = vis[vis.measured].copy()
            recomputed = (measured[RATIO] > rmin) & (measured[REL] >= pmin)
            if not (recomputed == measured[PASS]).all():
                raise ValueError('Saved decisions disagree with the frozen thresholds')
            if not (labels[POS] == (labels[PASS] & labels.optotagging_genotype.ne('wt'))).all():
                raise ValueError('Genotype assignment disagrees with response decisions')
            summary_rows, attrition_rows = [], []
            for cohort in COHORTS:
                for cls in CLASSES:
                    x = vis[(vis.cohort == cohort) & (vis.optotagging_genotype == cls)]
                    summary_rows.append(dict(cohort=cohort, genotype=cls, units=len(x), animals=x.subject_id.nunique(),
                        qc_pass=int(x.unit_qc_pass.sum()), measured=int(x.measured.sum()),
                        measured_animals=x[x.measured].subject_id.nunique(), old_positive=int(x[OLD].sum()),
                        new_positive=int(x[POS].sum()), new_positive_animals=x[x[POS]].subject_id.nunique(),
                        overlap=int((x[OLD] & x[POS]).sum()), new_only=int((~x[OLD] & x[POS]).sum()),
                        response_pass=int(x[PASS].sum()), response_pass_animals=x[x[PASS]].subject_id.nunique()))
                    old = x[x[OLD]]
                    stages = dict(qc_failed=~old.unit_qc_pass,
                                  no_pulses=old.unit_qc_pass & ~old.measured,
                                  ratio_only=old.measured & (old[RATIO] <= rmin) & (old[REL] >= pmin),
                                  reliability_only=old.measured & (old[RATIO] > rmin) & (old[REL] < pmin),
                                  both_response=old.measured & (old[RATIO] <= rmin) & (old[REL] < pmin),
                                  retained=old[POS])
                    if cls != 'wt' and sum(int(v.sum()) for v in stages.values()) != len(old):
                        raise ValueError('Old-label attrition categories do not partition the input')
                    attrition_rows.append(dict(cohort=cohort, genotype=cls, **{k: int(v.sum()) for k, v in stages.items()}))
            coverage = pd.DataFrame(summary_rows)
            attrition = pd.DataFrame(attrition_rows)
            coverage.to_csv(product / 'vis_coverage.csv', index=False)
            attrition.to_csv(product / 'old_label_attrition.csv', index=False)
            session_counts = vis.groupby(['session_id', 'cohort', 'optotagging_genotype']).agg(
                units=('unit_id','size'), measured=('measured','sum'), positives=(POS,'sum'),
                old_positives=(OLD,'sum'), response_pass=(PASS,'sum'), selected_trials=('selected_trials','max')).reset_index()
            session_counts['light_source'] = np.where(session_counts.session_id.astype(int) >= 789848216, 'laser', 'LED')
            session_counts.to_csv(product / 'session_counts.csv', index=False)
            bins = np.arange(-20., 31., 1.)
            centers = (bins[:-1] + bins[1:]) / 2
            needed = measured.copy()
            histograms, events = {}, {}
            prelight_rows = []
            reconstructed = 0
            for sid, group in needed.groupby('session_id', sort=True):
                with np.load(source / 'sessions' / sid / 'pulse_spikes.npz') as raw, np.load(source / 'sessions' / sid / 'trial_responses.npz') as counts:
                    ids = raw['unit_id'].astype(str)
                    if not np.array_equal(ids, counts['unit_id'].astype(str)):
                        raise ValueError('Raster and response array unit order differs')
                    lookup = {uid: i for i, uid in enumerate(ids)}
                    event_unit, event_trial, event_ms = raw['event_unit_index'], raw['event_trial_index'], raw['event_time_ms']
                    trials = int(raw['selected_trials'])
                    for row in group.itertuples():
                        idx = lookup[row.unit_id]
                        mask = event_unit == idx
                        times, trial = event_ms[mask], event_trial[mask]
                        for lower, upper, name in [(-10, -2, 'baseline_counts'), (1, 9, 'evoked_counts')]:
                            recovered = np.bincount(trial[(times >= lower) & (times < upper)], minlength=trials)
                            if not np.array_equal(recovered, counts[name][idx]):
                                raise ValueError(f'Raster does not reconstruct {name}: {sid}/{row.unit_id}')
                        reconstructed += 1
                        histograms[row.unit_id] = np.histogram(times, bins)[0] / trials / .001
                        events[row.unit_id] = (times, trial, trials)
                        prior_counts = np.bincount(trial[(times >= -20) & (times < -12)], minlength=trials)
                        prior_rate = float(prior_counts.mean() / .008)
                        mock_rate = float(counts['baseline_counts'][idx].mean() / .008)
                        mock_ratio = mock_rate / (prior_rate + tag['ratio_pseudocount_hz'])
                        mock_reliability = float((counts['baseline_counts'][idx] > 0).mean())
                        prelight_rows.append(dict(unit_id=row.unit_id,session_id=sid,cohort=row.cohort,
                            genotype=row.optotagging_genotype,actual_pass=bool(getattr(row,PASS)),
                            prelight_ratio=mock_ratio,prelight_reliability=mock_reliability,
                            prelight_pass=bool(mock_ratio>rmin and mock_reliability>=pmin)))
            figures = []

            def save(fig, name):
                fig.savefig(product / f'{name}.png', facecolor='white', bbox_inches='tight')
                fig.savefig(product / f'{name}.pdf', facecolor='white', bbox_inches='tight')
                figures.append((name, fig))

            fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout='constrained')
            for ax, cls in zip(axes.flat, CLASSES):
                x = measured[measured.optotagging_genotype == cls]
                passed = x[PASS]
                xmax = max(100, float(x[RATIO].max()) * 1.1) if len(x) else 100
                ax.axvspan(rmin, xmax, ymin=pmin/1.04, ymax=1, color=COLORS[cls], alpha=.07)
                ax.scatter(x.loc[~passed, RATIO], x.loc[~passed, REL], s=9, color='#a8b0b7', alpha=.24, linewidths=0, rasterized=True)
                ax.scatter(x.loc[passed, RATIO], x.loc[passed, REL], s=15, color=COLORS[cls], alpha=.60, linewidths=0, rasterized=True)
                ax.axvline(rmin, color='#333333', linestyle='--', linewidth=1)
                ax.axhline(pmin, color='#333333', linestyle='--', linewidth=1)
                ax.set(xscale='symlog', xlim=(0, xmax), ylim=(0, 1.04), xlabel='Response rate / (baseline rate + 1 Hz)',
                       ylabel='Fraction of trials with a response spike', title=NAMES[cls])
                ax.set_xscale('symlog', linthresh=1)
                ax.set_xticks([0, 1, 3, 10, 30, 100, 300] if xmax > 300 else [0, 1, 3, 10, 30, 100])
                ax.set_xticklabels([str(int(v)) for v in ax.get_xticks()])
                ax.set_xlim(0, xmax)
                label = 'control passes; no labels' if cls == 'wt' else 'tagged'
                ax.set_title(f'{NAMES[cls]} · {int(passed.sum()):,} / {len(x):,} {label}\n{x.subject_id.nunique()} measured animals',fontsize=11)
            fig.suptitle('VC tagging decisions: stronger and repeatable responses', fontsize=17)
            fig.supxlabel('VIS units passing unit QC; strongest 10 ms pulses. Ratio >3 and reliability ≥30%. Both published cohorts shown.', fontsize=10)
            save(fig, '01_response_decisions')

            fig, axes = plt.subplots(3, 1, figsize=(12, 11), layout='constrained', gridspec_kw={'height_ratios':[1.1, 1.1, .8]})
            positions = np.arange(6)
            cov = coverage[coverage.genotype.ne('wt')].reset_index(drop=True)
            att = attrition[attrition.genotype.ne('wt')].reset_index(drop=True)
            ticklabels = [f'{NAMES[c]}\n{group}' for group in ['Pretrain', 'Held-out'] for c in CLASSES[:3]]
            axes[0].bar(positions-.18, cov.old_positive, .34, color='#bec6cc', label='Previously saved positives')
            axes[0].bar(positions+.18, cov.overlap, .34, color='#287ca5', label='New protocol: overlap')
            axes[0].bar(positions+.18, cov.new_only, .34, bottom=cov.overlap, color='#45b39b', label='New protocol: new positives')
            for i, row in cov.iterrows():
                axes[0].text(i-.18, row.old_positive+4, str(row.old_positive), ha='center', fontsize=9)
                axes[0].text(i+.18, row.new_positive+4, str(row.new_positive), ha='center', fontsize=9)
            axes[0].set(xticks=positions, xticklabels=ticklabels, ylabel='Labeled VIS units', title='Label yield under the two procedures')
            axes[0].set_ylim(0, max(cov.old_positive.max(),cov.new_positive.max()) * 1.22)
            axes[0].legend(ncol=3, loc='upper left', fontsize=9)
            left = np.zeros(6)
            stage_styles = [('retained','Retained','#287ca5'), ('qc_failed','Unit QC','#414d59'),
                            ('no_pulses','No 10 ms pulses','#e4d9bf'), ('ratio_only','Ratio only','#e3a24b'),
                            ('reliability_only','Reliability only','#be78b0'), ('both_response','Both response gates','#df7672')]
            for key, title, color in stage_styles:
                values = att[key].to_numpy()
                axes[1].barh(positions, values, left=left, color=color, label=title)
                for i, (v,l) in enumerate(zip(values,left)):
                    if v >= 12:
                        axes[1].text(l+v/2,i,str(v),ha='center',va='center',fontsize=9,color='white' if key in ['retained','qc_failed'] else '#222222')
                left += values
            axes[1].set(yticks=positions, yticklabels=[s.replace('\n',' · ') for s in ticklabels], xlabel='Previously saved positive units',
                        title='What happens to the previously saved positives?')
            axes[1].invert_yaxis()
            axes[1].legend(ncol=3, loc='upper right', fontsize=9)
            axes[2].bar(positions, cov.animals, color='#e1e5e8', label='Animals of this line')
            axes[2].bar(positions, cov.new_positive_animals, color=[COLORS[c] for c in cov.genotype], label='Animals with ≥1 new tag')
            for i,row in cov.iterrows():
                axes[2].text(i,row.animals+.12,f'{row.new_positive_animals}/{row.animals}',ha='center')
            axes[2].set(xticks=positions, xticklabels=ticklabels, ylabel='Animals', ylim=(0,8), title='Coverage of transgenic animals')
            axes[2].legend(loc='upper left',fontsize=9)
            fig.suptitle('VC label yield and animal coverage',fontsize=17)
            fig.supxlabel('VIS units before checking non-opto activity. Old vs new differs in pulse selection, QC, spike counting and response gates; neither is ground truth.',fontsize=9)
            save(fig,'02_yield_and_attrition')

            dev = measured[measured.cohort == COHORTS[0]]
            selections = []
            for cls in CLASSES[:3]:
                candidates = dev[(dev.optotagging_genotype == cls) & dev[POS]].copy()
                if len(candidates):
                    candidates['distance'] = abs(candidates[REL]-candidates[REL].median())
                    row = candidates.sort_values(['distance','unit_id']).iloc[0]
                    selections.append((f'Accepted {NAMES[cls]}',row,'Closest to class median reliability among accepted pretrain VIS units'))
            lowrel = dev[dev[OLD] & (dev[RATIO]>rmin) & (dev[REL]<pmin) & dev.optotagging_genotype.ne('wt')]
            if len(lowrel):
                selections.append(('Rejected: unreliable',lowrel.sort_values([REL,RATIO,'unit_id'],ascending=[False,False,True]).iloc[0],
                                   'Highest reliability below cutoff among old-positive pretrain units that pass ratio; then highest ratio'))
            ratiofail = dev[(dev[REL]>=pmin) & (dev[RATIO]<=rmin) & dev.optotagging_genotype.ne('wt')]
            if len(ratiofail):
                selections.append(('Rejected: weak contrast',ratiofail.sort_values([RATIO,'unit_id'],ascending=[False,True]).iloc[0],
                                   'Closest to ratio cutoff among pretrain transgenic units passing reliability'))
            wt = dev[dev.optotagging_genotype == 'wt']
            if len(wt):
                candidates = wt[wt[PASS]] if wt[PASS].any() else wt
                selections.append(('WT control: strongest repeatability',candidates.sort_values([REL,RATIO,'unit_id'],ascending=[False,False,True]).iloc[0],
                                   'Highest reliability then ratio among pretrain WT passes, or all WT if none pass'))
            fig = plt.figure(figsize=(14, 10), layout='constrained')
            outer = fig.add_gridspec(2,3)
            selection_rows = []
            for k,(title,row,reason) in enumerate(selections):
                inner = outer[k//3,k%3].subgridspec(2,1,height_ratios=[1.5,1],hspace=.04)
                axr, axp = fig.add_subplot(inner[0]), fig.add_subplot(inner[1])
                times, trial, ntrials = events[row.unit_id]
                color = COLORS[row.optotagging_genotype]
                for ax in [axr,axp]:
                    ax.axvspan(0,10,color='#72b8ec',alpha=.12)
                    ax.axvspan(-10,-2,color='#aab2ba',alpha=.20)
                    ax.axvspan(1,9,color='#47ac83',alpha=.13)
                    ax.axvline(0,color='#4e91c2',lw=.8)
                    ax.axvline(10,color='#4e91c2',lw=.8)
                    ax.set_xlim(-20,30)
                axr.scatter(times,trial+1,marker='|',s=18,linewidths=.7,color=color)
                axr.set(ylim=(.4,ntrials+.6),ylabel='Pulse trial',title=f'{title}\nUnit {row.unit_id} · session {row.session_id}')
                axr.tick_params(labelbottom=False)
                axp.stairs(histograms[row.unit_id],bins,color=color,linewidth=1.3,fill=True,alpha=.65)
                axp.set(xlabel='Time from pulse onset (ms)',ylabel='Rate (Hz)',ylim=(0,None))
                axp.set_title(f'Ratio {row[RATIO]:.2f} · reliability {row[REL]:.0%} · {ntrials} pulses · {"PASS" if row[PASS] else "FAIL"}',fontsize=9,pad=4)
                selection_rows.append(dict(panel=k+1,title=title,selection_rule=reason,unit_id=row.unit_id,session_id=row.session_id,
                                           ratio=float(row[RATIO]),reliability=float(row[REL]),trials=ntrials,response_pass=bool(row[PASS])))
            fig.suptitle('What the criteria accept and reject: individual responses',fontsize=17)
            fig.supxlabel('Examples from pretrain animals only. Gray: baseline −10 to −2 ms; green: response 1 to 9 ms; blue: light 0 to 10 ms. PSTH bins: 1 ms.',fontsize=10)
            save(fig,'03_example_rasters')
            write_json(product / 'example_selection.json',selection_rows)

            fig, axes = plt.subplots(1,4,figsize=(15,7),layout='constrained')
            heatmap_rows = []
            for ax,cls in zip(axes,CLASSES):
                x = measured[(measured.optotagging_genotype == cls) & measured[PASS]].sort_values(['optotagging_first_spike_latency_ms','unit_id'])
                if len(x):
                    rates = np.stack([histograms[uid] for uid in x.unit_id])
                    centered = rates - x.optotagging_baseline_rate.to_numpy()[:,None]
                    normalized = centered / np.maximum(abs(centered).max(axis=1,keepdims=True),1e-12)
                    im = ax.imshow(normalized,aspect='auto',extent=[-20,30,len(x),0],cmap='RdBu_r',vmin=-1,vmax=1,interpolation='nearest',rasterized=True)
                    for rank,row in enumerate(x.itertuples(),1):
                        heatmap_rows.append(dict(genotype=cls,rank=rank,unit_id=row.unit_id,session_id=row.session_id,cohort=row.cohort))
                else:
                    ax.text(.5,.5,'No passing units',transform=ax.transAxes,ha='center')
                for pos in [0,10]: ax.axvline(pos,color='#222222',linewidth=.8,linestyle='--')
                ax.set(title=f'{NAMES[cls]} · {len(x)} passes',xlabel='Time from onset (ms)',ylabel='Units sorted by first-spike latency',xlim=(-20,30))
            fig.colorbar(im,ax=axes,shrink=.75,label='Baseline-subtracted rate, normalized within each unit')
            fig.suptitle('Population timing of accepted responses',fontsize=17)
            fig.supxlabel('VIS units in both published cohorts. Each row has its own amplitude scale. Dashed lines mark light onset and offset; WT passes remain unlabeled.',fontsize=10)
            save(fig,'04_population_timing')
            pd.DataFrame(heatmap_rows).to_csv(product / 'heatmap_unit_order.csv',index=False)

            ratios = [2.,2.5,3.,3.5,4.,5.]
            reliabilities = [.1,.2,.3,.4,.5,.6]
            sensitivity_rows = []
            fig,axes = plt.subplots(2,2,figsize=(11,9),layout='constrained')
            for ax,cls in zip(axes.flat,CLASSES):
                x = dev[dev.optotagging_genotype==cls]
                matrix = np.array([[int(((x[RATIO]>r)&(x[REL]>=p)).sum()) for r in ratios] for p in reliabilities])
                im = ax.imshow(matrix,cmap='Blues',aspect='auto',origin='lower')
                for i,p in enumerate(reliabilities):
                    for j,r in enumerate(ratios):
                        count = int(matrix[i,j])
                        ax.text(j,i,str(count),ha='center',va='center',color='white' if count>matrix.max()*.60 else '#222222')
                        sensitivity_rows.append(dict(genotype=cls,ratio_min=r,reliability_min=p,count=count,cohort=COHORTS[0]))
                ax.add_patch(Rectangle((ratios.index(rmin)-.5,reliabilities.index(pmin)-.5),1,1,fill=False,edgecolor='#d64b32',linewidth=3))
                ax.set(xticks=range(len(ratios)),xticklabels=ratios,yticks=range(len(reliabilities)),yticklabels=[f'{p:.0%}' for p in reliabilities],
                       xlabel='Require response ratio >',ylabel='Require trial reliability ≥',title=f'{NAMES[cls]} · {len(x):,} measured units')
                fig.colorbar(im,ax=ax,shrink=.8,label='Response passes')
            fig.suptitle('Threshold sensitivity on pretrain animals only',fontsize=17)
            fig.supxlabel('VIS units after fixed QC and pulse selection. Red box: current protocol. Counts diagnose sensitivity; they do not estimate label accuracy.',fontsize=10)
            save(fig,'05_threshold_sensitivity')
            pd.DataFrame(sensitivity_rows).to_csv(product / 'threshold_sensitivity.csv',index=False)

            fig,axes = plt.subplots(1,2,figsize=(13,6),layout='constrained')
            for ax,cohort,title in zip(axes,COHORTS,COHORT_NAMES):
                x = session_counts[(session_counts.cohort==cohort)&(session_counts.measured>0)].copy()
                x['fraction'] = x.response_pass / x.measured
                x = x.sort_values(['optotagging_genotype','fraction','session_id'])
                y = np.arange(len(x))
                ax.barh(y,x.fraction*100,color=[COLORS[c] for c in x.optotagging_genotype])
                ax.set(yticks=y,yticklabels=[f'{NAMES[r.optotagging_genotype]} · {r.session_id} · {r.light_source}' for r in x.itertuples()],
                       xlabel='Response passes / QC-passing VIS units (%)',title=title)
                ax.tick_params(axis='y',labelsize=7)
                ax.invert_yaxis()
                for i,row in enumerate(x.itertuples()):
                    ax.text(row.fraction*100+.2,i,f'{row.response_pass}/{row.measured}',va='center',fontsize=7)
                ax.set_xlim(0,max(x.fraction.max()*100*1.25,2))
            fig.suptitle('Response passes vary across animals and recording protocols',fontsize=16)
            fig.supxlabel('WT passes are controls, not cell-type labels. Animals without 10 ms pulses are omitted. LED/laser labels follow the documented VC session-ID boundary.',fontsize=9)
            save(fig,'06_animal_controls')

            prelight = pd.DataFrame(prelight_rows)
            prelight.to_csv(product / 'prelight_control_units.csv',index=False)
            prelight_summary = []
            for cohort in COHORTS:
                for cls in CLASSES:
                    x = prelight[(prelight.cohort==cohort) & (prelight.genotype==cls)]
                    if len(x):
                        prelight_summary.append(dict(cohort=cohort,genotype=cls,measured=len(x),actual_pass=int(x.actual_pass.sum()),
                                                     prelight_pass=int(x.prelight_pass.sum())))
            control = pd.DataFrame(prelight_summary)
            fig,axes = plt.subplots(2,2,figsize=(12,9),layout='constrained')
            for k,cohort in enumerate(COHORTS):
                group = control[control.cohort==cohort].reset_index(drop=True)
                positions = np.arange(len(group))
                for j,(scale,ylabel) in enumerate([(np.ones(len(group)),'Units passing response criteria'),
                                                   (100/group.measured.to_numpy(),'Response passes / measured VIS units (%)')]):
                    ax = axes[k,j]
                    for delta,key,color,title in [(-.18,'actual_pass','#287ca5','Actual light response'),
                                                   (.18,'prelight_pass','#a6adb4','Two windows before light')]:
                        values = group[key].to_numpy()*scale
                        ax.bar(positions+delta,values,.34,color=color,label=title)
                        for i,value in enumerate(values):
                            ax.annotate(str(int(group[key].iloc[i])) if j==0 else f'{value:.1f}%',
                                        (i+delta,value),xytext=(0,4),textcoords='offset points',ha='center',fontsize=9)
                    ax.set(xticks=positions,xticklabels=[NAMES[c] for c in group.genotype],ylabel=ylabel,title=COHORT_NAMES[k])
                    ax.margins(y=.25)
                    ax.legend(fontsize=9)
            fig.suptitle('How often can the same criteria pass before the light?',fontsize=17)
            fig.supxlabel('VIS units. Control: baseline −20 to −12 ms, mock response −10 to −2 ms. Same fixed response gates; no held-out threshold tuning.\nThis is a background-fluctuation diagnostic, not a calibrated false-discovery estimate.',fontsize=10)
            save(fig,'07_prelight_control')
            control.to_csv(product / 'prelight_control_summary.csv',index=False)

            with PdfPages(product / 'vc_tagging_diagnostics.pdf') as pdf:
                for _,fig in figures: pdf.savefig(fig,bbox_inches='tight')
            for _,fig in figures: plt.close(fig)
            wt = measured[measured.optotagging_genotype=='wt']
            report = dict(input_units=len(labels),input_sessions=labels.session_id.nunique(),input_animals=labels.subject_id.nunique(),
                          vis_units=len(vis),vis_measured=len(measured),vis_positive=int(vis[POS].sum()),
                          all_region_positive=int(labels[POS].sum()),
                          wt_vis_measured=len(wt),wt_vis_pass=int(wt[PASS].sum()),
                          wt_vis_measured_animals=wt.subject_id.nunique(),wt_vis_pass_animals=wt[wt[PASS]].subject_id.nunique(),
                          raster_reconstruction_units=reconstructed,vis_coverage=summary_rows,
                          prelight_control=prelight_summary,
                          figures=[name for name,_ in figures],
                          limitations=['No independent cell-identity ground truth: pass rates are not accuracy estimates.',
                                       'WT response passes diagnose nonspecific responses and do not directly estimate false discovery in transgenic mice.',
                                       'Old-vs-new comparison changes pulse selection, QC, spike counting, and thresholds together.',
                                       'Unit yield precedes the downstream non-opto activity-availability check.',
                                       'Both cohorts are shown descriptively; threshold sensitivity and example selection use pretrain animals only.',
                                       'The pre-light comparison uses two 8 ms windows separated by 2 ms; the actual protocol windows are separated by 3 ms.',
                                       'LED/laser hardware and session type are confounded with the published cohort boundary.'])
            write_json(product / 'report.json',report)
            write_json(product / 'validation.json',dict(decisions_match_frozen_protocol=True,genotype_assignment_verified=True,
                       old_label_attrition_partitions_verified=True,raster_baseline_and_evoked_counts_match=True,
                       measured_vis_units_verified=reconstructed))
            execution['finished_utc'] = datetime.now(timezone.utc).isoformat()
            execution['computation_status'] = 'completed'
            write_json(product / 'execution.json',execution)
            recipe = dict(**config,files={str(p.relative_to(product)):file_digest(p) for p in sorted(product.rglob('*')) if p.is_file()})
            aid = store.publish_directory(product,'analyses',recipe,label='VC tagging diagnostic figures',parents=[{'kind':'analyses','id':args.artifact_id}])
            receipt = read_receipt(store,'analyses',aid)
            result = dict(computation_status='completed',artifact_id=aid,artifact_path=str(store.path('analyses',aid)),
                          tracking_status=receipt['state'] if receipt else 'not_registered',wandb_url=receipt.get('url') if receipt else None)
            write_json(work / 'status.json',result)
            print(json.dumps(result),flush=True)
            print(json.dumps(report),flush=True)
    except BaseException as exc:
        write_json(work / 'status.json',dict(computation_status='failed',error=type(exc).__name__,message=str(exc)))
        raise


if __name__ == '__main__':
    main()
