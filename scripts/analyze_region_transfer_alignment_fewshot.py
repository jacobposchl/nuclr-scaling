"""Dataset transfer, training-only epoch alignment, and paired few-shot probes.

Execute only as a noninteractive step in an already allocated Slurm job.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

from scripts.analyze_42m_epochs import EPOCHS, VARIANTS, load_entries
from scripts.analyze_42m_rates_centroids import verified_file
from scripts.analyze_frozen_epoch_probes import ANCHORS, REFERENCE, NAMES, validate_folds, fit_frozen
from scripts.compare_e10_visual_regions import DATASETS, REGIONS, read_dataset
from scripts.plot_visual_region_decoding_epochs import write_csv

FROZEN = 'ad63030d59bfcbfd7a0f00a1f7b8027c22d091ee9bdbd12a59fe1dfb6221e262'
KS = (1, 3, 10)
REPEATS = 20
RIDGE = .01
METHODS = ('Raw frozen', 'Shift + scale', 'Shift + scale + rotation', 'Refitted')
COLORS = ('#b84c4c', '#d09930', '#36846c', '#555555')


def tag(variant, dataset):
    return variant.replace(' ', '-') + '-' + NAMES[dataset]


def load_cohort(folder):
    import numpy as np
    with np.load(Path(folder)/'cohort.npz', allow_pickle=False) as data:
        return {k: data[k].copy() for k in data.files}


def bootstrap_plan(labels, animals, repeats=2000):
    """Resample entire target animals, conditional on all six classes present."""
    import numpy as np
    groups, ids = np.unique(animals, return_inverse=True)
    counts = np.zeros((len(groups), 6))
    np.add.at(counts, (ids, labels), 1)
    rng = np.random.default_rng(42)
    chunks = []
    while sum(len(c) for c in chunks) < repeats:
        weights = rng.multinomial(len(groups), np.full(len(groups), 1/len(groups)), size=repeats)
        chunks.append(weights[np.all(weights @ counts > 0, axis=1)])
    weights = np.concatenate(chunks)[:repeats]
    return ids, counts, weights, weights @ counts


def correct_counts(labels, predicted, ids, n_animals):
    import numpy as np
    predicted = np.atleast_2d(predicted)
    out = np.zeros((len(predicted), n_animals, 6))
    for i, p in enumerate(predicted):
        np.add.at(out[i], (ids, labels), p == labels)
    return out


def summarize_counts(correct, counts, weights, denominator):
    import numpy as np
    draws = np.random.default_rng(137).integers(len(correct), size=len(weights))
    boot = np.einsum('ba,bac->bc', weights, correct[draws]) / denominator
    accuracy = np.mean(correct.sum(axis=1) / counts.sum(axis=0), axis=1)
    low, high = np.quantile(boot.mean(axis=1), [.025, .975])
    return dict(balanced_accuracy=float(accuracy.mean()), bootstrap_low=float(low), bootstrap_high=float(high),
                draw_p10=float(np.quantile(accuracy, .1)), draw_p90=float(np.quantile(accuracy, .9)))


def sample_labels(labels, folds, dataset_index, repeats=REPEATS):
    """Nested k, same sampled identities for every checkpoint and model size."""
    import numpy as np
    out = np.empty((5, repeats, 6, max(KS)), dtype=np.int64)
    for fold in range(5):
        for repeat in range(repeats):
            rng = np.random.default_rng(np.random.SeedSequence([281, dataset_index, fold, repeat]))
            for region in range(6):
                eligible = np.flatnonzero((folds != fold) & (labels == region))
                if len(eligible) < max(KS):
                    raise ValueError('Fewer than ten training neurons in a region')
                out[fold, repeat, region] = rng.choice(eligible, max(KS), replace=False)
    return out


def ridge_head(x, labels, alpha=RIDGE, balanced=False):
    """Mean squared one-hot loss + alpha*||W||^2; unpenalized intercept.

    The dual solve makes 6--60 labeled examples inexpensive. No target data or
    target labels enter fitting. Full-shot control has equal total class weight.
    """
    import numpy as np
    n, d = x.shape
    y = np.eye(6)[labels]
    counts = np.bincount(labels, minlength=6)
    if np.any(counts == 0):
        raise ValueError('Every training class must be represented')
    weights = 1/(6*counts[labels]) if balanced else np.full(n, 1/n)
    mean_x, mean_y = weights @ x, weights @ y
    xc, yc = (x-mean_x)*np.sqrt(weights[:, None]), (y-mean_y)*np.sqrt(weights[:, None])
    if n < d:
        coef = xc.T @ np.linalg.solve(xc @ xc.T + alpha*np.eye(n), yc)
    else:
        coef = np.linalg.solve(xc.T @ xc + alpha*np.eye(d), xc.T @ yc)
    return coef, mean_y-mean_x@coef


def source_scale(x):
    """One scalar: RMS Euclidean deviation in unlabeled source training data."""
    import numpy as np
    scale = np.sqrt(np.mean(np.sum((x-x.mean(axis=0))**2, axis=1)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Degenerate source embeddings')
    return float(scale)


def fit_alignment(x, y, rotate=False):
    """Map later x to anchor y, using paired training neurons only."""
    import numpy as np
    mx, my = x.mean(axis=0), y.mean(axis=0)
    xc, yc = x-mx, y-my
    cross = xc.T @ yc
    norm = float(np.sum(xc**2))
    if rotate:
        u, singular, vt = np.linalg.svd(cross, full_matrices=False)
        rotation, numerator = u@vt, singular.sum()
    else:
        rotation, numerator = np.eye(x.shape[1]), np.trace(cross)
    scale = max(0., float(numerator/norm))
    return mx, my, scale, rotation


def alignment_from_statistics(mx, my, cross, norm, rotate):
    import numpy as np
    if norm <= 0:
        raise ValueError('Degenerate alignment training cohort')
    if rotate:
        u, singular, vt = np.linalg.svd(cross, full_matrices=False)
        rotation, numerator = u@vt, singular.sum()
    else:
        rotation, numerator = np.eye(len(mx)), np.trace(cross)
    return mx, my, max(0., float(numerator/norm)), rotation


def aligned_scores(x, alignment, weights, intercept):
    mx, my, scale, rotation = alignment
    # Rotate the small decoder matrix, avoiding materializing all aligned neurons.
    return (x-mx) @ (scale*rotation@weights.T) + my@weights.T + intercept


def prepare(task):
    import numpy as np
    from src.artifacts.store import ArtifactStore, digest, write_json
    root, entries, variant, dataset, cache, output = task
    store = ArtifactStore(root)
    cache, output = Path(cache)/tag(variant, dataset), Path(output)/tag(variant, dataset)
    cache.mkdir(parents=True)
    output.mkdir(parents=True)
    prefix = f'region-{dataset}/'
    files = {n: verified_file(store, 'analyses', REFERENCE, prefix+n) for n in
             ('predictions.npz', 'cohort.csv', 'index.json', 'consumed_payloads.json')}
    rows_ref = list(csv.DictReader(files['cohort.csv'].open()))
    index = json.loads(files['index.json'].read_text())
    prior = json.loads(files['consumed_payloads.json'].read_text())
    with np.load(files['predictions.npz'], allow_pickle=False) as data:
        cohort = {k: data[k].copy() for k in ('unit_uid', 'labels', 'animal', 'folds')}
        names = list(data['model_names'])
        fresh = {f'E{e["epoch"]}': np.searchsorted(REGIONS, data[f'model_{names.index(e["label"])}_predictions'])
                 for e in entries}
    validate_folds(cohort['labels'], cohort['animal'], cohort['folds'])
    for key, column in [('unit_uid', 'unit_uid'), ('labels', 'area'), ('animal', 'animal')]:
        np.testing.assert_array_equal(cohort[key], [r[column] for r in rows_ref])
    np.testing.assert_array_equal(cohort['folds'], [int(r['fold']) for r in rows_ref])
    cohort['labels'] = np.searchsorted(REGIONS, cohort['labels'])
    np.savez_compressed(cache/'cohort.npz', **cohort)
    np.savez_compressed(output/'cohort.npz', **cohort)
    write_csv(output/'cohort.csv', rows_ref)
    np.savez_compressed(cache/'fresh.npz', **fresh)
    frozen_path = verified_file(store, 'analyses', FROZEN, tag(variant,dataset)+'/frozen_probes.npz')
    with np.load(frozen_path, allow_pickle=False) as data:
        np.testing.assert_array_equal(data['classes'], REGIONS)
        np.savez_compressed(cache/'anchors.npz', **{k: data[k] for k in data.files})
    reference_rows, reference_pooling, provenance = None, None, []
    for entry in entries:
        rows, x, pooling, payloads = read_dataset(store, entry, dataset)
        old = next(r for r in prior if r['model'] == entry['label'])
        if old['collection_id'] != entry['collection_id'] or payloads != old['consumed_payloads']:
            raise ValueError('Published input provenance changed')
        if digest(pooling) != index['pooling_identity']:
            raise ValueError('Changed averaging windows')
        if reference_rows is not None and (rows != reference_rows or pooling != reference_pooling):
            raise ValueError('Changed metadata, ordering or averaging windows')
        reference_rows, reference_pooling = rows, pooling
        lookup = {r['unit_uid']: i for i,r in enumerate(rows)}
        selected = []
        for row in rows_ref:
            i = lookup[row['unit_uid']]
            if rows[i]['subject_uid'] != row['animal'] or rows[i]['firing_rate_hz'] != float(row['firing_rate_hz']):
                raise ValueError('Changed animal identity or firing rate')
            selected.append(i)
        if x.shape[1] != (256 if variant == VARIANTS[0] else 512):
            raise ValueError('Wrong embedding dimension')
        np.save(cache/f'E{entry["epoch"]}.npy', x[selected].astype(np.float64))
        provenance.append(dict(model=entry['label'], collection_id=entry['collection_id'], consumed_payloads=payloads))
        print(f'PREPARED {variant} {NAMES[dataset]} E{entry["epoch"]}', flush=True)
    samples = sample_labels(cohort['labels'], cohort['folds'], DATASETS.index(dataset))
    np.save(cache/'samples.npy', samples)
    np.savez_compressed(output/'fewshot_sample_indices.npz', indices=samples, ks=KS)
    write_json(output/'consumed_payloads.json', provenance)
    return dict(variant=variant, dataset=dataset, cohort_identity=index['cohort_identity'],
                pooling_identity=index['pooling_identity'], neurons=len(rows_ref), animals=len(set(cohort['animal'])))


def transfer_fewshot(task):
    import numpy as np
    from src.artifacts.store import write_json
    variant, epoch, cache, output = task
    cache, output = Path(cache), Path(output)
    folder = output/f'{variant.replace(" ", "-")}-E{epoch}'
    folder.mkdir()
    cohorts = {d: load_cohort(cache/tag(variant,d)) for d in DATASETS}
    matrices = {d: np.load(cache/tag(variant,d)/f'E{epoch}.npy', mmap_mode='r') for d in DATASETS}
    # Full dataset separation also prevents accidental animal overlap off diagonal.
    for i, source in enumerate(DATASETS):
        for target in DATASETS[i+1:]:
            if set(cohorts[source]['animal']) & set(cohorts[target]['animal']):
                raise ValueError('Cross-dataset animal overlap requires a new grouped protocol')
    plans = {d: bootstrap_plan(cohorts[d]['labels'], cohorts[d]['animal']) for d in DATASETS}
    metrics, head_arrays, pred_arrays, count_arrays = [], {}, {}, {}
    for source in DATASETS:
        c, x = cohorts[source], matrices[source]
        w, b = fit_frozen(x, np.array(REGIONS)[c['labels']], c['animal'], c['folds'])
        head_arrays[NAMES[source]+'_lda_weights'], head_arrays[NAMES[source]+'_lda_intercepts'] = w, b
        lda = {d: np.empty(len(cohorts[d]['labels']), dtype=np.uint8) for d in DATASETS}
        full = {d: np.empty_like(lda[d]) for d in DATASETS}
        few = {d: np.empty((len(KS), REPEATS, len(lda[d])), dtype=np.uint8) for d in DATASETS}
        sampled = np.load(cache/tag(variant,source)/'samples.npy')
        few_weights, few_bias, full_weights, full_bias, scales = [], [], [], [], []
        for fold in range(5):
            train = c['folds'] != fold
            scale = source_scale(x[train])
            scales.append(scale)
            fw, fb = ridge_head(x[train]/scale, c['labels'][train], balanced=True)
            full_weights.append(fw/scale)
            full_bias.append(fb)
            weights, biases = [], []
            for k in KS:
                for repeat in range(REPEATS):
                    ids = sampled[fold, repeat, :, :k].reshape(-1)
                    if np.any(c['folds'][ids] == fold):
                        raise ValueError('Few-shot label leakage')
                    rw, rb = ridge_head(x[ids]/scale, c['labels'][ids])
                    weights.append(rw/scale)
                    biases.append(rb)
            stacked = np.concatenate(weights, axis=1)
            intercepts = np.concatenate(biases)
            few_weights.append(np.stack(weights))
            few_bias.append(np.stack(biases))
            for target in DATASETS:
                test = cohorts[target]['folds'] == fold
                xt = matrices[target][test]
                lda[target][test] = (xt@w[fold].T+b[fold]).argmax(axis=1)
                full[target][test] = (xt@(fw/scale)+fb).argmax(axis=1)
                values = (xt@stacked+intercepts).reshape(len(xt), len(KS), REPEATS, 6).argmax(axis=3)
                few[target][:, :, test] = values.transpose(1,2,0)
        with np.load(cache/tag(variant,source)/'fresh.npz', allow_pickle=False) as old:
            np.testing.assert_array_equal(lda[source], old[f'E{epoch}'])
        head_arrays[NAMES[source]+'_few_weights'] = np.stack(few_weights)
        head_arrays[NAMES[source]+'_few_intercepts'] = np.stack(few_bias)
        head_arrays[NAMES[source]+'_full_ridge_weights'] = np.stack(full_weights)
        head_arrays[NAMES[source]+'_full_ridge_intercepts'] = np.stack(full_bias)
        head_arrays[NAMES[source]+'_source_scale'] = scales
        for target in DATASETS:
            labels = cohorts[target]['labels']
            ids, counts, bootstrap_weights, denominator = plans[target]
            for method, predictions, k in [('LDA', lda[target][None,:], 0),
                                          ('Ridge full', full[target][None,:], 0)]+[
                                          ('Ridge few', few[target][ki], k) for ki,k in enumerate(KS)]:
                correct = correct_counts(labels, predictions, ids, len(counts))
                key = f'{NAMES[source]}_to_{NAMES[target]}_{method.replace(" ", "-")}_k{k}'
                pred_arrays[key], count_arrays[key] = predictions, correct
                metrics.append(dict(variant=variant, epoch=epoch, source=source, target=target,
                    method=method, k=k, repeats=len(predictions), neurons=len(labels), animals=len(counts),
                    **summarize_counts(correct, counts, bootstrap_weights, denominator)))
        print(f'TRANSFER + FEWSHOT {variant} E{epoch} source={NAMES[source]}', flush=True)
    np.savez_compressed(folder/'heads.npz', classes=REGIONS, ks=KS, **head_arrays)
    np.savez_compressed(folder/'predictions.npz', **pred_arrays)
    np.savez_compressed(folder/'correct_counts.npz', **count_arrays)
    write_csv(folder/'metrics.csv', metrics)
    write_json(folder/'index.json', dict(variant=variant, epoch=epoch, metrics=metrics, diagonal_exactly_reproduced=True))
    return dict(kind='transfer_fewshot', variant=variant, epoch=epoch, metrics=metrics)


def align_epochs(task):
    import numpy as np
    from src.artifacts.store import write_json
    variant, dataset, cache, output = task
    cache, output = Path(cache)/tag(variant,dataset), Path(output)/tag(variant,dataset)
    output.mkdir()
    c = load_cohort(cache)
    x = {e: np.load(cache/f'E{e}.npy', mmap_mode='r') for e in EPOCHS}
    with np.load(cache/'anchors.npz', allow_pickle=False) as data:
        probes = {k: data[k].copy() for k in data.files}
    with np.load(cache/'fresh.npz', allow_pickle=False) as data:
        fresh = {e: data[f'E{e}'].copy() for e in EPOCHS}
    ids, counts, bootweights, denominator = bootstrap_plan(c['labels'], c['animal'])
    metrics, arrays, maps, counts_out, residuals = [], {}, {}, {}, []
    for anchor in ANCHORS:
        y, w, b = x[anchor], probes[f'E{anchor}_weights'], probes[f'E{anchor}_intercepts']
        for epoch in EPOCHS:
            if epoch < anchor:
                continue
            later = x[epoch]
            predictions = {m: np.empty(len(y), dtype=np.uint8) for m in METHODS[:-1]}
            predictions['Refitted'] = fresh[epoch]
            # Total minus held-out sufficient statistics: each training fit sees no test neurons.
            sumx, sumy = later.sum(axis=0), y.sum(axis=0)
            total_cross, total_norm = later.T@y, float(np.sum(later**2))
            for fold in range(5):
                test = c['folds'] == fold
                xt, yt = later[test], y[test]
                predictions['Raw frozen'][test] = (xt@w[fold].T+b[fold]).argmax(axis=1)
                sx, sy = sumx-xt.sum(axis=0), sumy-yt.sum(axis=0)
                n = len(y)-len(yt)
                mx, my = sx/n, sy/n
                cross = total_cross-xt.T@yt-n*np.outer(mx,my)
                norm = total_norm-float(np.sum(xt**2))-n*float(mx@mx)
                for rotate, method in [(False,METHODS[1]),(True,METHODS[2])]:
                    if epoch == anchor:
                        alignment = (mx, mx.copy(), 1., np.eye(later.shape[1]))
                    else:
                        alignment = alignment_from_statistics(mx,my,cross,norm,rotate)
                    score = aligned_scores(xt, alignment, w[fold], b[fold])
                    predictions[method][test] = score.argmax(axis=1)
                    ax, ay, scale, rotation = alignment
                    key = f'E{anchor}_at_E{epoch}_fold{fold}_rotate{int(rotate)}'
                    maps[key+'_means'] = np.stack([ax,ay])
                    maps[key+'_scale'] = np.array(scale)
                    # Identity rotations need not be duplicated; other maps saved at fit precision.
                    if rotate and epoch != anchor:
                        maps[key+'_rotation'] = rotation
                    maps[key+'_aligned_probe_weights'] = (scale*rotation@w[fold].T).T
                    maps[key+'_aligned_probe_intercepts'] = ay@w[fold].T+b[fold]-ax@(scale*rotation@w[fold].T)
                    # Held-out geometric residual, independent of region labels.
                    xtc, ytc = xt-ax, yt-ay
                    error = float(np.sum(ytc**2)+scale**2*np.sum(xtc**2)-2*scale*np.sum(rotation*(xtc.T@ytc)))
                    residuals.append(dict(variant=variant,dataset=dataset,anchor=anchor,epoch=epoch,
                        fold=fold,method=method,scale=scale,held_out_normalized_squared_error=max(0.,error/float(np.sum(ytc**2)))))
            for method, prediction in predictions.items():
                if epoch == anchor:
                    np.testing.assert_array_equal(prediction, fresh[anchor])
                correct = correct_counts(c['labels'], prediction, ids, len(counts))
                key = f'E{anchor}_at_E{epoch}_{method.replace(" ", "-")}'
                arrays[key], counts_out[key] = prediction, correct
                metrics.append(dict(variant=variant,dataset=dataset,anchor=anchor,epoch=epoch,method=method,
                    **summarize_counts(correct,counts,bootweights,denominator)))
            print(f'ALIGNED {variant} {NAMES[dataset]} E{epoch}->E{anchor}', flush=True)
    np.savez_compressed(output/'predictions.npz', **arrays)
    np.savez_compressed(output/'correct_counts.npz', **counts_out)
    np.savez_compressed(output/'maps.npz', **maps)
    write_csv(output/'metrics.csv', metrics)
    write_csv(output/'geometric_residuals.csv', residuals)
    write_json(output/'index.json', dict(variant=variant,dataset=dataset,metrics=metrics))
    return dict(kind='alignment',variant=variant,dataset=dataset,metrics=metrics)


def paired_differences(stage, cache, results):
    """Paired model-size and E10-to-E30 changes; target animals + label draw."""
    import numpy as np
    rows = []
    def difference(a,b,labels,animals,**key):
        _,counts,weights,denom = bootstrap_plan(labels,animals)
        if a.shape != b.shape:
            raise ValueError('Unpaired comparison')
        delta = b-a
        draws = np.random.default_rng(137).integers(len(delta),size=len(weights))
        values = (np.einsum('ba,bac->bc',weights,delta[draws])/denom).mean(axis=1)
        low,high = np.quantile(values,[.025,.975])
        rows.append(dict(**key,difference=float(np.mean(delta.sum(axis=1)/counts.sum(axis=0))),
                         bootstrap_low=float(low),bootstrap_high=float(high)))
    for target in DATASETS:
        c = load_cohort(Path(cache)/tag(VARIANTS[0],target))
        for other in VARIANTS[1:]:
            d = load_cohort(Path(cache)/tag(other,target))
            for key in c:
                np.testing.assert_array_equal(c[key],d[key])
        for epoch in EPOCHS:
            paths = [stage/'transfer_fewshot'/f'{v.replace(" ","-")}-E{epoch}'/'correct_counts.npz' for v in VARIANTS]
            with np.load(paths[0],allow_pickle=False) as a, np.load(paths[1],allow_pickle=False) as b:
                for key in a.files:
                    if f'_to_{NAMES[target]}_' in key:
                        difference(a[key],b[key],c['labels'],c['animal'],analysis='transfer_fewshot',
                                   comparison='42M minus 10M',epoch=epoch,target=target,series=key,variant='both')
        for variant in VARIANTS:
            paths = [stage/'transfer_fewshot'/f'{variant.replace(" ","-")}-E{e}'/'correct_counts.npz' for e in (10,30)]
            with np.load(paths[0],allow_pickle=False) as a, np.load(paths[1],allow_pickle=False) as b:
                for key in a.files:
                    if f'_to_{NAMES[target]}_' in key:
                        difference(a[key],b[key],c['labels'],c['animal'],analysis='transfer_fewshot',
                                   comparison='E30 minus E10',epoch=30,target=target,series=key,variant=variant)
            with np.load(stage/'alignment'/tag(variant,target)/'correct_counts.npz',allow_pickle=False) as data:
                for anchor in ANCHORS:
                    base=f'E{anchor}_at_E30_'
                    for method in METHODS[1:]:
                        difference(data[base+'Raw-frozen'], data[base+method.replace(' ','-')],c['labels'],c['animal'],
                            analysis='alignment',comparison='aligned minus raw' if method!='Refitted' else 'refitted minus raw',
                            epoch=30,target=target,series=f'E{anchor} {method}',variant=variant)
    write_csv(stage/'paired_differences.csv',rows)
    return rows


def render(stage, results):
    import matplotlib.pyplot as plt
    records = [r for result in results if result['kind']=='transfer_fewshot' for r in result['metrics']]
    aligned = [r for result in results if result['kind']=='alignment' for r in result['metrics']]
    plots=[]
    def save(fig,stem,footer):
        fig.text(.5,.025,footer,ha='center',va='bottom',fontsize=9,linespacing=1.5)
        for ext in ('png','pdf','svg'):
            fig.savefig(stage/f'{stem}.{ext}',dpi=190,facecolor='white')
        plt.close(fig)
        plots.append(stem+'.png')
    def decorate(ax):
        ax.set(ylim=(0,102),xticks=EPOCHS,xlim=(4,31))
        ax.axhline(100/6,color='#999999',ls=':',lw=1)
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',alpha=.2)
    fig,axes=plt.subplots(3,3,figsize=(14,12),sharex=True,sharey=True)
    fig.subplots_adjust(left=.09,right=.985,top=.84,bottom=.14,hspace=.28,wspace=.14)
    for i,source in enumerate(DATASETS):
        for j,target in enumerate(DATASETS):
            ax=axes[i,j]
            for variant,color in zip(VARIANTS,('#3476b5','#d07830')):
                rows=sorted([r for r in records if r['method']=='LDA' and r['source']==source and r['target']==target
                             and r['variant']==variant],key=lambda r:r['epoch'])
                ax.plot(EPOCHS,[100*r['balanced_accuracy'] for r in rows],color=color,marker='o',label=variant)
                ax.fill_between(EPOCHS,[100*r['bootstrap_low'] for r in rows],[100*r['bootstrap_high'] for r in rows],color=color,alpha=.12)
            decorate(ax)
            ax.set_title(f'{NAMES[source]} → {NAMES[target]}'+(' · within dataset' if source==target else ''))
            if j==0: ax.set_ylabel('Balanced accuracy (%)')
            if i==2: ax.set_xlabel('Epoch')
    fig.suptitle('Does the regional decoder transfer between datasets?\nSix shared visual areas · frozen source-dataset decoder',fontsize=17,y=.98)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.91),ncols=2,frameon=False)
    save(fig,'cross_dataset_transfer','LDA with equal class priors; five source animal folds, corresponding held-out target fold. No target adaptation.\n'
         'Shading: target-animal bootstrap 95% intervals conditional on fitted probes. Encoder pretraining includes all animals and datasets.')
    for anchor in ANCHORS:
        fig,axes=plt.subplots(2,3,figsize=(14,9),sharex=True,sharey=True)
        fig.subplots_adjust(left=.09,right=.985,top=.80,bottom=.18,hspace=.26,wspace=.14)
        for i,variant in enumerate(VARIANTS):
            for j,dataset in enumerate(DATASETS):
                ax=axes[i,j]
                for method,color in zip(METHODS,COLORS):
                    rows=sorted([r for r in aligned if r['variant']==variant and r['dataset']==dataset and
                                 r['anchor']==anchor and r['method']==method],key=lambda r:r['epoch'])
                    xx=[r['epoch'] for r in rows]
                    ax.plot(xx,[100*r['balanced_accuracy'] for r in rows],label=method,color=color,
                            marker='o',ls='--' if method=='Refitted' else '-')
                    ax.fill_between(xx,[100*r['bootstrap_low'] for r in rows],[100*r['bootstrap_high'] for r in rows],color=color,alpha=.08)
                decorate(ax)
                if i==0: ax.set_title(NAMES[dataset])
                if j==0: ax.set_ylabel(variant+'\nBalanced accuracy (%)')
                if i==1: ax.set_xlabel('Embedding checkpoint epoch')
        fig.suptitle(f'Can alignment restore the frozen E{anchor} decoder?\nTransforms fitted only on paired neurons from training animals',fontsize=17,y=.98)
        fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.89),ncols=4,frameon=False)
        save(fig,f'epoch_alignment_E{anchor}','Shift + scale: translation and one positive scalar. Rotation: orthogonal Procrustes, permitting reflections.\n'
             'No held-out neurons or region labels used to fit alignment. Shading: target-animal bootstrap 95% intervals.\n'
             'Recovery supports coordinate drift; incomplete recovery does not by itself imply loss of region information.')
    for cross in (False,True):
        fig,axes=plt.subplots(2,3,figsize=(14,9),sharex=True,sharey=True)
        fig.subplots_adjust(left=.09,right=.985,top=.80,bottom=.18,hspace=.26,wspace=.14)
        # Within dataset: columns are targets. Transfer plot uses each Allen source to IBL plus VB to VC.
        pairs=list(zip(DATASETS,DATASETS)) if not cross else [(DATASETS[0],DATASETS[1]),(DATASETS[0],DATASETS[2]),(DATASETS[1],DATASETS[2])]
        for i,variant in enumerate(VARIANTS):
            for j,(source,target) in enumerate(pairs):
                ax=axes[i,j]
                for k,color in zip((*KS,0),('#a4bfd9','#3476b5','#17436c','#555555')):
                    method='Ridge few' if k else 'Ridge full'
                    rows=sorted([r for r in records if r['variant']==variant and r['source']==source and r['target']==target
                                 and r['method']==method and r['k']==k],key=lambda r:r['epoch'])
                    ax.plot(EPOCHS,[100*r['balanced_accuracy'] for r in rows],color=color,marker='o',
                            ls='-' if k else '--',label=f'{k} per region' if k else 'All training labels (same ridge)')
                    ax.fill_between(EPOCHS,[100*r['bootstrap_low'] for r in rows],[100*r['bootstrap_high'] for r in rows],color=color,alpha=.09)
                decorate(ax)
                if i==0: ax.set_title(NAMES[target] if not cross else f'{NAMES[source]} → {NAMES[target]}')
                if j==0: ax.set_ylabel(variant+'\nBalanced accuracy (%)')
                if i==1: ax.set_xlabel('Epoch')
        fig.suptitle(('Few-shot transfer between datasets' if cross else 'How much region information is accessible with very few labels?')+
                     '\n1, 3, or 10 labeled neurons per region · same draws across epochs and sizes',fontsize=16,y=.98)
        fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.89),ncols=4,frameon=False)
        save(fig,'fewshot_transfer' if cross else 'fewshot_within_dataset',
             '20 nested label draws per animal fold. Ridge decoder, fixed regularization; unlabeled source training neurons set one RMS scale.\n'
             'Shading jointly resamples target animals and label draws. All comparisons hold out probe animals, not encoder-pretraining animals.\n'
             'All nine source–target combinations are saved; no labels or adaptation from the target dataset in transfer tests.')
    return plots


def main():
    parser=argparse.ArgumentParser(__doc__)
    for name in ('store','extractions','work'):
        parser.add_argument('--'+name,required=True,type=Path)
    args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        raise RuntimeError('Use an existing allocation, never the login node')
    if int(os.environ.get('SLURM_CPUS_PER_TASK','0'))<6:
        raise RuntimeError('Need six allocated CPU workers')
    import matplotlib
    matplotlib.use('Agg')
    from src.artifacts.store import ArtifactStore, implementation_stamp, file_digest, write_json
    start=time.monotonic()
    args.work.mkdir(parents=True,exist_ok=True)
    def status(state,**extra):
        value=dict(state=state,elapsed_seconds=time.monotonic()-start,updated_at=datetime.now(timezone.utc).isoformat(),
                   job_id=os.environ['SLURM_JOB_ID'],step_id=os.environ['SLURM_STEP_ID'])
        value.update(extra)
        write_json(args.work/'status.tmp.json',value)
        (args.work/'status.tmp.json').replace(args.work/'status.json')
        print(json.dumps(value),flush=True)
    try:
        status('validating')
        store=ArtifactStore(args.store)
        source=implementation_stamp()
        entries=load_entries(store,args.extractions)
        recipe=dict(operation='nuclr_region_transfer_alignment_fewshot_v1',reference=REFERENCE,frozen_reference=FROZEN,
            entries=[dict(label=e['label'],variant=e['variant'],epoch=e['epoch'],collection_id=e['collection_id']) for e in entries],
            epochs=EPOCHS,anchors=ANCHORS,regions=REGIONS,variants=VARIANTS,
            cohort='published positive-rate six-region cohorts; identical five animal folds and averaging windows',
            transfer='source-only uniform-prior shrinkage LDA; five source fold models predict corresponding target fold; no target adaptation',
            alignment='training-animal-only paired least squares: translation+positive isotropic scale, then orthogonal Procrustes with scale; labels unused',
            fewshot=dict(k=KS,repeats=REPEATS,unit='neurons per region',sampling='uniform neurons without replacement; nested k; paired across models and epochs',
                head='one-hot ridge regression, unpenalized intercept; mean squared loss',alpha=RIDGE,
                preprocessing='single RMS Euclidean deviation from all unlabeled source-training neurons; no target statistics',
                fullshot_control='same ridge objective, equal total class weights',hyperparameters='fixed in advance, no target tuning'),
            uncertainty='2000 target-animal bootstraps conditional on all six classes present; fewshot also resamples one paired label-draw index; no encoder-seed uncertainty',
            limitations='encoder saw all animals/datasets; probe animals held out; IBL VISal only three animals; dimensions differ with model size; fixed ridge regularization',
            implementation=source,script_sha256=file_digest(__file__),
            helper_sha256={p.name:file_digest(p) for p in Path(__file__).parent.glob('*.py')})
        parents=[dict(kind='analyses',id=i) for i in (REFERENCE,FROZEN)]+[dict(kind='collections',id=e['collection_id']) for e in entries]
        with store.build('analyses',recipe,'Region transfer, epoch alignment and few-shot scaling',parents) as (stage,aid):
            if stage is not None:
                cache=args.work/('cache-'+aid[:12])
                cache.mkdir()
                for name in ('cohorts','transfer_fewshot','alignment'):
                    (stage/name).mkdir()
                prep=[(str(args.store),[e for e in entries if e['variant']==v],v,d,str(cache),str(stage/'cohorts'))
                      for v in VARIANTS for d in DATASETS]
                with ProcessPoolExecutor(max_workers=6,mp_context=mp.get_context('spawn')) as pool:
                    status('preparing',completed=0,total=6)
                    prepared=[]
                    for future in as_completed([pool.submit(prepare,t) for t in prep]):
                        prepared.append(future.result())
                        status('preparing',completed=len(prepared),total=6)
                    # Assert paired label draws before any comparison is fitted.
                    import numpy as np
                    for d in DATASETS:
                        np.testing.assert_array_equal(np.load(cache/tag(VARIANTS[0],d)/'samples.npy'),
                                                      np.load(cache/tag(VARIANTS[1],d)/'samples.npy'))
                    transfer=[(v,e,str(cache),str(stage/'transfer_fewshot')) for v in VARIANTS for e in EPOCHS]
                    alignment=[(v,d,str(cache),str(stage/'alignment')) for v in VARIANTS for d in DATASETS]
                    futures=[pool.submit(align_epochs,t) for t in alignment]+[pool.submit(transfer_fewshot,t) for t in transfer]
                    results=[]
                    status('analysing',completed=0,total=len(futures))
                    for future in as_completed(futures):
                        result=future.result()
                        results.append(result)
                        write_json(args.work/f'completed-{len(results):02}.json',result)
                        status('analysing',completed=len(results),total=len(futures),last=result['kind'])
                status('comparisons_and_figures')
                paired_differences(stage,cache,results)
                plots=render(stage,results)
                write_json(stage/'results.json',results)
                write_json(stage/'index.json',dict(plots=plots,cohorts=prepared,recipe=recipe,diagonal_reproduction_checks=36))
                write_csv(stage/'transfer_fewshot_metrics.csv',[r for s in results if s['kind']=='transfer_fewshot' for r in s['metrics']])
                write_csv(stage/'alignment_metrics.csv',[r for s in results if s['kind']=='alignment' for r in s['metrics']])
                if implementation_stamp()!=source:
                    raise ValueError('Frozen runtime changed')
        result=dict(analysis_id=aid,directory=str(store.path('analyses',aid)),elapsed_seconds=time.monotonic()-start)
        write_json(args.work/'completed.json',result)
        status('complete',**result)
    except Exception as exc:
        status('failed',error=repr(exc))
        raise


if __name__=='__main__':
    main()
