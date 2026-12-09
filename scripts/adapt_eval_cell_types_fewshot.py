"""Few-shot target-label adaptation of the fixed pretrain-to-eval LDA heads."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import time

import numpy as np
from scipy import linalg

from scripts.decode_pretrain_eval_cell_types import (
    VB, TYPES, EPOCHS, VARIANTS, CONTROL, make_cohorts, fit_decoder, write_csv)
from scripts.compare_e10_visual_regions import read_dataset
from src.artifacts.store import ArtifactStore, digest, file_digest, implementation_stamp, write_json

PARENT = '5a30cc7de85e6242a3f7753a3d795513ae510ed5f6ac4356bec392f67f9909db'
SHOTS = (0, 1, 2, 4)
REPEATS = 50
PRIOR_STRENGTH = 4.


def support_plan(labels, animals, repeats=REPEATS, max_shots=4):
    """Nested support sets; fixed disjoint queries and paired draws across models."""
    labels, animals = np.asarray(labels), np.asarray(animals)
    if set(labels) != set(TYPES):
        raise ValueError('Both evaluation classes required')
    samples = np.empty((repeats, 2, max_shots), dtype=np.int64)
    queries = np.ones((repeats, len(labels)), dtype=bool)
    for repeat in range(repeats):
        rng = np.random.default_rng(np.random.SeedSequence([20261202, repeat]))
        for ci, label in enumerate(TYPES):
            eligible = np.flatnonzero(labels == label)
            if len(eligible) <= max_shots:
                raise ValueError('Support budget leaves no query examples')
            for attempt in range(10000):
                chosen = rng.choice(eligible, max_shots, replace=False)
                left = np.setdiff1d(eligible, chosen)
                if set(animals[left]) == set(animals[eligible]):
                    break
            else:
                raise ValueError('Cannot retain every eval animal in the query set')
            samples[repeat, ci] = chosen
        queries[repeat, samples[repeat].ravel()] = False
    return samples, queries


def source_precision(model):
    # Match sklearn's least-squares covariance solution, including singular cases.
    precision = linalg.lstsq(model.covariance_, np.eye(model.covariance_.shape[0]))[0]
    means = model.means_
    weights = (precision @ means.T).T
    intercepts = -.5 * np.einsum('ij,ij->i', means, weights) + np.log(model.priors_)
    np.testing.assert_allclose(weights[1]-weights[0], model.coef_[0], rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(intercepts[1]-intercepts[0], model.intercept_[0], rtol=1e-7, atol=1e-8)
    return precision


def adapted_head(model, precision, support_x, support_y, strength=PRIOR_STRENGTH):
    """MAP class-mean update with a fixed source covariance and class prior."""
    if strength <= 0:
        raise ValueError('Positive source prior strength required')
    if not len(support_y):
        return model.coef_[0].copy(), float(model.intercept_[0])
    means = model.means_.copy()
    for ci, label in enumerate(TYPES):
        selected = support_x[np.asarray(support_y) == label]
        if not len(selected):
            raise ValueError('Each support class must be represented')
        means[ci] = (strength*means[ci] + selected.sum(axis=0)) / (strength+len(selected))
    weights = (precision @ means.T).T
    intercepts = -.5*np.einsum('ij,ij->i', means, weights) + np.log(model.priors_)
    return weights[1]-weights[0], float(intercepts[1]-intercepts[0])


def uncertainty(labels, animals, queries, predicted):
    """Paired resampling of support draw and query animals within each type."""
    subjects, subject_index = np.unique(animals, return_inverse=True)
    subject_types = np.array([np.unique(labels[animals == a]).item() for a in subjects])
    counts = np.stack([np.bincount(subject_index[q], minlength=len(subjects)) for q in queries])
    correct = np.empty((len(SHOTS), len(queries), len(subjects)))
    for ki in range(len(SHOTS)):
        for ri, query in enumerate(queries):
            correct[ki, ri] = np.bincount(subject_index[query],
                weights=(predicted[ki, ri, query] == (labels[query] == 'Vip')).astype(float),
                minlength=len(subjects))
    scores = np.zeros((len(SHOTS), len(queries)))
    draws = np.zeros((len(SHOTS), 2000))
    rng = np.random.default_rng(714)
    selected_draw = rng.integers(len(queries), size=2000)
    for label in TYPES:
        members = np.flatnonzero(subject_types == label)
        scores += .5*correct[:, :, members].sum(axis=2) / counts[:, members].sum(axis=1)[None, :]
        weights = rng.multinomial(len(members), np.full(len(members), 1/len(members)), size=2000)
        denominator = (counts[selected_draw][:, members] * weights).sum(axis=1)
        if np.any(denominator == 0):
            raise ValueError('Empty bootstrap query class')
        draws += .5*(correct[:, selected_draw][:, :, members]*weights[None, :, :]).sum(axis=2)/denominator
    return scores, draws


def adapt_features(features, cohort, baseline_folder, destination, model_name, variant, epoch):
    destination.mkdir(parents=True)
    train, test = cohort['splits'] == 'pretrain', cohort['splits'] == 'eval'
    source_x = np.asarray(features[train], dtype=np.float64)
    eval_x = np.asarray(features[test], dtype=np.float64)
    labels, animals = cohort['labels'][test], cohort['animals'][test]
    model, old_predictions = fit_decoder(source_x, cohort['labels'][train], eval_x)
    with np.load(baseline_folder / 'predictions.npz', allow_pickle=False) as old:
        np.testing.assert_array_equal(old_predictions, old['predictions'])
        np.testing.assert_array_equal(labels, old['labels'])
        np.testing.assert_array_equal(animals, old['animal'])
        np.testing.assert_array_equal(np.array([r['unit_uid'] for r in cohort['records']])[test], old['unit_uid'])
    with np.load(baseline_folder / 'decoder.npz', allow_pickle=False) as old:
        np.testing.assert_allclose(model.coef_, old['coef'], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(model.intercept_, old['intercept'], rtol=1e-12, atol=1e-12)
    precision = source_precision(model)
    support, queries = support_plan(labels, animals)
    predictions = np.full((len(SHOTS), REPEATS, len(eval_x)), -1, dtype=np.int8)
    coefficients = np.empty((len(SHOTS), REPEATS, features.shape[1]))
    intercepts = np.empty((len(SHOTS), REPEATS))
    for ri in range(REPEATS):
        query = queries[ri]
        for ki, k in enumerate(SHOTS):
            ids = support[ri, :, :k].ravel()
            if np.any(query[ids]):
                raise ValueError('Support/query leakage')
            w, b = adapted_head(model, precision, eval_x[ids], labels[ids])
            coefficients[ki, ri], intercepts[ki, ri] = w, b
            predictions[ki, ri, query] = (eval_x[query] @ w + b > 0).astype(np.int8)
            if k == 0:
                np.testing.assert_array_equal(predictions[ki, ri, query], old_predictions[query] == 'Vip')
    scores, draws = uncertainty(labels, animals, queries, predictions)
    metrics = []
    for ki, k in enumerate(SHOTS):
        low, high = np.quantile(draws[ki], [.025, .975])
        delta = draws[ki]-draws[0]
        gain_low, gain_high = np.quantile(delta, [.025, .975])
        recall = {label:float(np.mean([np.mean(predictions[ki, ri, q & (labels == label)] == (label == 'Vip'))
                    for ri,q in enumerate(queries)])) for label in TYPES}
        metrics.append(dict(model=model_name, variant=variant, epoch=epoch, shots_per_type=k,
            support_neurons=2*k, reserved_support_neurons=8, query_neurons=int(queries[0].sum()),
            query_animals=len(set(animals)), repeats=REPEATS, prior_strength=PRIOR_STRENGTH,
            balanced_accuracy=float(scores[ki].mean()),
            draw_p10=float(np.quantile(scores[ki],.1)), draw_p90=float(np.quantile(scores[ki],.9)),
            resampling_low=float(low), resampling_high=float(high),
            gain_vs_zero=float((scores[ki]-scores[0]).mean()), gain_low=float(gain_low), gain_high=float(gain_high),
            sst_recall=recall['Sst'], vip_recall=recall['Vip']))
    np.savez_compressed(destination/'predictions.npz', predictions=predictions, labels=labels, animal=animals,
                        scores=scores, query_mask=queries, support_indices=support, shots=np.array(SHOTS),
                        unit_uid=np.array([r['unit_uid'] for r in cohort['records']])[test])
    np.savez_compressed(destination/'adapted_heads.npz', coefficients=coefficients, intercepts=intercepts)
    write_csv(destination/'metrics.csv', metrics)
    return metrics


def evaluate(task):
    root, entry, parent_reference, destination = task
    store = ArtifactStore(root)
    parent = store.path('analyses', PARENT)
    folder = store.path('collections', entry['collection_id'])
    manifest = store.read('collections', entry['collection_id'], verify=False)
    index = json.loads((folder/'index.json').read_text())
    for session in index['sessions']:
        if session['dataset_id'] == VB:
            relative = session['shard']+'/embeddings.h5'
            if file_digest(folder/relative) != manifest['files'][relative]:
                raise ValueError('Embedding checksum mismatch')
    rows, x, pooling, payloads = read_dataset(store, dict(entry, recipe=manifest['recipe']), VB)
    if digest(rows) != parent_reference['rows'] or digest(pooling) != parent_reference['pooling']:
        raise ValueError('Neuron metadata or pooling differs from the original decoders')
    if x.shape[1] != entry['dimension']:
        raise ValueError('Unexpected embedding dimension')
    metrics=[]
    for name, cohort in make_cohorts(rows).items():
        result = adapt_features(x[cohort['indices']], cohort, parent/name/entry['label'],
            Path(destination)/name/entry['label'], entry['label'], entry['variant'], entry['epoch'])
        metrics.extend(dict(cohort=name, **r) for r in result)
    write_json(Path(destination)/'provenance'/(entry['label']+'.json'),
               dict(collection_id=entry['collection_id'], consumed_payloads=payloads, original_predictions_reproduced=True))
    print('ADAPTATION_COMPLETE '+entry['label'], flush=True)
    return metrics


def render(stage, metrics):
    import matplotlib.pyplot as plt
    for cohort, title in (('all_regions','All labeled VB regions'), ('visual_cortex','VB visual cortex')):
        fig, axes = plt.subplots(2,3,figsize=(13,8),sharex=True,sharey=True)
        for ax,epoch in zip(axes.ravel(),EPOCHS):
            for variant,color in zip([v[0] for v in VARIANTS.values()],('#2878b5','#d88b25','#7b5ca5')):
                rows=sorted([r for r in metrics if r['cohort']==cohort and r['epoch']==epoch and r['variant']==variant],key=lambda r:r['shots_per_type'])
                ax.plot(SHOTS,[100*r['balanced_accuracy'] for r in rows],'-o',color=color,label=variant)
                ax.fill_between(SHOTS,[100*r['draw_p10'] for r in rows],[100*r['draw_p90'] for r in rows],color=color,alpha=.13)
            control=sorted([r for r in metrics if r['cohort']==cohort and r['model']==CONTROL],key=lambda r:r['shots_per_type'])
            ax.plot(SHOTS,[100*r['balanced_accuracy'] for r in control],':',color='#555555',label='Firing rate only')
            ax.axhline(50,ls='--',color='#aaaaaa',lw=.8)
            ax.set(title=f'Epoch {epoch}',xticks=SHOTS,ylim=(0,100))
            ax.grid(axis='y',alpha=.2)
            ax.spines[['top','right']].set_visible(False)
        for ax in axes[-1]: ax.set_xlabel('Labeled eval support neurons per type')
        for ax in axes[:,0]: ax.set_ylabel('Query balanced accuracy (%)')
        fig.suptitle(f'{title}: few-shot adaptation to eval animals',fontsize=16)
        fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.94),ncol=4,frameon=False)
        query=next(r['query_neurons'] for r in metrics if r['cohort']==cohort)
        fig.text(.5,.035,f'50 paired repeats; {query} fixed query neurons per repeat. Shading: central 80% of support-draw scores.\n'
                 'LDA mean adaptation; source covariance fixed; prior strength = 4. Eval support and query neurons are disjoint.',ha='center',fontsize=9)
        fig.tight_layout(rect=(0,.085,1,.89))
        for extension in ('png','pdf','svg'):
            fig.savefig(stage/f'fewshot_adaptation_{cohort}.{extension}',dpi=180)
        plt.close(fig)


def run(args):
    started=time.monotonic()
    store=ArtifactStore(args.store)
    parent=store.read('analyses',PARENT,verify=True)
    entries=parent['recipe']['models']
    if len(entries)!=18: raise ValueError('Expected 18 original checkpoints')
    first=entries[0]
    manifest=store.read('collections',first['collection_id'],verify=False)
    rows,_,pooling,_=read_dataset(store,dict(first,recipe=manifest['recipe']),VB,with_embeddings=False)
    reference=parent['recipe']['reference']
    if digest(rows)!=reference['rows'] or digest(pooling)!=reference['pooling']:
        raise ValueError('Reference cohort changed')
    cohorts=make_cohorts(rows)
    recipe=dict(operation='eval_support_cell_type_adaptation_v1',parent_analysis=PARENT,models=entries,
        shots=SHOTS,repeats=REPEATS,prior_strength=PRIOR_STRENGTH,
        sampling='Per eval class uniform without replacement, nested 1/2/4 support; reserve all 8 support neurons at every shot count; retain every query animal; seed [20261202, repeat]',
        pairing='Identical support/query draws across all checkpoints; fixed queries across shot counts within each repeat',
        adaptation='LDA class means = (4*source_mean + sum(target_support))/(4+k); source covariance and equal priors fixed',
        protocol='Original pretrain-fitted decoders reproduced; only eval support labels update class means; query labels only score',
        uncertainty='Central 80% support-draw range in figures; 2000 paired support-draw/within-type query-animal resamples in tables, seed714',
        selection='Original all-regions and visual-cortex cohorts; no hyperparameter or epoch selected on query accuracy',
        runner_sha256=file_digest(__file__),helper_sha256=file_digest(Path(__file__).with_name('decode_pretrain_eval_cell_types.py')),
        reader_sha256=file_digest(Path(__file__).with_name('compare_e10_visual_regions.py')),implementation=implementation_stamp())
    status=dict(state='running',completed_checkpoints=0,total_checkpoints=18)
    write_json(args.work/'status.json',status)
    with store.build('analyses',recipe,'Few-shot eval-label adaptation of 18 cell-type decoders',
                     [dict(kind='analyses',id=PARENT)]) as (stage,aid):
        if stage is not None:
            (stage/'provenance').mkdir()
            shutil.copyfile(__file__,stage/'runner.py')
            metrics=[]
            coverage=[]
            for name,cohort in cohorts.items():
                (stage/name).mkdir()
                write_csv(stage/name/'cohort.csv',cohort['records'])
                test=cohort['splits']=='eval'
                support,queries=support_plan(cohort['labels'][test],cohort['animals'][test])
                np.savez_compressed(stage/name/'support_query_plan.npz',support_indices=support,query_mask=queries,
                    unit_uid=np.array([r['unit_uid'] for r in cohort['records']])[test])
                coverage.extend(cohort['coverage'])
                features=np.array([[r['firing_rate_hz']] for r in cohort['records']])
                result=adapt_features(features,cohort,store.path('analyses',PARENT)/name/CONTROL,stage/name/CONTROL,CONTROL,CONTROL,0)
                metrics.extend(dict(cohort=name,**r) for r in result)
            write_csv(stage/'coverage.csv',coverage)
            with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn')) as pool:
                futures=[pool.submit(evaluate,(str(store.root),e,reference,str(stage))) for e in entries]
                for future in as_completed(futures):
                    metrics.extend(future.result())
                    status['completed_checkpoints']+=1
                    write_json(args.work/'status.json',status)
            metrics.sort(key=lambda r:(r['cohort'],r['variant'],r['epoch'],r['shots_per_type']))
            write_csv(stage/'metrics.csv',metrics)
            render(stage,metrics)
            write_json(stage/'index.json',dict(metrics='metrics.csv',parent_analysis=PARENT,checkpoints=18,
                shots_per_type=SHOTS,repeats=REPEATS,original_predictions_reproduced=True,
                limitations=['This is target-animal adaptation: eval animals supply labels; queries are separate neurons from those animals.',
                    'Only five eval animals, including two VIP animals; neuronal observations are not independent animals.',
                    'Zero-shot scores here use the same reduced query set as adapted scores, not the original entire eval set.',
                    'Prior strength 4 fixed without query tuning; findings depend on the chosen adaptation rule.',
                    'All-regions and visual-cortex cohorts remain distinct; joint versus single-dataset model sizes differ.']))
    destination=store.path('analyses',aid)
    store.read('analyses',aid,verify=True)
    shutil.copytree(destination,args.export,dirs_exist_ok=True)
    result=dict(state='completed',analysis_id=aid,path=str(destination),export=str(args.export),
                completed_checkpoints=18,elapsed_seconds=time.monotonic()-started)
    write_json(args.work/'completed.json',result)
    write_json(args.work/'status.json',result)
    write_json(args.export/'completed.json',result)
    print(json.dumps(result),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('store','work','export'): parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        parser.error('An authorized existing compute allocation is required')
    if not 1<=args.workers<=int(os.environ.get('SLURM_CPUS_PER_TASK','1')):
        parser.error('Worker count exceeds allocated CPU budget')
    args.work.mkdir(parents=True,exist_ok=True)
    try:
        run(args)
    except Exception as error:
        write_json(args.work/'status.json',dict(state='failed',error=f'{type(error).__name__}: {error}'))
        raise


if __name__=='__main__': main()
