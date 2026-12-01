"""Freeze E5/E10 regional readouts and evaluate fixed held-out animals across epochs."""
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
from scripts.compare_e10_visual_regions import DATASETS, REGIONS, accuracy_interval, read_dataset
from scripts.plot_visual_region_decoding_epochs import write_csv

ANCHORS = (5, 10)
REFERENCE = 'e5eb22fb785edd4459a22c30ff62081af4d3c5971286fa8c7b08c6cb1168f039'
NAMES = dict(zip(DATASETS, ('VB', 'VC', 'IBL')))
SERIES = ('Refitted each epoch', 'Frozen E5', 'Frozen E10')
COLORS = dict(zip(SERIES, ('#555555', '#3476b5', '#d07830')))


def validate_folds(labels, animals, fold_ids):
    import numpy as np
    labels, animals, fold_ids = map(np.asarray, (labels, animals, fold_ids))
    if labels.ndim != 1 or labels.shape != animals.shape or labels.shape != fold_ids.shape:
        raise ValueError('Invalid cohort arrays')
    if set(labels) != set(REGIONS) or set(fold_ids) != set(range(5)):
        raise ValueError('Need six regions and five fixed animal folds')
    for animal in set(animals):
        if len(set(fold_ids[animals == animal])) != 1:
            raise ValueError('Animal leakage across folds')
    for fold in range(5):
        if set(labels[fold_ids != fold]) != set(REGIONS):
            raise ValueError('Training fold missing a region')


def fit_frozen(x, labels, animals, fold_ids):
    import numpy as np
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    validate_folds(labels, animals, fold_ids)
    if x.ndim != 2 or len(x) != len(labels) or not np.isfinite(x).all():
        raise ValueError('Invalid training embeddings')
    weights, intercepts = [], []
    for fold in range(5):
        train, test = fold_ids != fold, fold_ids == fold
        model = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto', priors=np.full(6, 1/6))
        model.fit(x[train], labels[train])
        np.testing.assert_array_equal(model.classes_, REGIONS)
        # Verify that the saved affine map reproduces the estimator's decisions.
        scores = x[test] @ model.coef_.T + model.intercept_
        np.testing.assert_array_equal(np.array(REGIONS)[scores.argmax(axis=1)], model.predict(x[test]))
        weights.append(model.coef_.copy())
        intercepts.append(model.intercept_.copy())
    weights, intercepts = np.stack(weights), np.stack(intercepts)
    weights.setflags(write=False)
    intercepts.setflags(write=False)
    return weights, intercepts


def apply_frozen(x, fold_ids, weights, intercepts):
    """Only use the affine map; target epochs cannot fit statistics or access labels."""
    import numpy as np
    if weights.shape != (5, 6, x.shape[1]) or intercepts.shape != (5, 6):
        raise ValueError('Frozen probe dimensions changed')
    if len(fold_ids) != len(x) or set(fold_ids) != set(range(5)) or not np.isfinite(x).all():
        raise ValueError('Invalid evaluation embeddings or folds')
    scores = np.empty((len(x), 6), dtype=np.float64)
    for fold in range(5):
        test = fold_ids == fold
        scores[test] = x[test] @ weights[fold].T + intercepts[fold]
    if not np.isfinite(scores).all():
        raise ValueError('Non-finite frozen predictions')
    return np.array(REGIONS)[scores.argmax(axis=1)], scores


def score_predictions(labels, animals, predicted, anchor_prediction, fresh_prediction):
    import numpy as np
    from sklearn.metrics import balanced_accuracy_score, f1_score
    from src.artifacts.brain_region_decoding import paired_animal_bootstrap
    accuracy = float(balanced_accuracy_score(labels, predicted))
    low, high = accuracy_interval(labels, animals, predicted)
    gap_low, gap_high = paired_animal_bootstrap(labels, animals, fresh_prediction, predicted)
    result = dict(balanced_accuracy=accuracy, bootstrap_low=float(low), bootstrap_high=float(high),
        macro_f1=float(f1_score(labels, predicted, average='macro')),
        gap_to_refit=accuracy-float(balanced_accuracy_score(labels, fresh_prediction)),
        gap_to_refit_low=float(gap_low), gap_to_refit_high=float(gap_high),
        change_from_anchor=None, change_from_anchor_low=None, change_from_anchor_high=None,
        prediction_change_fraction=None, region_balanced_prediction_change=None)
    if anchor_prediction is not None:
        low, high = paired_animal_bootstrap(labels, animals, anchor_prediction, predicted)
        result.update(change_from_anchor=accuracy-float(balanced_accuracy_score(labels, anchor_prediction)),
            change_from_anchor_low=float(low), change_from_anchor_high=float(high),
            prediction_change_fraction=float(np.mean(predicted != anchor_prediction)),
            region_balanced_prediction_change=float(np.mean([
                np.mean(predicted[labels == region] != anchor_prediction[labels == region]) for region in REGIONS])))
    return result


def evaluate(task):
    import numpy as np
    from sklearn.metrics import confusion_matrix, recall_score
    from src.artifacts.store import ArtifactStore, digest, write_json
    root, entries, variant, dataset, output, work = task
    store, output, work = ArtifactStore(root), Path(output), Path(work)
    output.mkdir()
    prefix = f'region-{dataset}/'
    paths = {name: verified_file(store, 'analyses', REFERENCE, prefix+name) for name in
             ('predictions.npz', 'cohort.csv', 'index.json', 'consumed_payloads.json')}
    cohort = list(csv.DictReader(paths['cohort.csv'].open()))
    index = json.loads(paths['index.json'].read_text())
    previous_payloads = json.loads(paths['consumed_payloads.json'].read_text())
    with np.load(paths['predictions.npz'], allow_pickle=False) as saved:
        unit_ids, labels, animals, fold_ids = [saved[k].copy() for k in ('unit_uid', 'labels', 'animal', 'folds')]
        names = list(saved['model_names'])
        fresh = {e['epoch']: saved[f'model_{names.index(e["label"])}_predictions'].copy() for e in entries}
    validate_folds(labels, animals, fold_ids)
    np.testing.assert_array_equal(unit_ids, [r['unit_uid'] for r in cohort])
    np.testing.assert_array_equal(labels, [r['area'] for r in cohort])
    np.testing.assert_array_equal(animals, [r['animal'] for r in cohort])
    np.testing.assert_array_equal(fold_ids, [int(r['fold']) for r in cohort])
    matrices, provenance, reference_rows, reference_pooling = {}, [], None, None
    for entry in entries:
        rows, x, pooling, payloads = read_dataset(store, entry, dataset)
        prior = next(r for r in previous_payloads if r['model'] == entry['label'])
        if prior['collection_id'] != entry['collection_id'] or payloads != prior['consumed_payloads']:
            raise ValueError('Inputs differ from the published fresh-probe analysis')
        if digest(pooling) != index['pooling_identity']:
            raise ValueError('Averaging windows differ from reference')
        if reference_rows is not None and (rows != reference_rows or pooling != reference_pooling):
            raise ValueError('Changed neuron metadata, ordering or windows')
        reference_rows, reference_pooling = rows, pooling
        lookup = {r['unit_uid']: i for i, r in enumerate(rows)}
        selected = []
        for r in cohort:
            i = lookup[r['unit_uid']]
            if rows[i]['subject_uid'] != r['animal'] or rows[i]['firing_rate_hz'] != float(r['firing_rate_hz']):
                raise ValueError('Changed animal identity or firing rate')
            selected.append(i)
        dimension = 256 if variant == VARIANTS[0] else 512
        if x.shape[1] != dimension:
            raise ValueError('Wrong embedding dimension')
        matrices[entry['epoch']] = x[selected].astype(np.float64)
        provenance.append(dict(label=entry['label'], collection_id=entry['collection_id'], consumed_payloads=payloads))
        del x
        print(f'LOADED {variant} {NAMES[dataset]} E{entry["epoch"]}', flush=True)
    arrays = dict(unit_uid=unit_ids, labels=labels, animal=animals, folds=fold_ids, regions=np.array(REGIONS))
    probes, predictions, scores = {}, {}, {}
    for anchor in ANCHORS:
        weights, intercepts = fit_frozen(matrices[anchor], labels, animals, fold_ids)
        probes[f'E{anchor}_weights'], probes[f'E{anchor}_intercepts'] = weights, intercepts
        for epoch in EPOCHS:
            predicted, score = apply_frozen(matrices[epoch], fold_ids, weights, intercepts)
            predictions[anchor, epoch], scores[anchor, epoch] = predicted, score
        np.testing.assert_array_equal(predictions[anchor, anchor], fresh[anchor])
        print(f'ANCHOR VERIFIED {variant} {NAMES[dataset]} E{anchor}', flush=True)
    metrics, recalls = [], []
    for epoch in EPOCHS:
        for anchor in (None, *ANCHORS):
            predicted = fresh[epoch] if anchor is None else predictions[anchor, epoch]
            series = SERIES[0] if anchor is None else f'Frozen E{anchor}'
            key = dict(variant=variant, dataset=dataset, series=series, train_epoch=epoch if anchor is None else anchor,
                       epoch=epoch, neurons=len(labels), animals=len(set(animals)), dimensions=matrices[epoch].shape[1])
            metrics.append(dict(**key, **score_predictions(labels, animals, predicted,
                predictions[anchor, anchor] if anchor is not None else None, fresh[epoch])))
            recall = recall_score(labels, predicted, labels=REGIONS, average=None, zero_division=0)
            recalls.extend(dict(**key, region=region, recall=float(r)) for region, r in zip(REGIONS, recall))
            name = f'refit_E{epoch}' if anchor is None else f'frozen_E{anchor}_at_E{epoch}'
            arrays[name+'_predictions'] = predicted
            arrays[name+'_confusion'] = confusion_matrix(labels, predicted, labels=REGIONS)
            if anchor is not None:
                arrays[name+'_scores'] = scores[anchor, epoch]
    np.savez_compressed(output/'predictions.npz', **arrays)
    np.savez_compressed(output/'frozen_probes.npz', classes=np.array(REGIONS), fold_ids=np.arange(5), **probes)
    write_csv(output/'cohort.csv', cohort)
    write_csv(output/'metrics.csv', metrics)
    write_csv(output/'region_recall.csv', recalls)
    write_json(output/'consumed_payloads.json', provenance)
    result = dict(variant=variant, dataset=dataset, metrics=metrics, recalls=recalls,
        cohort_identity=index['cohort_identity'], pooling_identity=index['pooling_identity'],
        anchor_predictions_exactly_match_reference=True)
    write_json(output/'index.json', result)
    write_json(work/f'{variant.replace(" ", "-")}-{NAMES[dataset]}-completed.json',
               dict(variant=variant, dataset=dataset, metrics=metrics))
    print(f'COMPLETE {variant} {NAMES[dataset]}', flush=True)
    return result


def render(folder, records):
    import matplotlib.pyplot as plt
    plots = []
    for changes in (False, True):
        fig, axes = plt.subplots(2, 3, figsize=(14, 9), sharex=True, sharey=True)
        fig.subplots_adjust(left=.085, right=.985, top=.80, bottom=.18, wspace=.13, hspace=.30)
        for vi, variant in enumerate(VARIANTS):
            for di, dataset in enumerate(DATASETS):
                ax = axes[vi, di]
                for series in SERIES[1:] if changes else SERIES:
                    rows = sorted([r for r in records if r['variant']==variant and r['dataset']==dataset
                                   and r['series']==series and (series==SERIES[0] or r['epoch']>=r['train_epoch'])],
                                  key=lambda r:r['epoch'])
                    metric = 'prediction_change_fraction' if changes else 'balanced_accuracy'
                    x, y = [r['epoch'] for r in rows], [100*r[metric] for r in rows]
                    ax.plot(x, y, color=COLORS[series], marker='o', lw=2, label=series,
                            ls='--' if series==SERIES[0] else '-')
                    if not changes:
                        ax.fill_between(x,[100*r['bootstrap_low'] for r in rows],
                                        [100*r['bootstrap_high'] for r in rows],color=COLORS[series],alpha=.10)
                if not changes:
                    ax.axhline(100/6,color='#aaaaaa',ls=':',lw=1)
                ax.set(xticks=EPOCHS,xlim=(4,31),ylim=(-1,102))
                ax.spines[['top','right']].set_visible(False)
                ax.grid(axis='y',alpha=.2)
                if vi==0:
                    count=next(r for r in records if r['dataset']==dataset)
                    ax.set_title(f'{NAMES[dataset]} · {count["neurons"]:,} neurons',fontsize=13)
                if di==0:
                    ax.set_ylabel(variant+'\n'+('Changed predicted region (%)' if changes else 'Balanced accuracy (%)'))
                if vi==1:
                    ax.set_xlabel('Embedding checkpoint epoch')
        handles,labels=axes[0,0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.89),ncols=len(labels),frameon=False)
        fig.suptitle(('How often does the frozen decoder change its prediction?' if changes else
                      'Does an E5 or E10 regional decoder still work at later epochs?')+
                     '\nSame six visual areas · same held-out animals',fontsize=17,y=.98)
        detail = ('Change measured against each decoder’s predictions at its training epoch; includes correct-to-wrong and wrong-to-correct changes.'
                  if changes else 'Shading: pointwise 95% animal-bootstrap intervals on fixed predictions. Dotted line: 16.7% chance.')
        fig.text(.5,.045,'Five animal folds per dataset. Weights and intercepts frozen; no later-epoch normalization, alignment, or refitting.\n'
                 +detail+'\nAnimal holdout applies to probes, not encoder pretraining. IBL VISal has only three animals; one encoder run per size.',
                 ha='center',va='bottom',fontsize=9,linespacing=1.5)
        stem='frozen_prediction_changes' if changes else 'frozen_epoch_region_decoding'
        for suffix in ('png','pdf','svg'):
            fig.savefig(folder/f'{stem}.{suffix}',dpi=210,facecolor='white')
        plt.close(fig)
        plots.append(stem+'.png')
    return plots


def main():
    parser=argparse.ArgumentParser(__doc__)
    for name in ('store','extractions','work'):
        parser.add_argument('--'+name,required=True,type=Path)
    args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        raise RuntimeError('Existing allocation required; never run on the login node')
    if int(os.environ.get('SLURM_CPUS_PER_TASK','0'))<6:
        raise RuntimeError('Need six allocated CPU workers')
    import matplotlib
    matplotlib.use('Agg')
    from src.artifacts.store import ArtifactStore,file_digest,implementation_stamp,write_json
    start=time.monotonic()
    args.work.mkdir(parents=True,exist_ok=True)

    def status(state,**extra):
        value=dict(state=state,updated_at=datetime.now(timezone.utc).isoformat(),
            elapsed_seconds=time.monotonic()-start,job_id=os.environ['SLURM_JOB_ID'],step_id=os.environ['SLURM_STEP_ID'])
        value.update(extra)
        write_json(args.work/'status.tmp.json',value)
        (args.work/'status.tmp.json').replace(args.work/'status.json')
        print(json.dumps(value),flush=True)

    try:
        status('validating')
        store=ArtifactStore(args.store)
        source=implementation_stamp()
        entries=load_entries(store,args.extractions)
        reference=store.read('analyses',REFERENCE,verify=False)
        if reference['recipe']['operation']!='nuclr_42m_vs_10m_decoding_epochs_v1':
            raise ValueError('Unexpected fresh-probe reference')
        recipe=dict(operation='nuclr_frozen_e5_e10_region_probes_v1',reference=REFERENCE,
            collections=[dict(label=e['label'],variant=e['variant'],epoch=e['epoch'],id=e['collection_id']) for e in entries],
            anchors=ANCHORS,epochs=EPOCHS,regions=REGIONS,
            probe='LDA_lsqr_auto_shrinkage_uniform_class_priors; one frozen affine map per animal fold',
            preprocessing='none; original window-averaged embeddings; no target-epoch alignment, centering, scaling or adaptation',
            cohort='same positive-rate neurons and five animal folds as published fresh-probe analysis, separately by dataset',
            fresh_baseline='verified published out-of-fold predictions; both refitted anchors must reproduce them exactly',
            uncertainty='2000 paired animal bootstrap draws, fixed fitted probes; no probe-refit or encoder-seed uncertainty',
            interpretation='fixed-readout stability, not total information loss; E10-on-E5 saved but only forward trajectories plotted',
            implementation=source,script_sha256=file_digest(__file__),
            helpers={n:file_digest(Path(__file__).with_name(n+'.py')) for n in
                     ('analyze_42m_epochs','analyze_42m_rates_centroids','compare_e10_visual_regions')})
        parents=[dict(kind='analyses',id=REFERENCE)]+[dict(kind='collections',id=e['collection_id']) for e in entries]
        with store.build('analyses',recipe,'Frozen E5/E10 regional readouts across training',parents) as (stage,aid):
            if stage is not None:
                tasks=[(str(args.store),[e for e in entries if e['variant']==v],v,d,
                        str(stage/f'{v.replace(" ","-")}-{NAMES[d]}'),str(args.work)) for v in VARIANTS for d in DATASETS]
                results=[]
                status('fitting_and_evaluating',completed=0,total=len(tasks))
                with ProcessPoolExecutor(max_workers=6,mp_context=mp.get_context('spawn')) as pool:
                    futures=[pool.submit(evaluate,t) for t in tasks]
                    for future in as_completed(futures):
                        result=future.result()
                        results.append(result)
                        status('fitting_and_evaluating',completed=len(results),total=len(tasks),
                               last_completed=f'{result["variant"]} {NAMES[result["dataset"]]}')
                records=[r for result in results for r in result['metrics']]
                status('rendering')
                plots=render(stage,records)
                write_csv(stage/'metrics.csv',records)
                write_csv(stage/'region_recall.csv',[r for result in results for r in result['recalls']])
                write_json(stage/'results.json',results)
                write_json(stage/'index.json',dict(plots=plots,anchors=ANCHORS,epochs=EPOCHS,variants=VARIANTS,
                    datasets=DATASETS,reference=REFERENCE,anchor_reproduction_checks=12,
                    interpretation=recipe['interpretation'],uncertainty=recipe['uncertainty']))
                if implementation_stamp()!=source:
                    raise ValueError('Frozen runtime source changed')
        result=dict(analysis_id=aid,directory=str(store.path('analyses',aid)),elapsed_seconds=time.monotonic()-start)
        write_json(args.work/'completed.json',result)
        status('complete',**result)
    except Exception as exc:
        status('failed',error=repr(exc))
        raise


if __name__=='__main__':
    main()
