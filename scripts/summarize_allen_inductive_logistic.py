"""Validate saved probes and publish the requested metric views without refits."""
import argparse
import csv
import json
from pathlib import Path
import shutil

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from scripts.decode_allen_inductive_logistic import render, render_recalls, atomic_json, now
from scripts.decode_pretrain_eval_regions import write_csv
from src.artifacts.store import ArtifactStore, file_digest, write_json
from src.artifacts.tracking import tracked_execution, read_receipt


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--work',type=Path,required=True)
    args=parser.parse_args()
    work=args.work.resolve()
    store=ArtifactStore()
    original=json.loads((work/'recipe.json').read_text())
    aid=store.identity('analyses',original)
    source=store.path('analyses',aid)
    store.read('analyses',aid,verify=True)
    report=work/'requested-metrics'
    report.mkdir(exist_ok=True)
    output=report/'validated'
    shutil.copytree(work/'completed',output,ignore=shutil.ignore_patterns('trajectories_accuracy.*'),dirs_exist_ok=True)
    plans=json.loads((work/'metadata/plans.json').read_text())
    rows={s:json.loads((work/'metadata'/f'{s}_rows.json').read_text()) for s in ['VB','VC']}
    records=[]
    for path in sorted(output.glob('*/*/*/metrics.json')):
        record=json.loads(path.read_text())
        record.pop('accuracy',None)
        plan=plans[record['dataset']][record['task']]
        cohort=rows[record['dataset']]
        with np.load(path.parent/'predictions.npz',allow_pickle=False) as pred, np.load(path.parent/'decoder.npz',allow_pickle=False) as model:
            np.testing.assert_array_equal(pred['unit_uid'],[cohort[i]['unit_uid'] for i in plan['test']])
            np.testing.assert_array_equal(pred['truth'],[plan['labels'][i] for i in plan['test']])
            np.testing.assert_array_equal(pred['animal'],[cohort[i]['subject_uid'] for i in plan['test']])
            np.testing.assert_array_equal(pred['classes'],plan['classes'])
            np.testing.assert_array_equal(model['classes'],plan['classes'])
            np.testing.assert_array_equal(pred['classes'][pred['probabilities'].argmax(axis=1)],pred['predicted'])
            np.testing.assert_allclose(pred['probabilities'].sum(axis=1),1,atol=1e-10)
            np.testing.assert_array_equal(pred['confusion'],confusion_matrix(pred['truth'],pred['predicted'],labels=pred['classes']))
            classes=np.unique(pred['truth'])
            recalls=[np.mean(pred['predicted'][pred['truth']==c]==c) for c in classes]
            np.testing.assert_allclose(record['balanced_accuracy'],np.mean(recalls),atol=1e-12)
            np.testing.assert_allclose(record['macro_f1'],f1_score(pred['truth'],pred['predicted'],labels=classes,average='macro',zero_division=0),atol=1e-12)
            assert np.isfinite(model['coef']).all() and np.isfinite(model['intercept']).all()
            assert model['iterations'].max()<1000
            with (path.parent/'class_recall.csv').open() as stream:
                for row in csv.DictReader(stream):
                    selected=pred['truth']==row['label']
                    assert int(row['eval_neurons'])==int(selected.sum())
                    if selected.any(): np.testing.assert_allclose(float(row['recall']),np.mean(pred['predicted'][selected]==row['label']),atol=1e-12)
                    else: assert row['recall']==''
        atomic_json(path,record)
        records.append(record)
    assert len(records)==132 and len({(r['dataset'],r['epoch'],r['task']) for r in records})==132
    write_csv(output/'metrics.csv',records)
    render(output,records)
    recalls=render_recalls(output,records)
    final=[r for r in records if r['epoch']==(112 if r['dataset']=='VB' else 214)]
    final_recalls=[r for r in recalls if r['epoch']==(112 if r['dataset']=='VB' else 214)]
    write_csv(output/'final_checkpoint_metrics.csv',final)
    write_csv(output/'final_checkpoint_recall.csv',final_recalls)
    validation=dict(fits=132,all_saved_predictions_labels_animals_and_unit_identities_verified=True,
                    all_balanced_accuracy_macro_f1_per_class_recall_recomputed=True,
                    all_confusion_matrices_probabilities_and_classes_verified=True,
                    all_model_coefficients_finite_and_all_fits_converged=True,
                    regular_accuracy_excluded_from_tables_and_figures=True,no_refitting=True)
    write_json(output/'independent_validation.json',validation)
    recipe=dict(operation='allen_inductive_logistic_requested_metrics',input_analysis=aid,
                metrics=['balanced_accuracy','per_class_recall','macro_f1'],no_refitting=True,
                code={str(p.relative_to(work/'report-source')):file_digest(p) for p in sorted((work/'report-source').rglob('*.py'))})
    with tracked_execution(store,'inductive_decoding_report',recipe,name='VB + VC 50k · balanced accuracy, recall, macro F1',group='allen-inductive-50k-20261209') as run:
        with store.build('analyses',recipe,label='VB and VC all epochs: balanced accuracy, class recall, macro F1',parents=[dict(kind='analyses',id=aid)]) as (stage,rid):
            if stage is not None:
                shutil.copytree(output,stage,dirs_exist_ok=True)
                shutil.copytree(work/'metadata',stage/'metadata')
                shutil.copytree(work/'report-source',stage/'source',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        destination=store.path('analyses',rid)
        store.read('analyses',rid,verify=True)
        if run:
            import wandb
            for name,table in [('metrics',records),('per_class_recall',recalls)]:
                columns=list(table[0])
                run.log({name:wandb.Table(columns=columns,data=[[r[k] for k in columns] for r in table])})
            for metric in ['balanced_accuracy','macro_f1','per_class_recall']:
                run.log({metric:wandb.Image(str(destination/f'trajectories_{metric}.png'))})
            for record in final:
                for metric in ['balanced_accuracy','macro_f1']:
                    run.summary[f"final/{record['dataset']}/{record['task']}/{metric}"]=record[metric]
        atomic_json(report/'status.json',dict(state='completed',artifact_id=rid,output=str(destination),
                    run_url=run.url if run else None,completed_at=now(),validation=validation,
                    synchronization=read_receipt(store,'analyses',rid)))
        print('REPORT_COMPLETED',destination,flush=True)
        print('FINAL_METRICS',json.dumps(final),flush=True)


if __name__=='__main__': main()
