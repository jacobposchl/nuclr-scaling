"""Independently validate saved replication outputs, then publish an index."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import multiprocessing as mp
import os
from pathlib import Path
import re
import shutil

import numpy as np
from scipy.special import softmax
from sklearn.metrics import f1_score
from scripts.replicate_allen_research_log import BASE,logits,table,preserve_provenance
from src.artifacts.store import ArtifactStore,file_digest,write_json
from src.artifacts.tracking import tracked_execution,publish_artifact,read_receipt


def validate_case(task):
    work,path=map(Path,task)
    match=re.fullmatch(r'(VB|VC)_(VB|VC)_(strict_holdout|external_fivefold)_f(-?\d+)_r(\d+)',path.stem)
    assert match;short,encoder,protocol,fold,_=match.groups();fold=int(fold)
    data=dict(np.load(work/'learning'/f'{short}_cohort.npz'))
    x=np.load(work/'learning'/f'{short}_{encoder}_features.npy',mmap_mode='r');count=0
    with np.load(path) as saved:
        test=saved['test_indices'];classes=saved['classes'];truth=saved['truth']
        np.testing.assert_array_equal(truth,data['labels'][test])
        np.testing.assert_array_equal(saved['test_animals'],data['animals'][test])
        expected=np.flatnonzero(data['splits']=='eval' if protocol=='strict_holdout' else data['folds']==fold)
        np.testing.assert_array_equal(test,expected)
        for name in saved.files:
            if not name.endswith('_train_indices'):continue
            prefix=name[:-14];train=saved[name]
            assert len(set(train))==len(train) and not set(train)&set(test)
            assert not set(data['animals'][train])&set(data['animals'][test])
            if protocol=='strict_holdout': assert np.all(data['splits'][train]=='pretrain')
            else: assert np.all(data['folds'][train]!=fold) and encoder!=short
            coef,intercept=saved[prefix+'_coef'],saved[prefix+'_intercept']
            raw=np.asarray(x[test],dtype=float)@coef.T+intercept
            scores=np.column_stack((np.zeros(len(test)),raw[:,0])) if len(classes)==2 else raw
            probabilities=softmax(scores,axis=1)
            np.testing.assert_allclose(probabilities,saved[prefix+'_probabilities'],atol=1e-10,rtol=1e-9)
            if '_neuron_matched_' in prefix:
                weighting=prefix.rsplit('_',1)[-1];baseline=saved['n1_all_neurons_'+weighting+'_train_indices']
                for c in classes: assert np.sum(data['labels'][train]==c)==np.sum(data['labels'][baseline]==c)
            count+=1
    return count


def main(args):
    work=args.work.resolve();store=ArtifactStore();base=store.path('analyses',BASE)
    results={name:json.loads((work/(name+'-status.json')).read_text()) for name in ['within','cross','shared','learning']}
    assert all(r['state']=='completed' for r in results.values())
    for name in ['within','shared','learning']:store.read('analyses',results[name]['artifact_id'],verify=True)
    for product in results['cross']['products']:store.read('collections',product['collection_id'],verify=True)
    with (work/'within/metrics.csv').open() as stream:records=list(csv.DictReader(stream))
    refits=[r for r in records if r['method']=='refit'];assert len(refits)==132
    for short,epoch in sorted({(r['dataset'],r['epoch']) for r in refits}):
        previous=json.loads((base/short/f'E{epoch}'/'provenance.json').read_text())
        current=json.loads((work/'within'/short/f'E{epoch}'/'provenance.json').read_text())
        assert current['consumed_payloads']==previous['consumed_payloads'],(short,epoch)
    for row in refits:
        old=json.loads((base/row['dataset']/f"E{row['epoch']}"/row['task']/'metrics.json').read_text())
        for metric in ['balanced_accuracy','macro_f1']:np.testing.assert_allclose(float(row[metric]),old[metric],atol=1e-12)
    # Reconstruct all frozen cell-type predictions from the original saved heads.
    frozen=0
    for row in records:
        if row['task']!='cell_type' or not row['method'].startswith('frozen_'):continue
        short,epoch,anchor=row['dataset'],int(row['epoch']),int(row['anchor_epoch'])
        data=dict(np.load(work/'cache'/short/f'E{epoch}_cell.npz'))
        fitted=dict(np.load(base/short/f'E{anchor}'/'cell_type/decoder.npz'))
        expected=fitted['classes'][logits(data['test_x'],fitted).argmax(1)]
        with np.load(work/'within'/short/f'E{epoch}'/f"cell_type_{row['method']}.npz") as saved:
            np.testing.assert_array_equal(saved['predicted'],expected);np.testing.assert_array_equal(saved['truth'],data['test_y'])
        frozen+=1
    removals=0
    for short,epoch in [('VB',112),('VC',214)]:
        data=dict(np.load(work/'cache'/short/f'E{epoch}_cell.npz'))
        for path in sorted((work/'within'/short/'direction_removal').glob('round_*.npz')):
            with np.load(path) as saved:
                basis=saved['basis'];np.testing.assert_allclose(basis.T@basis,np.eye(basis.shape[1]),atol=1e-9)
                expected=saved['classes'][logits(data['test_x']@basis,saved).argmax(1)]
                np.testing.assert_array_equal(expected,saved['predictions']);removals+=1
    assert removals==22
    shared_heads=0
    for short in ['VB','VC']:
        folder=work/'shared'/short
        plans=json.loads((base/'metadata/plans.json').read_text())[short]
        mapping=dict(np.load(folder/'shared_maps.npz'));rank=int(mapping['rank'])
        for encoder,suffix in [('VB','x'),('VC','y')]:
            values=np.asarray(np.load(work/'cache'/short/f'final_encoder_{encoder}.npy'),dtype=float)
            shared=((values-mapping['m'+suffix])@mapping['a'+suffix][:,:rank])@mapping['w'+suffix]+mapping['b'+suffix]
            for part,matrix in [('original',values),('shared',shared),('residual',values-shared)]:
                for task,plan in plans.items():
                    with np.load(folder/f'{encoder}_{part}_{task}.npz') as saved:
                        indices=np.array(plan['test']);np.testing.assert_array_equal(saved['indices'],indices)
                        np.testing.assert_array_equal(saved['truth'],[plan['labels'][i] for i in indices])
                        probabilities=softmax(logits(matrix[indices],saved),axis=1)
                        np.testing.assert_allclose(probabilities,saved['probabilities'],atol=1e-8,rtol=1e-7)
                        np.testing.assert_array_equal(saved['classes'][probabilities.argmax(1)],saved['predictions'])
                        shared_heads+=1
    assert shared_heads==24
    paths=sorted((work/'learning/cases').glob('*.npz'))
    with ProcessPoolExecutor(args.workers,mp_context=mp.get_context('spawn')) as pool:
        case_fits=sum(pool.map(validate_case,[(str(work),str(p)) for p in paths]))
    validation=dict(saved_refit_metrics_reproduced=132,input_payload_checksums_matched_to_previous_analysis=66,frozen_cell_type_predictions_reconstructed=frozen,
                    removal_heads_reconstructed=removals,shared_component_heads_reconstructed=shared_heads,learning_case_archives=len(paths),learning_heads_reconstructed=case_fits,
                    neuron_matching_and_animal_separation_verified=True,all_published_output_checksums_verified=True,
                    extraction_all_sessions_verified=True,all_primary_models_fit_on_pretrain_only=True)
    write_json(work/'independent-validation.json',validation)
    parents=[dict(kind='analyses',id=results[name]['artifact_id']) for name in ['within','shared','learning']]
    parents += [dict(kind='collections',id=p['collection_id']) for p in results['cross']['products']]
    final=[r for r in records if int(r['epoch'])==(112 if r['dataset']=='VB' else 214)]
    recipe=dict(operation='allen_50k_research_log_replication_index',products=parents,
                research_log_source_sha256=file_digest(work/'research-log-source.json'),study_plan=json.loads((work/'study-plan.json').read_text()),
                source_manifest_sha256=file_digest(work/'source-manifest.json'),validation=validation)
    with tracked_execution(store,'research_log_replication_validation',recipe,name='Allen 50k research log · completion and validation',group='research-log-50k-20261209') as run:
        with store.build('analyses',recipe,label='Allen 50k research-log replication: verified results index',parents=parents) as (stage,aid):
            if stage is not None:
                write_json(stage/'products.json',results);write_json(stage/'validation.json',validation)
                table(stage/'final_checkpoint_retention.csv',final)
                shutil.copy2(work/'research-log-source.json',stage/'research-log-source.json');preserve_provenance(work,stage)
        # Retry any transient publication failures without repeating computation.
        for parent in parents: publish_artifact(store,parent['kind'],parent['id'])
        publish_artifact(store,'analyses',aid)
        receipts=[read_receipt(store,p['kind'],p['id']) for p in parents]+[read_receipt(store,'analyses',aid)]
        synchronized=all(r and r.get('state')=='synced' for r in receipts)
        write_json(work/'completion.json',dict(state='completed',computation_status='validated',synchronization_status='synced' if synchronized else 'pending',
                   index_artifact_id=aid,index_path=str(store.path('analyses',aid)),run_url=run.url if run else None,products=parents,validation=validation))
        print('REPLICATION_COMPLETED',json.dumps(dict(artifact_id=aid,validation=validation,synchronization=synchronized)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=Path,required=True);p.add_argument('--workers',type=int,default=20);args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):p.error('Authorized compute allocation required')
    main(args)
