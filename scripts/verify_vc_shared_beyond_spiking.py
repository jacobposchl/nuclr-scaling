"""Reconstruct saved shared maps, nuisance adjustment, heads, and held-out metrics."""
import argparse
import json
import os
from pathlib import Path
import joblib
import numpy as np
from sklearn.metrics import r2_score
from scripts.analyze_vc_three_view_shared import scores, choose_rank, correlations, PAIRS
from scripts.analyze_vc_shared_beyond_spiking import KINDS, StatisticBasis, transform_stats, paired_classification
from scripts.residualize_joint_vc_embeddings import variance_metrics
from scripts.compare_e10_visual_regions import read_dataset
from src.artifacts.store import ArtifactStore, write_json

def run(a):
    done=json.loads((a.work/'completed.json').read_text());store=ArtifactStore(a.project/'artifacts');aid=done['analysis_id'];manifest=store.read('analyses',aid,verify=True);folder=store.path('analyses',aid)
    result=json.loads((folder/'results.json').read_text());data=np.load(folder/'metadata.npz');stats=np.load(folder/'statistics/statistics.npz');x=stats['values'];animals=data['animals'];folds=data['folds']
    arrays=[np.load(a.work/'cache'/f'{i}.npy').astype(float) for i in range(3)]
    for i,cid in enumerate(manifest['recipe']['models']):
        cm=store.read('collections',cid,verify=False)
        rows,values,_,_=read_dataset(store,dict(collection_id=cid,recipe=cm['recipe']),'allen_visual_coding')
        order=sorted([j for j,row in enumerate(rows) if row['firing_rate_hz']>0],key=lambda j:rows[j]['unit_uid'])
        np.testing.assert_array_equal([rows[j]['unit_uid'] for j in order],stats['uids'])
        np.testing.assert_array_equal(values[order],arrays[i])
    assert np.isfinite(x).all() and len(animals)==39376
    checks=0;max_error=0.
    full_shared=np.load(folder/'shared_joint_oof.npy');full_adjusted=np.load(folder/'adjusted_shared_joint_oof.npy')
    for f in range(5):
        p=folder/f'fold_{f}';maps=np.load(p/'maps.npz');rep=np.load(p/'representations.npz');pred=np.load(p/'predictions.npz');train=folds!=f;test=~train
        assert not set(animals[train])&set(animals[test]);np.testing.assert_array_equal(maps['train_indices'],np.flatnonzero(train));np.testing.assert_array_equal(maps['test_indices'],np.flatnonzero(test))
        k=int(maps['rank']);assert k==choose_rank(maps['rank_curves'],.9)
        basis=joblib.load(p/'statistic_basis.joblib');ref=StatisticBasis().fit(x[train]);np.testing.assert_array_equal(basis.median,ref.median)
        np.testing.assert_allclose(basis.transform(x[test]),ref.transform(x[test]),atol=1e-12)
        raw=scores(maps,[v[test] for v in arrays],k);design=basis.transform(x[test]);nuisance=joblib.load(p/'nuisance.joblib')
        adjusted=np.split(np.column_stack(raw)-nuisance.predict(design),3,axis=1);z=sum(raw)/3;r=sum(adjusted)/3
        for v,saved in [(z,rep['shared_scores']),(r,rep['adjusted_scores']),(z@maps['w']+maps['bias'],full_shared[test]),(r@maps['w'],full_adjusted[test])]:
            max_error=max(max_error,float(np.abs(v-saved).max()));np.testing.assert_allclose(v,saved,atol=1e-10,rtol=1e-10)
        audit=json.loads((p/'audit.json').read_text())
        np.testing.assert_allclose(audit['adjusted_pair_mean_correlations'],[correlations(adjusted[i],adjusted[j]).mean() for i,j in PAIRS])
        features={'VB-only':arrays[0][test],'IBL-only':arrays[1][test],'Joint':arrays[2][test],'Shared':z,'Adjusted shared':r,'Statistics':design,'Statistics + adjusted':np.column_stack([design,r])}
        for target,key in [('region','region_supported'),('celltype','cell_supported')]:
            mask=data[key][test]
            for kind,values in features.items():
                h=np.load(p/(target+'__'+kind.replace(' ','_')+'.npz'));score=values[mask]@h['w'].T+h['bias'];guess=h['classes'][np.argmax(score,axis=1)]
                np.testing.assert_array_equal(guess,pred[target+'__'+kind]);checks+=1
        for kind,values in [('Shared',z),('Adjusted shared',r)]:
            h=joblib.load(p/(kind.replace(' ','_')+'_stat_probes.joblib'))
            for mode,guess in [('linear',h['linear'].predict(h['scaler'].transform(values))),('tree',h['tree'].predict(values))]:
                np.testing.assert_allclose(h['target_scaler'].inverse_transform(guess),pred['stats_'+mode+'__'+kind],atol=1e-10);checks+=1
    for target in ('region','celltype'):
        saved=np.load(folder/(target+'_predictions.npz'));metrics,diffs=paired_classification(saved['truth'],{k:saved[k] for k in KINDS},saved['animals'],target=='celltype')
        assert metrics==result[target] and diffs==result[target+'_differences']
    vm=variance_metrics(full_shared,full_adjusted)
    for key,val in vm.items():np.testing.assert_allclose(val,result['variance'][key],atol=1e-12)
    target=transform_stats(x)
    for kind in ('Shared','Adjusted shared'):
        for probe in ('linear','tree'):
            pred=np.empty_like(target)
            for f in range(5):pred[folds==f]=np.load(folder/f'fold_{f}/predictions.npz')['stats_'+probe+'__'+kind]
            for j,name in enumerate(stats['names']):
                rec=next(r for r in result['statistic_decoding'] if r['representation']==kind and r['probe']==probe and r['statistic']==name)
                np.testing.assert_allclose(rec['r2'],r2_score(target[:,j],pred[:,j]),atol=1e-12)
    record=dict(state='verified',analysis_id=aid,files_verified=len(manifest['files']),heads_reconstructed=checks,maximum_shared_reconstruction_error=max_error,
                checks=['All outer training/test animals disjoint','Statistic preprocessing refit on training animals reproduces saved basis','All 70 biological heads and 20 nuisance predictions reconstructed','All classification bootstrap intervals and paired differences recomputed','Shared variance and 64 statistic scores independently recomputed'])
    write_json(a.work/'verified.json',record);print(json.dumps(record),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',type=Path,required=True);p.add_argument('--work',type=Path,required=True);a=p.parse_args()
    if not os.environ.get('SLURM_STEP_ID'):p.error('Compute step required')
    run(a)
