"""Rebuild paired common components, PCA energies, and every sequential rate prediction."""
import argparse
import csv
import json
import os
from pathlib import Path
import numpy as np
from scripts.analyze_vc_pair_shared_rate import shared_components, bootstrap_ratio
from scripts.analyze_shared_complementary_residuals import choose_rank
from scripts.compare_e10_visual_regions import read_dataset
from scripts.compare_vc_embedding_similarity import linear_cka
from src.artifacts.store import ArtifactStore,write_json

def run(args):
    done=json.loads((args.work/'completed.json').read_text());store=ArtifactStore(args.project/'artifacts');aid=done['analysis_id'];manifest=store.read('analyses',aid,verify=True);stage=store.path('analyses',aid)
    data=np.load(stage/'metadata.npz');folds=data['folds'];animals=data['animals'];rates=data['rates'];result=json.loads((stage/'results.json').read_text())
    arrays=[np.load(args.work/f'{i}.npy').astype(float) for i in range(2)]
    for i,cid in enumerate(manifest['recipe']['models']):
        cm=store.read('collections',cid,verify=False);rows,x,_,_=read_dataset(store,dict(collection_id=cid,recipe=cm['recipe']),'allen_visual_coding')
        order=sorted([j for j,r in enumerate(rows) if r['firing_rate_hz']>0],key=lambda j:rows[j]['unit_uid'])
        np.testing.assert_array_equal([rows[j]['unit_uid'] for j in order],data['uids']);np.testing.assert_array_equal(x[order],arrays[i])
    np.testing.assert_allclose(linear_cka(*arrays),result['raw_cka'],atol=1e-12)
    count=0;max_error=0.
    for f in range(5):
        folder=stage/f'fold_{f}';params=np.load(folder/'common_map.npz');saved=np.load(folder/'components.npz');train=folds!=f;test=~train
        assert not set(animals[train])&set(animals[test]);np.testing.assert_array_equal(params['test_indices'],np.flatnonzero(test));np.testing.assert_array_equal(params['train_indices'],np.flatnonzero(train))
        k=int(params['rank']);assert k==choose_rank(params['rank_validation'],.9)
        sa,_,_=shared_components(params,arrays[0][train],arrays[1][train],k,params);sb,rb,_=shared_components(params,arrays[0][test],arrays[1][test],k,params)
        for i in range(2):
            np.testing.assert_allclose(sb[i],saved[f'shared_{i}'],atol=1e-10);np.testing.assert_allclose(rb[i],saved[f'remainder_{i}'],atol=1e-10)
            np.testing.assert_allclose(sb[i]+rb[i],arrays[i][test],atol=1e-10)
            pca=np.load(folder/f'pca_{i}.npz');basis=pca['basis'];mean=pca['mean'];pa=(sa[i]-mean)@basis;pb=(sb[i]-mean)@basis
            np.testing.assert_allclose(basis.T@basis,np.eye(k),atol=1e-10)
            np.testing.assert_allclose((sa[i]-mean).T@(sa[i]-mean)/len(pa)@basis,basis*pca['spectrum'][:k],atol=1e-10)
            np.testing.assert_allclose(np.sum((pb-pb.mean(0))**2,axis=0),pca['heldout_pc_energy'],atol=1e-8)
            for target_name,target in [('raw_hz',rates),('log1p_hz',np.log1p(rates))]:
                m=np.load(folder/f'rate_{i}_{target_name}.npz');dirs=m['directions'];coeff=m['coefficients'];q=len(dirs)
                np.testing.assert_allclose(dirs@dirs.T,np.eye(q),atol=1e-10);np.testing.assert_allclose(m['original_directions'],dirs@basis.T,atol=1e-10)
                rebuilt=(pb-m['mean'])@coeff.T+m['rate_mean'];max_error=max(max_error,float(np.abs(rebuilt-m['predictions']).max()));np.testing.assert_allclose(rebuilt,m['predictions'],atol=1e-10)
                # Recompute every training R2 and ensure no coefficient reuses an already removed direction.
                trainpred=(pa-m['mean'])@coeff.T+m['rate_mean'];r2=1-np.sum((trainpred-target[train,None])**2,axis=0)/np.sum((target[train]-target[train].mean())**2)
                np.testing.assert_allclose(r2,m['training_r2'],atol=1e-9);assert r2[-1]<=.01+1e-10
                center=pb-pb.mean(0);energy=float(np.sum(center**2))
                for step in range(q+1):
                    if step:np.testing.assert_allclose(dirs[:step]@coeff[step],0,atol=1e-9)
                    explicit=center-(center@dirs[:step].T)@dirs[:step]
                    np.testing.assert_allclose(np.sum(explicit**2),m['retained_variance_sum'][step],rtol=1e-10,atol=1e-8)
                    count+=1
    with (stage/'rate_removal_curves.csv').open() as f:curves=list(csv.DictReader(f))
    for i,name in enumerate(('VB-only','IBL-only')):
        for target_name,target in [('raw_hz',rates),('log1p_hz',np.log1p(rates))]:
            predicted=np.empty(len(rates));remaining=np.empty(len(rates));original=np.empty(len(rates))
            for f in range(5):
                test=folds==f;m=np.load(stage/f'fold_{f}/rate_{i}_{target_name}.npz');s=np.load(stage/f'fold_{f}/components.npz')[f'shared_{i}'];center=s-s.mean(0);dirs=m['original_directions']
                predicted[test]=m['predictions'][:,-1];original[test]=np.sum(center**2,axis=1);remaining[test]=np.sum((center-(center@dirs.T)@dirs)**2,axis=1)
            expected=result['models'][i]['rate'][target_name];ci=bootstrap_ratio(remaining,original,animals)
            np.testing.assert_allclose([ci['value'],ci['low'],ci['high']],[expected['final_retained'],expected['low'],expected['high']],atol=1e-10)
            r2=1-np.sum((predicted-target)**2)/np.sum((target-target.mean())**2);np.testing.assert_allclose(r2,expected['final_r2'],atol=1e-12)
    record=dict(state='verified',analysis_id=aid,files_verified=len(manifest['files']),sequential_states_checked=count,maximum_prediction_reconstruction_error=max_error,
        checks=['Both original collections match cached neurons and embeddings','CCA rank selection and held-out animal isolation','Shared plus remainder equals original','PCA eigensystems and held-out energies','Every sequential direction orthogonal, each training R2 and test prediction reconstructed','Direct projections reproduce every variance-retention state','Final animal-bootstrap intervals and held-out rate R2 recomputed'])
    write_json(args.work/'verified.json',record);print(json.dumps(record),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',type=Path,required=True);p.add_argument('--work',type=Path,required=True);a=p.parse_args()
    if not os.environ.get('SLURM_STEP_ID'):p.error('Compute step required')
    run(a)
