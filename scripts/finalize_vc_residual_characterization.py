"""Refine cluster checks and known-identity uncertainty without refitting decoders."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score, silhouette_score
from scripts.examine_vc_shared_residual import (bootstrap_known_identity,geometry_figure,decoding_figure,
    group_projection,PARENT,write_csv)
from src.artifacts.store import ArtifactStore,file_digest,write_json


def reverse_ci(values,delta,animals):
    groups,code=np.unique(animals,return_inverse=True);n=np.bincount(code)
    sums=np.zeros((len(groups),values.shape[1]));np.add.at(sums,code,values)
    q=np.bincount(code,weights=np.sum(values**2,axis=1));d=np.bincount(code,weights=delta)
    w=np.random.default_rng(42).multinomial(len(groups),np.full(len(groups),1/len(groups)),2000)
    denominator=w@q-np.sum((w@sums)**2,axis=1)/(w@n)
    return map(float,np.quantile((w@d)/denominator,[.025,.975]))


def run(work):
    done=json.loads((work/'completed.json').read_text());source=Path(done['path'])
    store=ArtifactStore(source.parent.parent);store.read('analyses',done['analysis_id'],verify=True)
    result=json.loads((source/'results.json').read_text());metadata=np.load(source/'metadata.npz')
    old=result['geometry']['best_cluster'];k=old['k']
    recipe=dict(operation='vc_residual_characterization_final_v1',parent=done['analysis_id'],
        identity_uncertainty='2000 stratified-within-identity neuron bootstrap samples; all known classes retained; conditional on fitted heads and recordings.',
        clustering='Refine exploratory MiniBatch-selected k with full KMeans, 10 starts per seed, seeds42/43/44. Matched-covariance Gaussian reference uses identical full KMeans.',
        k=k,runner_sha256=file_digest(__file__),renderer_sha256=file_digest(Path(__file__).with_name('examine_vc_shared_residual.py')))
    with store.build('analyses',recipe,'VC residual diagnostics, final report',[dict(kind='analyses',id=done['analysis_id'])]) as (stage,aid):
        if stage is not None:
            idata=np.load(source/'identity_predictions.npz')
            for row in result['identity']:
                corrected=bootstrap_known_identity(idata['truth'],idata[row['representation']])
                for key in ('balanced_accuracy','macro_f1'):np.testing.assert_allclose(row[key],corrected[key])
                row.update(corrected)
            pca=np.load(source/'pca.npz');dims=result['geometry']['pcs90'];features=pca['scores'][:,:dims]
            ref=KMeans(n_clusters=k,n_init=10,random_state=42,max_iter=300).fit(features)
            labels=ref.labels_;stability=[]
            for seed in (43,44):
                other=KMeans(n_clusters=k,n_init=10,random_state=seed,max_iter=300).fit_predict(features)
                stability.append(float(adjusted_rand_score(labels,other)))
            gaussian=np.random.default_rng(42).normal(size=features.shape)*np.std(features,axis=0,ddof=1)
            null=KMeans(n_clusters=k,n_init=10,random_state=42,max_iter=300).fit_predict(gaussian)
            null_score=float(silhouette_score(gaussian,null,sample_size=3000,random_state=42))
            best=dict(k=k,silhouette=float(silhouette_score(features,labels,sample_size=3000,random_state=42)),
                region_ami=float(adjusted_mutual_info_score(metadata['regions'],labels)),
                animal_ami=float(adjusted_mutual_info_score(metadata['animals'],labels)),
                outer_fold_ami=float(adjusted_mutual_info_score(metadata['folds'],labels)),
                log_rate_variance_explained_by_clusters=group_projection(metadata['rates'][:,None],labels)[0]['explained_fraction'])
            geometry=result['geometry'];geometry['minibatch_initialization_check']=dict(best_cluster=old,seed_ari=geometry['cluster_seed_ari'])
            geometry.update(best_cluster=best,cluster_seed_ari=stability,matched_gaussian_silhouette=null_score,
                clustering_method='Full KMeans; k selected in initial exploratory MiniBatch sweep; no claim of a true cluster count.')
            saved=np.load(source/'clusters.npz');cluster_arrays={name:saved[name] for name in saved.files};cluster_arrays[f'k{k}']=labels
            np.savez(stage/'clusters.npz',**cluster_arrays)
            np.savez(stage/'full_kmeans_centers.npz',centers=ref.cluster_centers_)
            with (source/'clustering.csv').open() as f:cluster_records=list(csv.DictReader(f))
            write_csv(stage/'minibatch_sweep.csv',cluster_records)
            write_json(stage/'full_kmeans.json',dict(metrics=best,seed_ari=stability,matched_gaussian_silhouette=null_score))
            parent=store.path('analyses',PARENT)
            joint=np.load(work/'cache/3.npy').astype(float);shared=np.load(parent/'joint_prediction_rho_0.9.npy')
            residual=np.load(parent/'joint_residual_rho_0.9.npy').astype(float)
            for row in result['representation_explained_by_rate']:
                kind=row['representation'];delta=np.empty(len(joint))
                for fold in range(5):
                    data=np.load(source/f'fold_{fold}'/'predictions.npz')
                    delta[data['test_indices']]=data[kind+'_from_rate_null_sse']-data[kind+'_from_rate_sse']
                values={'Joint':joint,'Shared':shared,'Residual':residual}[kind]
                row['ci_low'],row['ci_high']=reverse_ci(values,delta,metadata['animals'])
            for name in ('pca.npz','metadata.npz','cohort.csv','region_coverage.csv','region_metrics.csv','rate_metrics.csv'):
                shutil.copyfile(source/name,stage/name)
            write_csv(stage/'identity_metrics.csv',result['identity'])
            write_csv(stage/'rate_explains_structure.csv',result['representation_explained_by_rate'])
            write_json(stage/'results.json',result)
            geometry_figure(stage,metadata,geometry,cluster_records)
            decoding_figure(stage,result['region'],result['rate'],result['identity'])
            shutil.copyfile(__file__,stage/'finalizer.py')
            shutil.copyfile(Path(__file__).with_name('examine_vc_shared_residual.py'),stage/'renderer.py')
            write_json(stage/'verification.json',json.loads((work/'verified.json').read_text()))
    manifest=store.read('analyses',aid,verify=True)
    destination=Path(done['export'])/'final';shutil.copytree(store.path('analyses',aid),destination,dirs_exist_ok=True)
    record=dict(state='completed',analysis_id=aid,numerical_parent=done['analysis_id'],export=str(destination),files_verified=len(manifest['files']))
    write_json(work/'finalized.json',record);print(json.dumps(record),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--work',type=Path,required=True);args=parser.parse_args()
    if not os.environ.get('SLURM_STEP_ID'):parser.error('Compute step required')
    run(args.work)
