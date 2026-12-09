"""Verify saved decoder predictions, split isolation, PCA and cluster summaries."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
from sklearn.metrics import adjusted_mutual_info_score, balanced_accuracy_score, f1_score, r2_score
from scripts.examine_vc_shared_residual import KINDS, PARENT
from src.artifacts.store import ArtifactStore, write_json


def run(work):
    done=json.loads((work/'completed.json').read_text());folder=Path(done['path'])
    store=ArtifactStore(folder.parent.parent);manifest=store.read('analyses',done['analysis_id'],verify=True)
    parent=store.path('analyses',PARENT)
    meta=np.load(folder/'metadata.npz');joint=np.load(work/'cache/3.npy').astype(float)
    shared=np.load(parent/'joint_prediction_rho_0.9.npy');residual=np.load(parent/'joint_residual_rho_0.9.npy').astype(float)
    result=json.loads((folder/'results.json').read_text());folds=meta['folds'];animals=meta['animals']
    features={'Joint':joint,'Shared':shared,'Residual':residual,'Rate only':meta['rates'][:,None]}
    checks=[]
    for f in range(5):
        train,test=folds!=f,folds==f;d=folder/f'fold_{f}'
        audit=json.loads((d/'audit.json').read_text())
        assert set(audit['outer_train_animals'])==set(animals[train])
        assert set(audit['outer_test_animals'])==set(animals[test])
        inner_test=[]
        for entry in audit['inner']:
            a,b=set(entry['train_animals']),set(entry['test_animals'])
            assert not a&b and a|b==set(animals[train]) and not (a|b)&set(animals[test])
            inner_test.extend(b)
        assert sorted(inner_test)==sorted(set(animals[train]))
        predictions=np.load(d/'predictions.npz')
        np.testing.assert_array_equal(predictions['test_indices'],np.flatnonzero(test))
        region_ids=predictions['region_test_indices']
        np.testing.assert_array_equal(region_ids,np.flatnonzero(test&meta['region_supported']))
        for kind,x in features.items():
            head=np.load(d/(kind.replace(' ','_')+'_region_head.npz'))
            logits=x[region_ids]@head['w'].T+head['bias']
            predicted=head['classes'][np.argmax(logits,axis=1)]
            np.testing.assert_array_equal(predicted,predictions[kind+'_region'])
            global_pred=np.load(folder/f'{kind.replace(" ","_")}_region_predictions.npy')
            np.testing.assert_array_equal(predicted,global_pred[region_ids])
            if kind!='Rate only':
                head=np.load(d/(kind+'_rate_head.npz'))
                rebuilt=x[test]@head['w']+head['bias']
                np.testing.assert_allclose(rebuilt,predictions[kind+'_rate'],atol=2e-5,rtol=2e-5)
        checks.append(dict(fold=f,split_isolated=True,region_heads=4,rate_heads=3))
    for r in result['region']:
        pred=np.load(folder/f'{r["representation"].replace(" ","_")}_region_predictions.npy')[meta['region_supported']]
        truth=meta['regions'][meta['region_supported']]
        np.testing.assert_allclose(r['macro_f1'],f1_score(truth,pred,average='macro'))
        np.testing.assert_allclose(r['balanced_accuracy'],balanced_accuracy_score(truth,pred))
    for r in result['rate']:
        pred=np.load(folder/f'{r["representation"]}_rate_predictions.npy')
        np.testing.assert_allclose(r['r2'],r2_score(meta['rates'],pred))
    idsaved=np.load(folder/'identity_predictions.npz');ids=idsaved['indices'];identity_truth=idsaved['truth']
    for r in result['identity']:
        np.testing.assert_allclose(r['macro_f1'],f1_score(identity_truth,idsaved[r['representation']],average='macro'))
        np.testing.assert_allclose(r['balanced_accuracy'],balanced_accuracy_score(identity_truth,idsaved[r['representation']]))
    assert np.all(folds[ids]==0)
    pca=np.load(folder/'pca.npz')
    np.testing.assert_allclose((residual[:2000]-pca['mean'])@pca['components'].T,pca['scores'][:2000],atol=1e-8,rtol=1e-8)
    np.testing.assert_allclose(pca['components']@pca['components'].T,np.eye(256),atol=1e-8)
    np.testing.assert_allclose(pca['explained_variance_ratio'].sum(),1,atol=1e-10)
    cluster=result['geometry']['best_cluster'];lab=np.load(folder/'clusters.npz')[f'k{cluster["k"]}']
    np.testing.assert_allclose(cluster['region_ami'],adjusted_mutual_info_score(meta['regions'],lab))
    np.testing.assert_allclose(cluster['animal_ami'],adjusted_mutual_info_score(meta['animals'],lab))
    record=dict(state='verified',analysis_id=done['analysis_id'],files_verified=len(manifest['files']),fold_checks=checks,
                identity_metrics=True,pca=True,clustering_associations=True)
    write_json(work/'verified.json',record);print(json.dumps(record))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--work',type=Path,required=True);args=parser.parse_args()
    if not os.environ.get('SLURM_STEP_ID'):parser.error('Compute step required')
    run(args.work)
