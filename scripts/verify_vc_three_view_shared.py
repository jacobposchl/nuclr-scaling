"""Reconstruct all OOF predictions from saved source maps and verify reported metrics."""
import argparse
import json
import os
from pathlib import Path
import shutil
import numpy as np
from scripts.analyze_vc_three_view_shared import scores, choose_rank, render, THRESHOLDS
from scripts.residualize_joint_vc_embeddings import variance_metrics
from src.artifacts.store import ArtifactStore, write_json, file_digest


def run(work):
    complete=json.loads((work/'completed.json').read_text())
    folder=Path(complete['path']);store=ArtifactStore(folder.parent.parent)
    manifest=store.read('analyses',complete['analysis_id'],verify=True)
    cache=work/'cache'
    views=[np.load(cache/f'{i}.npy').astype(float) for i in range(3)]
    joint=np.load(cache/'3.npy').astype(float)
    folds=np.load(cache/'folds.npy');animals=np.load(cache/'animals.npy')
    assert set(folds)==set(range(5))
    results=json.loads((folder/'results.json').read_text())
    errors=[]
    for threshold in THRESHOLDS:
        rebuilt=np.empty_like(joint)
        for fold in range(5):
            selected=folds==fold
            assert not set(animals[selected]) & set(animals[~selected])
            model=np.load(folder/f'fold_{fold}'/'shared_model.npz')
            np.testing.assert_array_equal(model['test_indices'],np.flatnonzero(selected))
            params=np.load(folder/f'fold_{fold}'/f'rho_{threshold}.npz')
            k=choose_rank(model['rank_validation'],threshold)
            assert k==int(params['rank'])
            consensus=sum(scores(model,[x[selected] for x in views],k))/3
            rebuilt[selected]=consensus@params['w']+params['bias']
        saved=np.load(folder/f'joint_prediction_rho_{threshold}.npy')
        np.testing.assert_allclose(rebuilt,saved,atol=1e-10,rtol=1e-10)
        residual=joint-rebuilt
        np.testing.assert_allclose(residual,np.load(folder/f'joint_residual_rho_{threshold}.npy'),atol=1e-6,rtol=1e-6)
        reported=next(r for r in results['results'] if r['threshold']==threshold)
        for key,value in variance_metrics(joint,residual).items():
            np.testing.assert_allclose(value,reported[key],atol=1e-12)
        errors.append(dict(threshold=threshold,max_prediction_error=float(np.max(np.abs(rebuilt-saved)))))
    record=dict(state='verified',analysis_id=complete['analysis_id'],files_verified=len(manifest['files']),
                prediction_checks=errors,folds=5,animal_separation=True)
    recipe=dict(operation='vc_three_view_shared_presentation_v1',parent=complete['analysis_id'],
                renderer_sha256=file_digest(Path(__file__).with_name('analyze_vc_three_view_shared.py')),
                verifier_sha256=file_digest(__file__))
    with store.build('analyses',recipe,'VC shared structure presentation',
                     [dict(kind='analyses',id=complete['analysis_id'])]) as (stage,presentation_id):
        if stage is not None:
            render(stage,np.load(folder/'cka.npy'),results['results'],results['neurons'],results['animals'])
            write_json(stage/'verification.json',record)
            shutil.copyfile(__file__,stage/'verifier.py')
            shutil.copyfile(Path(__file__).with_name('analyze_vc_three_view_shared.py'),stage/'renderer.py')
    store.read('analyses',presentation_id,verify=True)
    shutil.copytree(store.path('analyses',presentation_id),Path(complete['export'])/'presentation',dirs_exist_ok=True)
    record['presentation_id']=presentation_id
    write_json(work/'verified.json',record);print(json.dumps(record))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--work',type=Path,required=True)
    args=parser.parse_args()
    if not os.environ.get('SLURM_STEP_ID'):parser.error('Compute step required')
    run(args.work)
