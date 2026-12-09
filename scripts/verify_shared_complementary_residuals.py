"""Reconstruct held-out residuals and predictions from saved maps; replot results."""
import argparse
import json
import os
from pathlib import Path
import shutil
import numpy as np
from scripts.analyze_shared_complementary_residuals import residuals,designs,r2,render,KINDS,THRESHOLDS
from src.artifacts.store import ArtifactStore,file_digest,write_json


def run(args):
    store=ArtifactStore(args.store);parent=store.read('analyses',args.analysis,verify=True)
    origin=store.path('analyses',args.analysis)
    results=json.loads((origin/'results.json').read_text())
    checks=[]
    for dataset in ('VB','IBL'):
        cache=args.work/'cache'/dataset
        rows=json.loads((cache/'rows.json').read_text())
        test=np.array([r['split']=='eval' for r in rows]);groups=np.array([r['subject_uid'] for r in rows])
        assert not set(groups[test])&set(groups[~test])
        x,y,j=[np.asarray(np.load(cache/f'{name}.npy',mmap_mode='r')[test],dtype=np.float64) for name in ('vb','ibl','joint')]
        for threshold in THRESHOLDS:
            folder=origin/dataset/f'rho_{threshold:g}'
            with np.load(folder/'maps.npz') as saved,np.load(folder/'eval_predictions.npz') as predictions:
                canonical={key:saved[key] for key in ('mx','my','ax','ay','regularized_correlations')}
                model=dict(cca=canonical,k=int(saved['rank']),wx=saved['shared_vb_coef'],bx=saved['shared_vb_intercept'],
                    wy=saved['shared_ibl_coef'],by=saved['shared_ibl_intercept'],wj=saved['shared_joint_coef'],bj=saved['shared_joint_intercept'])
                rx,ry,rj,sj=residuals(model,x,y,j)
                np.testing.assert_array_equal(predictions['unit_uid'],np.array([r['unit_uid'] for r in rows])[test])
                np.testing.assert_array_equal(predictions['animal'],groups[test])
                for name,values in (('vb_residual',rx),('ibl_residual',ry),('joint_residual',rj),('joint_shared',sj)):
                    np.testing.assert_allclose(predictions[name],values,atol=2e-6,rtol=2e-6)
                metrics={m['metric']:m['value'] for m in next(r for r in results if r['dataset']==dataset and r['threshold']==threshold)['metrics']}
                for kind in KINDS:
                    features,target=designs(kind,rx,ry,rj,x,y,j)
                    reconstructed=features@saved[kind+'_coef']+saved[kind+'_intercept']
                    np.testing.assert_allclose(predictions[kind+'_prediction'],reconstructed,atol=2e-6,rtol=2e-6)
                    if kind in ('vb','ibl','both'):
                        np.testing.assert_allclose(r2(target,reconstructed),metrics['residual_r2_'+kind],atol=1e-10)
                if threshold==.9:
                    for name,values in (('vb',rx),('ibl',ry),('joint',rj)):
                        np.testing.assert_allclose(np.load(folder/f'{name}_residual_all.npy',mmap_mode='r')[test],values,atol=2e-6,rtol=2e-6)
                checks.append(dict(dataset=dataset,threshold=threshold,eval_neurons=len(x),maps_and_scores_reconstructed=True))
    recipe=dict(operation='verified_shared_residual_summary_figure_v1',parent=args.analysis,
        verifier_sha256=file_digest(__file__),renderer_sha256=file_digest(Path(__file__).with_name('analyze_shared_complementary_residuals.py')),
        changes='Fixed comparative axis limits; below-axis shuffle results explicitly annotated. No numerical refitting.')
    with store.build('analyses',recipe,'Verified shared/complementary residual summary',
                     [dict(kind='analyses',id=args.analysis)]) as (stage,aid):
        if stage is not None:
            shutil.copyfile(__file__,stage/'verifier.py')
            shutil.copyfile(Path(__file__).with_name('analyze_shared_complementary_residuals.py'),stage/'renderer.py')
            write_json(stage/'verification.json',dict(source_files_verified=len(parent['files']),checks=checks))
            for name in ('metrics.csv','coverage.csv','results.json'):shutil.copyfile(origin/name,stage/name)
            render(stage,results)
    manifest=store.read('analyses',aid,verify=True)
    shutil.copytree(store.path('analyses',aid),args.export,dirs_exist_ok=True)
    result=dict(figure_analysis_id=aid,source_analysis_id=args.analysis,export=str(args.export),
                figure_files_verified=len(manifest['files']),checks=checks)
    write_json(args.work/'verified.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('store','work','export'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--analysis',required=True);args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):parser.error('Authorized compute step required')
    run(args)
