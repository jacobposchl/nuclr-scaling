"""Check cell-type predictions, paired uncertainty and label/animal isolation."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
from sklearn.metrics import balanced_accuracy_score,f1_score,confusion_matrix
from scripts.decode_vc_shared_residual_celltype import evaluate,CLASSES
from src.artifacts.store import ArtifactStore,write_json


def run(work):
    # The same animal bootstrap draws must give exact 0/1 paired differences
    # for identical/perfect/fully incorrect predictions, without dropping classes.
    truth=np.repeat(CLASSES,12);animals=np.repeat(np.arange(9),4).astype(str)
    wrong=np.array([CLASSES[(np.flatnonzero(CLASSES==v)[0]+1)%3] for v in truth])
    metrics,differences,_,_=evaluate(truth,{'Joint':truth,'Shared':wrong,'Residual':truth,'Rate only':wrong},animals,repeats=100)
    assert next(r for r in metrics if r['representation']=='Residual')['macro_f1_low']==1
    for r in differences:
        expected=0 if r['baseline']=='Joint' else 1
        np.testing.assert_allclose([r['difference'],r['ci_low'],r['ci_high']],expected)
    done=json.loads((work/'completed.json').read_text());folder=Path(done['path']);store=ArtifactStore(folder.parent.parent)
    manifest=store.read('analyses',done['analysis_id'],verify=True)
    result=json.loads((folder/'results.json').read_text());p=np.load(folder/'predictions.npz');draws=np.load(folder/'bootstrap_draws.npz')
    assert len(set(p['indices']))==result['neurons']==655
    for row in result['metrics']:
        kind=row['representation'];pred=p[kind];truth=p['truth']
        np.testing.assert_allclose(row['balanced_accuracy'],balanced_accuracy_score(truth,pred))
        np.testing.assert_allclose(row['macro_f1'],f1_score(truth,pred,average='macro'))
        np.testing.assert_array_equal(result['confusions'][kind],confusion_matrix(truth,pred,labels=CLASSES))
        for key in ('balanced_accuracy','macro_f1'):
            np.testing.assert_allclose([row[key+'_low'],row[key+'_high']],np.quantile(draws[kind+'_'+key],[.025,.975]))
    for row in result['paired_differences']:
        delta=draws[row['candidate']+'_'+row['metric']]-draws[row['baseline']+'_'+row['metric']]
        np.testing.assert_allclose([row['ci_low'],row['ci_high']],np.quantile(delta,[.025,.975]))
    audit=json.loads((folder/'audit.json').read_text())
    for a in audit:
        assert not set(a['train_animals'])&set(a['test_animals'])
        assert set(a['test_animals'])<=set(a['nested_audit']['outer_test_animals'])
        for b in a['nested_audit']['inner']:
            assert not (set(b['train_animals'])|set(b['test_animals']))&set(a['nested_audit']['outer_test_animals'])
    record=dict(state='verified',analysis_id=done['analysis_id'],files_verified=len(manifest['files']),
                synthetic_paired_bootstrap=True,all_point_estimates=True,all_intervals=True,animal_isolation=True)
    write_json(work/'verified.json',record);print(json.dumps(record))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--work',type=Path,required=True);args=parser.parse_args()
    if not os.environ.get('SLURM_STEP_ID'):parser.error('Compute step required')
    run(args.work)
