"""Transfer frozen VB-encoder VC cell-type heads to matched IBL-encoder features."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import combinations
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import time
import numpy as np
from sklearn.metrics import balanced_accuracy_score,confusion_matrix,recall_score

from scripts.compare_e10_visual_regions import read_dataset
from scripts.compare_vc_embedding_similarity import linear_cka
from scripts.residualize_joint_vc_embeddings import select_alpha,ridge_path,ALPHAS
from src.artifacts.store import ArtifactStore,digest,file_digest,write_json

PARENT='dfa23fb819e0a71451eabea3727bd7b19a958333f519ff25b70f3aa421c271e8'
EPOCHS=(5,10,15,20,25,30)
MODES=('vb_native','ibl_native','direct','procrustes','ridge')
NAMES={'vb_native':'VB-only · own decoder','ibl_native':'IBL-only · own decoder',
       'direct':'IBL-only → VB decoder, direct','procrustes':'IBL-only → aligned → VB decoder',
       'ridge':'IBL-only → ridge map → VB decoder'}


def write_csv(path,rows):
    with Path(path).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def similarity_map(x,y):
    """Least-squares translation, orthogonal rotation/reflection, and one scalar scale."""
    mx,my=x.mean(0),y.mean(0)
    xc,yc=x-mx,y-my
    u,s,vt=np.linalg.svd(xc.T@yc,full_matrices=False)
    rotation=u@vt
    scale=float(s.sum()/np.sum(xc*xc))
    weights=scale*rotation
    np.testing.assert_allclose(rotation.T@rotation,np.eye(x.shape[1]),atol=1e-10)
    return weights,my-mx@weights,scale


def map_training_mask(all_animals,rates,cell_animals,folds,fold):
    training=set(cell_animals[folds!=fold]);heldout=set(cell_animals[folds==fold])
    if training&heldout:raise ValueError('Animal leakage in decoder folds')
    mask=np.isin(all_animals,list(training))&(rates>0)
    assert not set(all_animals[mask])&heldout
    assert set(all_animals[mask])==training
    return mask


def predict(x,coef,intercept,classes):
    return classes[np.argmax(x@coef.T+intercept,axis=1)]


def bootstrap(labels,animals,predictions,repeats=5000):
    """Paired resampling of animals within each of the three optotagged classes."""
    subjects,g=np.unique(animals,return_inverse=True);classes=np.unique(labels)
    subject_types=[]
    for subject in subjects:
        types=np.unique(labels[animals==subject]);assert len(types)==1
        subject_types.append(types[0])
    subject_types=np.array(subject_types);totals=np.bincount(g)
    rng=np.random.default_rng(42);draws={name:np.zeros(repeats) for name in predictions}
    for label in classes:
        selected=np.flatnonzero(subject_types==label)
        weights=rng.multinomial(len(selected),np.full(len(selected),1/len(selected)),repeats)
        denominator=weights@totals[selected]
        for name,values in predictions.items():
            correct=np.bincount(g,weights=(values==labels).astype(float),minlength=len(subjects))
            draws[name]+=(weights@correct[selected])/denominator/len(classes)
    return draws


def analyze(task):
    root,epoch,destination=task;store=ArtifactStore(root);parent=store.path('analyses',PARENT)
    recipe=store.read('analyses',PARENT,verify=False)['recipe']
    entries={short:next(e for e in recipe['entries'] if e['epoch']==epoch and e['variant']==variant)
             for short,variant in (('vb','VB-only 10.5M'),('ibl','IBL-only 10.5M'))}
    arrays={};payloads={};rows=None
    for short,entry in entries.items():
        metadata,x,pooling,consumed=read_dataset(store,entry,'allen_visual_coding')
        assert dict(rows=digest(metadata),pooling=digest(pooling))==recipe['reference']
        assert x.shape==(len(metadata),256)
        arrays[short]=x.astype(np.float64);payloads[short]=consumed;rows=metadata
    with np.load(parent/'cohorts/vc_cell_type.npz') as saved:
        cohort={k:saved[k].copy() for k in saved.files}
    indices=cohort['indices'];labels=cohort['labels'];animals=cohort['animal'];folds=cohort['folds'];classes=np.unique(labels)
    np.testing.assert_array_equal([rows[i]['unit_uid'] for i in indices],cohort['unit_uid'])
    np.testing.assert_array_equal([rows[i]['subject_uid'] for i in indices],animals)
    assert set(classes)=={'Pvalb','Sst','Vip'}
    all_animals=np.array([r['subject_uid'] for r in rows]);rates=np.array([r['firing_rate_hz'] for r in rows])
    heads={};old_predictions={}
    for short,entry in entries.items():
        path=parent/'vc_cell_type'/entry['label']
        with np.load(path/'heads.npz') as saved:heads[short]={k:saved[k].copy() for k in saved.files}
        with np.load(path/'predictions.npz') as saved:
            for key in ('unit_uid','labels','animal','folds'):np.testing.assert_array_equal(saved[key],cohort[key])
            old_predictions[short]=saved['predictions'].copy()
        np.testing.assert_array_equal(heads[short]['classes'],classes)
    predictions={name:np.empty_like(labels) for name in MODES}
    folder=Path(destination)/f'E{epoch}';folder.mkdir()
    audits=[];fit_metrics=[]
    for fold in range(5):
        test=folds==fold;query_indices=indices[test]
        coef=heads['vb'][f'fold{fold}_coef'];intercept=heads['vb'][f'fold{fold}_intercept']
        predictions['vb_native'][test]=predict(arrays['vb'][query_indices],coef,intercept,classes)
        predictions['ibl_native'][test]=predict(arrays['ibl'][query_indices],heads['ibl'][f'fold{fold}_coef'],heads['ibl'][f'fold{fold}_intercept'],classes)
        predictions['direct'][test]=predict(arrays['ibl'][query_indices],coef,intercept,classes)
        map_train=map_training_mask(all_animals,rates,animals,folds,fold)
        train_x,train_y=arrays['ibl'][map_train],arrays['vb'][map_train]
        w,b,scale=similarity_map(train_x,train_y)
        alpha,losses=select_alpha(train_x,train_y,all_animals[map_train],42+fold)
        _,ridge_w,ridge_b=next(ridge_path(train_x,train_y,(alpha,)))
        maps={'procrustes':(w,b),'ridge':(ridge_w,ridge_b)}
        # Geometry evaluated on all positive neurons from outer-test animals, not mapping-training animals.
        geometry_test=np.isin(all_animals,animals[test])&(rates>0)
        for name,(weights,bias) in maps.items():
            aligned=arrays['ibl'][query_indices]@weights+bias
            predictions[name][test]=predict(aligned,coef,intercept,classes)
            # An independent composition of map and head must reproduce transfer predictions.
            np.testing.assert_array_equal(predictions[name][test],predict(arrays['ibl'][query_indices],coef@weights.T,intercept+bias@coef.T,classes))
            target=arrays['vb'][geometry_test];estimate=arrays['ibl'][geometry_test]@weights+bias
            fit_metrics.append(dict(fold=fold,method=name,heldout_embedding_r2=float(1-np.sum((target-estimate)**2)/np.sum((target-target.mean(0))**2)),
                                    heldout_neurons=int(geometry_test.sum()),mapping_train_neurons=int(map_train.sum())))
        np.savez_compressed(folder/f'fold{fold}_maps.npz',procrustes_weights=w,procrustes_intercept=b,scale=scale,
            ridge_weights=ridge_w,ridge_intercept=ridge_b,alpha=alpha,alphas=np.array(ALPHAS),inner_losses=losses,
            training_animals=np.unique(all_animals[map_train]),test_animals=np.unique(animals[test]))
        audits.append(dict(fold=fold,mapping_train_animals=sorted(set(all_animals[map_train])),
            decoder_train_animals=sorted(set(animals[~test])),test_animals=sorted(set(animals[test])),
            mapping_train_neurons=int(map_train.sum()),test_labeled_neurons=int(test.sum()),ridge_alpha=alpha))
    for short in ('vb','ibl'):np.testing.assert_array_equal(predictions[short+'_native'],old_predictions[short])
    draws=bootstrap(labels,animals,predictions);scores={name:float(balanced_accuracy_score(labels,p)) for name,p in predictions.items()}
    metrics=[]
    for name,values in predictions.items():
        low,high=np.quantile(draws[name],[.025,.975]);recalls=recall_score(labels,values,labels=classes,average=None)
        metrics.append(dict(epoch=epoch,method=name,balanced_accuracy=scores[name],bootstrap_low=float(low),bootstrap_high=float(high),
                            pvalb_recall=float(recalls[0]),sst_recall=float(recalls[1]),vip_recall=float(recalls[2]),neurons=len(labels),animals=len(set(animals))))
    differences=[]
    for baseline,candidate in combinations(MODES,2):
        lo,hi=np.quantile(draws[candidate]-draws[baseline],[.025,.975])
        differences.append(dict(epoch=epoch,baseline=baseline,candidate=candidate,difference=scores[candidate]-scores[baseline],bootstrap_low=float(lo),bootstrap_high=float(hi)))
    geometry=dict(all_positive_cka=linear_cka(arrays['vb'][rates>0],arrays['ibl'][rates>0]),
                  labeled_cell_cka=linear_cka(arrays['vb'][indices],arrays['ibl'][indices]))
    np.savez_compressed(folder/'predictions.npz',unit_uid=cohort['unit_uid'],labels=labels,animal=animals,folds=folds,classes=classes,
        **{name+'_predictions':p for name,p in predictions.items()},
        **{name+'_confusion':confusion_matrix(labels,p,labels=classes) for name,p in predictions.items()})
    np.savez_compressed(folder/'bootstrap_draws.npz',**draws)
    write_csv(folder/'metrics.csv',metrics);write_csv(folder/'paired_differences.csv',differences);write_csv(folder/'alignment_metrics.csv',fit_metrics)
    write_json(folder/'fold_audit.json',audits);write_json(folder/'geometry.json',geometry)
    write_json(folder/'provenance.json',dict(entries=entries,reference=recipe['reference'],consumed_payloads=payloads,native_predictions_reproduced=True))
    print(f'E{epoch}: '+', '.join(f'{k} {100*v:.1f}%' for k,v in scores.items()),flush=True)
    return metrics,differences


def render(stage,metrics):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'svg.fonttype':'none','font.size':10})
    fig,ax=plt.subplots(figsize=(9,5.7))
    for name,color,style in zip(MODES,('#D88B25','#7B5CA5','#777777','#15958B','#2878B5'),('-','-','--','-','-')):
        selected=sorted([r for r in metrics if r['method']==name],key=lambda r:r['epoch'])
        ax.plot(EPOCHS,[100*r['balanced_accuracy'] for r in selected],style,marker='o',lw=2,ms=4,label=NAMES[name],color=color)
    ax.axhline(100/3,color='#BBBBBB',ls=':',lw=1,label='Chance (33.3%)')
    ax.set(xlabel='Pretraining epoch',ylabel='Held-out balanced accuracy (%)',xticks=EPOCHS,ylim=(0,100),xlim=(4,31))
    ax.grid(axis='y',color='#E7E9EC');ax.spines[['top','right']].set_visible(False)
    ax.set_title('Can the VB-only cell-type decoder read IBL-only embeddings?',loc='left',fontsize=14,fontweight='bold',pad=15)
    ax.legend(loc='lower left',frameon=False,fontsize=9,ncol=2)
    fig.text(.5,.06,'Same 655 VC neurons / 16 animals; Pvalb, SST, VIP. Frozen decoder heads and original five animal folds.',ha='center',fontsize=8.5,color='#555555')
    fig.text(.5,.025,'Alignment uses paired embeddings from training animals only, without cell-type labels; no held-out-animal fitting.',ha='center',fontsize=8.5,color='#555555')
    fig.subplots_adjust(left=.10,right=.98,bottom=.18,top=.86)
    for ext in ('png','pdf','svg'):fig.savefig(stage/f'vc_decoder_transfer.{ext}',dpi=230,facecolor='white')
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store',type=Path,required=True);parser.add_argument('--work',type=Path,required=True)
    args=parser.parse_args()
    assert os.environ.get('SLURM_JOB_ID') and os.environ.get('SLURM_STEP_ID')
    assert int(os.environ.get('SLURM_CPUS_PER_TASK','1'))>=2
    store=ArtifactStore(args.store);store.read('analyses',PARENT,verify=True);started=time.monotonic()
    recipe=dict(operation='vc_frozen_vb_decoder_transfer_v1',parent=PARENT,epochs=EPOCHS,
        task='VC Pvalb/Sst/Vip, original 655 neurons and 16 animals; original five animal-held-out decoder folds',
        decoder='Reuse original frozen VB-only encoder LDA heads trained on VC labels; reproduce native VB and IBL predictions exactly',
        direct='Apply same VB head coefficients and intercept to untransformed IBL-only coordinates',
        alignment='IBL-only to VB-only using all positive-rate VC neurons belonging to decoder-training animals only; no labels used to fit either map',
        methods=['Translation + orthogonal Procrustes with one isotropic scale','Ridge with intercept; inner three training-animal folds choose embedding MSE, never classification accuracy'],
        uncertainty='5000 paired bootstraps of fixed out-of-fold predictions, animals resampled within cell type, seed42; no refitting',
        runner_sha256=file_digest(__file__),helpers={name:file_digest(Path(__file__).with_name(name+'.py')) for name in ('compare_e10_visual_regions','residualize_joint_vc_embeddings','compare_vc_embedding_similarity')},
        caveats=['High CKA does not imply interchangeable feature coordinates or identical low-variance cell-type directions.',
                 'Procrustes and ridge alignment use auxiliary paired training neurons; native probes use labeled neurons only.',
                 'Failure of one mapping/decoder does not prove information is absent.',
                 'Exploratory previously inspected cohort, one encoder seed per variant, limited labeled animals; bootstrap conditions on fitted heads/maps.'])
    with store.build('analyses',recipe,'Frozen VC cell-type decoder transfer from VB-only to IBL-only',[dict(kind='analyses',id=PARENT)]) as (stage,aid):
        if stage is not None:
            shutil.copyfile(__file__,stage/'runner.py')
            with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn')) as pool:
                results=list(pool.map(analyze,[(str(store.root),e,str(stage)) for e in EPOCHS]))
            metrics=[r for m,_ in results for r in m];differences=[r for _,d in results for r in d]
            write_csv(stage/'metrics.csv',metrics);write_csv(stage/'paired_differences.csv',differences);render(stage,metrics)
            write_json(stage/'index.json',dict(epochs=EPOCHS,native_predictions_reproduced=True,mapping_fits=60,caveats=recipe['caveats']))
    manifest=store.read('analyses',aid,verify=True);args.work.mkdir(parents=True,exist_ok=True)
    result=dict(state='completed',analysis_id=aid,path=str(store.path('analyses',aid)),files_verified=len(manifest['files']),elapsed_seconds=time.monotonic()-started)
    write_json(args.work/'completed.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':main()
