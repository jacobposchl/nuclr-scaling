"""Diagnose global/local VC geometry changes using existing matched embeddings."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from itertools import combinations
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import time

import numpy as np

from scripts.compare_vc_embedding_similarity import (
    EPOCHS, NAMES, VARIANTS, linear_cka, read_vc, remove_effects, write_csv,
)
from src.artifacts.store import ArtifactStore, digest, file_digest, write_json

MODES = ("raw", "session_rate_residual")
RANKS = (8, 16, 32, 64, 128, 256)
PAIRS = ((0, 1), (1, 2), (0, 2))


def spectrum(x):
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean(axis=0)
    values, vectors = np.linalg.eigh(x.T @ x)
    values, vectors = values[::-1], vectors[:, ::-1]
    tolerance = values[0] * 1e-10
    keep = values > tolerance
    values, vectors = values[keep], vectors[:, keep]
    return x, values, vectors


def subspace_scores(x, y, sx, sy, vx, vy, rank):
    """Compare the same truncated PCA spaces with and without variance weighting."""
    rank = min(rank, len(sx), len(sy))
    cross = vx[:, :rank].T @ (x.T @ y) @ vy[:, :rank]
    overlap = cross / np.sqrt(sx[:rank, None] * sy[None, :rank])
    weighted = np.sum(cross**2) / np.sqrt(np.sum(sx[:rank]**2) * np.sum(sy[:rank]**2))
    equal = np.sum(overlap**2) / rank
    assert -1e-8 <= weighted <= 1 + 1e-8 and -1e-8 <= equal <= 1 + 1e-8
    return float(weighted), float(equal), rank


def paired_summary(before, after, seed=42):
    """Paired percentile bootstrap over equally weighted recording/animal summaries."""
    before, after = np.asarray(before), np.asarray(after)
    assert before.shape == after.shape and before.ndim == 1 and len(before) > 1
    delta = after - before
    rng = np.random.default_rng(seed)
    sample = rng.integers(len(delta), size=(10000, len(delta)))
    lo, hi = np.quantile(delta[sample].mean(axis=1), [.025, .975])
    return dict(epoch5=float(before.mean()), epoch30=float(after.mean()),
                delta=float(delta.mean()), delta_ci_low=float(lo), delta_ci_high=float(hi),
                recordings=len(delta), increasing=int(np.sum(delta > 0)),
                decreasing=int(np.sum(delta < 0)), unchanged=int(np.sum(delta == 0)))


def epoch_task(task):
    root, epoch, entries, reference, destination, source_metrics = task
    store = ArtifactStore(root)
    arrays, consumed = {}, {}
    for entry in entries:
        rows, x, pooling, payloads = read_vc(store, entry)
        assert dict(rows=digest(rows), pooling=digest(pooling)) == reference
        arrays[entry['variant']] = x
        consumed[entry['variant']] = dict(collection_id=entry['collection_id'], payloads=payloads)
    sessions = np.array([r['session_uid'] for r in rows])
    rates = np.array([r['firing_rate_hz'] for r in rows])
    spectral, comparisons, per_session = [], [], []
    for mode in MODES:
        decomposed = {}
        for name in NAMES:
            x = remove_effects(arrays[name], sessions, rates, mode)
            decomposed[name] = spectrum(x)
            _, values, _ = decomposed[name]
            p = values / values.sum()
            spectral.append(dict(epoch=epoch, mode=mode, encoder=name,
                numerical_rank=len(values), participation_ratio=float(1 / np.sum(p**2)),
                entropy_rank=float(np.exp(-np.sum(p * np.log(p)))),
                pc1_variance=float(p[0]), pc8_variance=float(p[:8].sum()),
                pc32_variance=float(p[:32].sum()),
                rank90=int(np.searchsorted(np.cumsum(p), .9) + 1),
                rank99=int(np.searchsorted(np.cumsum(p), .99) + 1)))
        for ia, ib in PAIRS:
            a, b = NAMES[ia], NAMES[ib]
            x, sx, vx = decomposed[a]
            y, sy, vy = decomposed[b]
            full = linear_cka(x, y)
            old = next(r for r in source_metrics if int(r['epoch']) == epoch and r['mode'] == mode
                       and {r['encoder_a'], r['encoder_b']} == {a, b})
            assert abs(full - float(old['linear_cka'])) < 1e-9
            # Compute the small cross-covariance only once per comparison.
            cross = vx.T @ (x.T @ y) @ vy
            for rank in RANKS:
                actual = min(rank, len(sx), len(sy))
                c = cross[:actual, :actual]
                weighted = np.sum(c**2) / np.sqrt(np.sum(sx[:actual]**2) * np.sum(sy[:actual]**2))
                equal = np.sum(c**2 / (sx[:actual, None] * sy[None, :actual])) / actual
                assert 0 <= weighted <= 1 + 1e-8 and 0 <= equal <= 1 + 1e-8
                comparisons.append(dict(epoch=epoch, mode=mode, encoder_a=a, encoder_b=b,
                    requested_rank=rank, actual_rank=actual, full_cka=full,
                    truncated_cka=float(weighted), equal_weight_subspace_overlap=float(equal),
                    variance_a=float(sx[:actual].sum()/sx.sum()),
                    variance_b=float(sy[:actual].sum()/sy.sum())))
            if epoch in (5, 30):
                for session in np.unique(sessions):
                    mask = sessions == session
                    per_session.append(dict(epoch=epoch, mode=mode, encoder_a=a, encoder_b=b,
                        session=session, neurons=int(mask.sum()), linear_cka=linear_cka(x[mask], y[mask])))
    folder = Path(destination) / f'epoch_{epoch}'
    folder.mkdir()
    write_json(folder / 'provenance.json', consumed)
    write_csv(folder / 'spectra.csv', spectral)
    write_csv(folder / 'subspaces.csv', comparisons)
    if per_session:
        write_csv(folder / 'per_session_cka.csv', per_session)
    print(f'E{epoch}: spectrum and subspace diagnostics complete', flush=True)
    return spectral, comparisons, per_session


def local_diagnostics(source, cohort):
    sessions = np.array([r['session'] for r in cohort])
    animals = np.array([r['animal'] for r in cohort])
    assert len(set(sessions)) == len(set(animals)) == 57
    for session in np.unique(sessions):
        assert len(set(animals[sessions == session])) == 1
    local, temporal, summaries = [], [], []
    for mode in MODES:
        snapshots = {}
        for epoch in EPOCHS:
            with np.load(source / f'epoch_{epoch}' / f'{mode}_measurements.npz') as data:
                queries = data['queries'].copy()
                ns = [data[f'model_{i}_neighbors'].copy() for i in range(3)]
                if snapshots:
                    assert np.array_equal(queries, next(iter(snapshots.values()))[0])
                snapshots[epoch] = (queries, ns)
                qs = sessions[queries]
                for ia, ib in PAIRS:
                    for k in (10, 50):
                        overlaps = data[f'pair_{min(ia,ib)}_{max(ia,ib)}_overlap{k}']
                        cross = np.array([sum(sessions[n] != sessions[q] for n in set(a[:k]) & set(b[:k]))/k
                                          for q, a, b in zip(queries, ns[ia], ns[ib])])
                        recomputed = np.array([len(set(a[:k]) & set(b[:k]))/k for a,b in zip(ns[ia], ns[ib])])
                        assert np.allclose(overlaps, recomputed)
                        for session in np.unique(qs):
                            mask = qs == session
                            local.append(dict(epoch=epoch, mode=mode, encoder_a=NAMES[ia], encoder_b=NAMES[ib],
                                k=k, session=session, queries=int(mask.sum()), overlap=float(overlaps[mask].mean()),
                                cross_session_shared_per_k=float(cross[mask].mean())))
        for i, name in enumerate(NAMES):
            q5, ns5 = snapshots[5]
            q30, ns30 = snapshots[30]
            for k in (10, 50):
                values = np.array([len(set(a[:k]) & set(b[:k]))/k for a,b in zip(ns5[i],ns30[i])])
                temporal.append(dict(mode=mode, encoder=name, k=k, epoch5_to_epoch30_neighbor_retention=float(values.mean())))
    for mode in MODES:
        for ia, ib in PAIRS:
            for k in (10, 50):
                selected = [r for r in local if r['mode'] == mode and r['encoder_a'] == NAMES[ia]
                            and r['encoder_b'] == NAMES[ib] and r['k'] == k]
                before = sorted((r for r in selected if r['epoch']==5), key=lambda r:r['session'])
                after = sorted((r for r in selected if r['epoch']==30), key=lambda r:r['session'])
                assert [r['session'] for r in before] == [r['session'] for r in after]
                for metric in ('overlap', 'cross_session_shared_per_k'):
                    summaries.append(dict(mode=mode, encoder_a=NAMES[ia], encoder_b=NAMES[ib], k=k,
                        metric=metric, **paired_summary([r[metric] for r in before], [r[metric] for r in after])))
    return local, temporal, summaries


def render(folder, source_metrics, subspaces, local):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False,
                         'pdf.fonttype':42, 'svg.fonttype':'none'})
    for mode in MODES:
        fig, axes = plt.subplots(3,3,figsize=(12,10),sharex=True)
        for col,(ia,ib) in enumerate(PAIRS):
            a,b=NAMES[ia],NAMES[ib]
            match=lambda r: r['mode']==mode and {r['encoder_a'],r['encoder_b']}=={a,b}
            rows=sorted([r for r in source_metrics if match(r)],key=lambda r:int(r['epoch']))
            axes[0,col].plot(EPOCHS,[float(r['linear_cka']) for r in rows],'-o',color='#2459A6',label='Linear CKA')
            axes[0,col].plot(EPOCHS,[float(r['cosine_rsa_spearman']) for r in rows],'--s',color='#9467BD',label='Cosine RSA (Spearman)')
            for k,color in ((10,'#E69F00'),(50,'#11867C')):
                vals=[np.mean([r['overlap'] for r in local if match(r) and r['epoch']==e and r['k']==k])*100 for e in EPOCHS]
                axes[1,col].plot(EPOCHS,vals,'-o',color=color,label=f'Top {k} neighbors')
            for rank,color in ((16,'#E69F00'),(64,'#11867C'),(128,'#2459A6')):
                rows=sorted([r for r in subspaces if match(r) and r['requested_rank']==rank],key=lambda r:r['epoch'])
                axes[2,col].plot(EPOCHS,[r['equal_weight_subspace_overlap'] for r in rows],'-o',color=color,label=f'{rank} PCA directions')
            axes[0,col].set_title(f"{a.split(' 10')[0]} vs {b.replace(' 42M','').split(' 10')[0]}",fontweight='bold')
            for row in (0,2): axes[row,col].set_ylim(0,1)
            axes[1,col].set_ylim(0,60)
            for ax in axes[:,col]:
                ax.grid(axis='y',alpha=.2)
                ax.set_xticks(EPOCHS)
            axes[2,col].set_xlabel('Pretraining epoch')
        axes[0,0].set_ylabel('Global similarity')
        axes[1,0].set_ylabel('Shared neighbors (%)\nEqual weight per recording')
        axes[2,0].set_ylabel('Equal-weight subspace overlap')
        for row in range(3): axes[row,0].legend(fontsize=8,loc='lower left',frameon=False)
        title='Original embeddings' if mode=='raw' else 'Session means and linear log-rate effects removed'
        fig.suptitle('Global divergence and local agreement on VC\n'+title,fontsize=15)
        fig.text(.06,.012,'39,376 neurons; 57 recordings. Subspace overlap equalizes PCA variances at matched rank.\n'
                 'Descriptive comparisons of fixed encoders; joint is larger and saw VC in pretraining.',fontsize=9,color='#555555')
        fig.tight_layout(rect=(0,.055,1,.94))
        for ext in ('png','pdf','svg'): fig.savefig(folder/f'global_local_{mode}.{ext}',dpi=180)
        plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store',type=Path,required=True)
    parser.add_argument('--source',required=True)
    parser.add_argument('--collections',type=Path,required=True)
    parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    assert os.environ.get('SLURM_JOB_ID') and os.environ.get('SLURM_STEP_ID')
    assert 1<=args.workers<=int(os.environ['SLURM_CPUS_PER_TASK'])
    started=time.monotonic()
    args.work.mkdir(parents=True,exist_ok=True)
    store=ArtifactStore(args.store)
    source=store.path('analyses',args.source)
    manifest=store.read('analyses',args.source,verify=True)
    reference=manifest['recipe']['reference']
    source_metrics=list(csv.DictReader((source/'metrics.csv').open()))
    cohort=list(csv.DictReader((source/'cohort.csv').open()))
    entries=json.loads(args.collections.read_text())
    for e in entries:
        prefix,_=e['label'].rsplit('-E',1)
        e['variant'],e['dimension']=VARIANTS[prefix]
    assert len(entries)==18 and {(e['variant'],e['epoch']) for e in entries}=={(n,e) for n in NAMES for e in EPOCHS}
    recipe=dict(operation='vc_global_local_diagnostics_v1',source=args.source,models=entries,
        runner_sha256=file_digest(__file__),ranks=RANKS,modes=MODES,
        helper_sha256=file_digest(Path(__file__).with_name('compare_vc_embedding_similarity.py')),
        subspace='Sum of squared cosines of principal angles / rank; PCA scores individually whitened, equal rank per pair; descriptive full-cohort fits',
        bootstrap='10000 paired resamples of equal-weight recording means; 57 recordings correspond to 57 animals; seed 42; fixed encoders and candidate neighbor pool',
        endpoint_comparison='Epoch 30 minus epoch 5; intermediate epochs descriptive, no fitted trend test')
    with store.build('analyses',recipe,'VC global and local geometry diagnostics',
                     [dict(kind='analyses',id=args.source)]) as (stage,aid):
        if stage is not None:
            shutil.copyfile(__file__,stage/'runner.py')
            local,temporal,summaries=local_diagnostics(source,cohort)
            write_csv(stage/'local_by_session.csv',local)
            write_csv(stage/'within_encoder_neighbor_retention.csv',temporal)
            spectra,subspaces,per_session=[],[],[]
            tasks=[(str(store.root),e,[r for r in entries if r['epoch']==e],reference,str(stage),source_metrics) for e in EPOCHS]
            with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn')) as pool:
                for future in as_completed([pool.submit(epoch_task,t) for t in tasks]):
                    s,c,p=future.result()
                    spectra.extend(s);subspaces.extend(c);per_session.extend(p)
            for mode in MODES:
                for ia,ib in PAIRS:
                    selected=[r for r in per_session if r['mode']==mode and r['encoder_a']==NAMES[ia] and r['encoder_b']==NAMES[ib]]
                    before=sorted([r for r in selected if r['epoch']==5],key=lambda r:r['session'])
                    after=sorted([r for r in selected if r['epoch']==30],key=lambda r:r['session'])
                    assert [r['session'] for r in before]==[r['session'] for r in after]
                    summaries.append(dict(mode=mode,encoder_a=NAMES[ia],encoder_b=NAMES[ib],k=0,
                        metric='within_recording_cka',**paired_summary([r['linear_cka'] for r in before],[r['linear_cka'] for r in after])))
            for filename,rows in [('spectra.csv',spectra),('subspaces.csv',subspaces),('per_session_cka.csv',per_session),('paired_changes.csv',summaries)]:
                write_csv(stage/filename,rows)
            render(stage,source_metrics,subspaces,local)
            write_json(stage/'index.json',dict(neurons=len(cohort),recordings=57,source=args.source,
                spectra=len(spectra),subspaces=len(subspaces),per_session_cka=len(per_session),
                caveats=['Whitening changes the similarity question and can amplify weak/noisy directions.',
                    'Matched PCA ranks do not match encoder capacity or training exposure.',
                    'Bootstrap intervals condition on trained encoders and the fixed neighbor pool; not training-seed uncertainty.',
                    'Cross-session shared neighbors use the original top-k lists, not a new cross-session-only search.',
                    'Per-recording CKA differs from pooled CKA; both are retained.',
                    'No biological label interpretation or residual decoding is attempted.']))
    result=dict(state='completed',analysis_id=aid,path=str(store.path('analyses',aid)),elapsed_seconds=time.monotonic()-started)
    write_json(args.work/'completed.json',result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
