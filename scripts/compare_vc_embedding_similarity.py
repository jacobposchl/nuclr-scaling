"""Compare matched VC representation geometry across three encoders and six epochs."""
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
from scipy.stats import spearmanr

from scripts.compare_e10_visual_regions import read_dataset
from src.artifacts.store import ArtifactStore, digest, file_digest, implementation_stamp, write_json

DATASET = 'allen_visual_coding'
VARIANTS = {'NuCLR-VB-pretrain88-10M': ('VB-only 10.5M', 256),
            'NuCLR-IBL-pretrain391-10M': ('IBL-only 10.5M', 256),
            'NuCLR-joint-pretrain537-42M': ('Joint 42M', 512)}
NAMES = [v[0] for v in VARIANTS.values()]
EPOCHS = (5, 10, 15, 20, 25, 30)
MODES = ('raw', 'within_session', 'session_rate_residual')
MODE_NAMES = ('Original embeddings', 'Session means removed', 'Session means + log-rate removed')


def write_csv(path, rows):
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def linear_cka(x, y):
    """Feature-space linear CKA, with centering over matched observations."""
    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or len(x) < 3:
        raise ValueError('Expected at least three matched observations')
    x = np.asarray(x, dtype=np.float64) - np.mean(x, axis=0, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64) - np.mean(y, axis=0, dtype=np.float64)
    denominator = np.linalg.norm(x.T @ x) * np.linalg.norm(y.T @ y)
    return centered_cka(x, y, denominator)


def centered_cka(x, y, denominator):
    """Reuse self-covariance norms, which neuron-identity permutations preserve."""
    if not np.isfinite(denominator) or denominator <= 0:
        raise ValueError('Degenerate representation')
    value = float(np.sum((x.T @ y)**2) / denominator)
    if not -1e-10 <= value <= 1+1e-10:
        raise ValueError('Invalid CKA value')
    return float(np.clip(value, 0, 1))


def remove_effects(x, sessions, rates, mode):
    """Descriptive residualization on the common VC cohort; no predictive fitting."""
    x = np.asarray(x, dtype=np.float64).copy()
    if mode == 'raw':
        return x
    if mode not in MODES:
        raise ValueError('Unknown representation mode')
    rate = np.log1p(np.asarray(rates, dtype=np.float64)).copy()
    for session in np.unique(sessions):
        selected = sessions == session
        x[selected] -= x[selected].mean(axis=0)
        rate[selected] -= rate[selected].mean()
    if mode == 'session_rate_residual':
        denominator = rate @ rate
        if denominator > 0:
            x -= np.outer(rate, (rate @ x) / denominator)
    return x


def normalized(x):
    norms = np.linalg.norm(x, axis=1)
    if not np.isfinite(x).all() or np.any(norms <= 1e-14):
        raise ValueError('Invalid or zero-norm vectors prevent cosine comparisons')
    return x / norms[:, None]


def paired_cosines(unit_x, left, right):
    values = np.empty(len(left))
    for start in range(0, len(left), 4096):
        sl = slice(start, start+4096)
        values[sl] = np.einsum('ij,ij->i', unit_x[left[sl]], unit_x[right[sl]])
    return values


def nearest_neighbors(unit_x, queries, k=50):
    """Exact cosine search against the full cohort, excluding each query itself."""
    if not 1 <= k < len(unit_x) or len(np.unique(queries)) != len(queries):
        raise ValueError('Invalid neighborhood size or duplicate queries')
    neighbors = np.empty((len(queries), k), dtype=int)
    for start in range(0, len(queries), 64):
        selected = queries[start:start+64]
        scores = unit_x[selected] @ unit_x.T
        scores[np.arange(len(selected)), selected] = -np.inf
        indices = np.argpartition(-scores, k-1, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(scores, indices, axis=1), axis=1, kind='stable')
        neighbors[start:start+len(selected)] = np.take_along_axis(indices, order, axis=1)
    return neighbors


def neighbor_overlap(left, right, k):
    if left.shape != right.shape or not 1 <= k <= left.shape[1]:
        raise ValueError('Incompatible neighbor arrays')
    return np.array([len(set(a[:k]) & set(b[:k])) / k for a, b in zip(left, right)])


def active_indices(rows):
    rates = np.array([r['firing_rate_hz'] for r in rows])
    if not np.isfinite(rates).all() or np.any(rates < 0):
        raise ValueError('Invalid firing rates')
    return np.flatnonzero(rates > 0)


def read_vc(store, entry, embeddings=True, active_only=True):
    manifest = store.read('collections', entry['collection_id'], verify=False)
    folder = store.path('collections', entry['collection_id'])
    if embeddings:
        index = json.loads((folder / 'index.json').read_text())
        for session in index['sessions']:
            if session['dataset_id'] == DATASET:
                relative = session['shard'] + '/embeddings.h5'
                if file_digest(folder / relative) != manifest['files'][relative]:
                    raise ValueError('Embedding checksum mismatch')
    rows, values, pooling, consumed = read_dataset(store, dict(entry, recipe=manifest['recipe']), DATASET, with_embeddings=embeddings)
    if active_only:
        selected = active_indices(rows)
        rows = [rows[i] for i in selected]
        values = values[selected] if values is not None else None
    return rows, values, pooling, consumed


def compare_epoch(task):
    root, epoch, entries, reference, sample_path, destination, work = task
    store = ArtifactStore(root)
    folder = Path(destination) / f'epoch_{epoch}'
    folder.mkdir()
    arrays, payloads = {}, {}
    rows = None
    for entry in entries:
        rows, x, pooling, consumed = read_vc(store, entry)
        if dict(rows=digest(rows), pooling=digest(pooling)) != reference or x.shape[1] != entry['dimension']:
            raise ValueError('Checkpoints differ in neuron identity, metadata, pooling, or expected dimension')
        arrays[entry['variant']] = x
        payloads[entry['variant']] = dict(collection_id=entry['collection_id'], consumed_payloads=consumed)
    sessions = np.array([r['session_uid'] for r in rows])
    rates = np.array([r['firing_rate_hz'] for r in rows])
    with np.load(sample_path, allow_pickle=False) as sample:
        left, right, queries = [sample[key].copy() for key in ('pair_left', 'pair_right', 'queries')]
        global_shuffle, session_shuffle = [sample[key].copy() for key in ('global_shuffle','session_shuffle')]
    metrics = []
    for mode in MODES:
        transformed = {name:remove_effects(x, sessions, rates, mode) for name,x in arrays.items()}
        centered = {name:x-x.mean(axis=0) for name,x in transformed.items()}
        norms = {name:np.linalg.norm(x.T@x) for name,x in centered.items()}
        pair_values, neighbors = {}, {}
        for name in NAMES:
            unit_x = normalized(transformed[name])
            pair_values[name] = paired_cosines(unit_x, left, right)
            neighbors[name] = nearest_neighbors(unit_x, queries, 50)
        saved = dict(queries=queries)
        for number, name in enumerate(NAMES):
            saved[f'model_{number}_pair_cosines'] = pair_values[name]
            saved[f'model_{number}_neighbors'] = neighbors[name]
        for a,b in combinations(NAMES, 2):
            overlaps = {k:neighbor_overlap(neighbors[a], neighbors[b], k) for k in (10,50)}
            record = dict(epoch=epoch, mode=mode, encoder_a=a, encoder_b=b, neurons=len(rows),
                sessions=len(set(sessions)), linear_cka=centered_cka(centered[a], centered[b], norms[a]*norms[b]),
                global_shuffle_cka=centered_cka(centered[a], centered[b][global_shuffle], norms[a]*norms[b]),
                within_session_shuffle_cka=centered_cka(centered[a], centered[b][session_shuffle], norms[a]*norms[b]),
                cosine_rsa_pearson=float(np.corrcoef(pair_values[a], pair_values[b])[0,1]),
                cosine_rsa_spearman=float(spearmanr(pair_values[a], pair_values[b]).statistic),
                knn10_overlap=float(overlaps[10].mean()), knn50_overlap=float(overlaps[50].mean()),
                knn10_chance=10/(len(rows)-1), knn50_chance=50/(len(rows)-1),
                sampled_pairs=len(left), neighbor_queries=len(queries))
            if any(not np.isfinite(v) for v in record.values() if isinstance(v,float)):
                raise ValueError('Nonfinite similarity')
            metrics.append(record)
            key = f'pair_{NAMES.index(a)}_{NAMES.index(b)}'
            saved[key+'_overlap10'], saved[key+'_overlap50'] = overlaps[10], overlaps[50]
        np.savez_compressed(folder / f'{mode}_measurements.npz', model_names=np.array(NAMES), **saved)
        write_json(Path(work) / f'epoch_{epoch}.json', dict(state='running', completed_modes=list(MODES[:MODES.index(mode)+1])))
        print(f'E{epoch} COMPLETE {mode}', flush=True)
    write_csv(folder / 'metrics.csv', metrics)
    write_json(folder / 'provenance.json', payloads)
    write_json(Path(work) / f'epoch_{epoch}.json', dict(state='completed', comparisons=len(metrics)))
    return metrics


def render(folder, metrics):
    import matplotlib.pyplot as plt
    pairs = list(combinations(NAMES, 2))
    colors = ('#2678b2', '#dd8b23', '#8659a5')
    measures = [('linear_cka','Linear CKA'), ('cosine_rsa_spearman','Cosine geometry: Spearman correlation'),
                ('knn50_overlap','Shared 50 nearest neighbors')]
    fig, axes = plt.subplots(3, 3, figsize=(15, 12), sharex=True)
    for i,(mode, title) in enumerate(zip(MODES, MODE_NAMES)):
        for j,(metric, metric_title) in enumerate(measures):
            ax = axes[i,j]
            for pair, color in zip(pairs, colors):
                selected = sorted([r for r in metrics if r['mode']==mode and (r['encoder_a'],r['encoder_b'])==pair], key=lambda r:r['epoch'])
                ax.plot(EPOCHS, [r[metric] for r in selected], '-o', color=color, label=' / '.join(pair))
                if metric == 'linear_cka':
                    ax.plot(EPOCHS, [r['within_session_shuffle_cka'] for r in selected], ':', color=color, alpha=.55)
            ax.set(title=metric_title if i==0 else '', ylim=(0,1.02), xticks=EPOCHS,
                   xlabel='Pretraining epoch' if i==2 else '', ylabel=title if j==0 else '')
            ax.grid(alpha=.2)
            ax.spines[['top','right']].set_visible(False)
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5,.95), ncol=3, frameon=False)
    fig.suptitle('How similarly do three NuCLR encoders represent the same VC neurons?', fontsize=17, y=.995)
    fig.text(.5,.012, 'CKA uses all matched neurons. Cosine geometry: 200,000 sampled neuron pairs. Neighbors: 1,024 queries against the full cohort.\n'
             'Dotted CKA lines: one shuffle of neuron identities within each session. Measures describe these fixed embeddings; no uncertainty intervals.',
             ha='center', fontsize=10)
    fig.tight_layout(rect=(0,.065,1,.91))
    for extension in ('png','pdf','svg'):
        fig.savefig(folder / f'vc_similarity_epochs.{extension}', dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1,3,figsize=(13,4.8))
    for ax,(metric,title) in zip(axes,measures):
        matrix = np.eye(3)
        for row in metrics:
            if row['epoch']==30 and row['mode']=='raw':
                i,j=NAMES.index(row['encoder_a']),NAMES.index(row['encoder_b'])
                matrix[i,j]=matrix[j,i]=row[metric]
        im=ax.imshow(matrix,vmin=0,vmax=1,cmap='Blues')
        for i in range(3):
            for j in range(3):
                ax.text(j,i,f'{matrix[i,j]:.3f}',ha='center',va='center',color='white' if matrix[i,j]>.6 else '#222222')
        ax.set(title=title,xticks=range(3),yticks=range(3),xticklabels=['VB-only','IBL-only','Joint'],yticklabels=['VB-only','IBL-only','Joint'])
    fig.suptitle('VC embedding similarity at epoch 30 · original embeddings',fontsize=15)
    fig.tight_layout(rect=(0,.04,1,.92))
    for extension in ('png','pdf','svg'):
        fig.savefig(folder / f'vc_similarity_e30.{extension}',dpi=180)
    plt.close(fig)


def run(args):
    started = time.monotonic()
    store = ArtifactStore(args.store)
    entries = json.loads(args.collections.read_text())
    keys=[]
    for entry in entries:
        prefix,epoch=entry['label'].rsplit('-E',1)
        if prefix not in VARIANTS or int(epoch)!=entry['epoch']:
            raise ValueError('Unexpected checkpoint')
        entry['variant'],entry['dimension']=VARIANTS[prefix]
        keys.append((prefix,entry['epoch']))
    if len(keys)!=18 or set(keys)!={(v,e) for v in VARIANTS for e in EPOCHS}:
        raise ValueError('Expected the eighteen fresh checkpoints')
    all_rows,_,pooling,_=read_vc(store,entries[0],embeddings=False,active_only=False)
    selected=active_indices(all_rows)
    rows=[all_rows[i] for i in selected]
    excluded=[r for r in all_rows if r['firing_rate_hz']==0]
    if len(rows)<=50 or any(r['dataset_id']!=DATASET for r in rows):
        raise ValueError('Invalid VC cohort')
    reference=dict(rows=digest(rows),pooling=digest(pooling))
    sessions=np.array([r['session_uid'] for r in rows])
    rng=np.random.default_rng(42)
    left=rng.integers(len(rows),size=200000)
    right=rng.integers(len(rows)-1,size=len(left))
    right += right>=left
    queries=np.sort(rng.choice(len(rows),size=min(1024,len(rows)),replace=False))
    global_shuffle=rng.permutation(len(rows))
    session_shuffle=np.arange(len(rows))
    for session in np.unique(sessions):
        selected=np.flatnonzero(sessions==session)
        session_shuffle[selected]=rng.permutation(selected)
    sample_path=args.work / 'sampling.npz'
    np.savez_compressed(sample_path,pair_left=left,pair_right=right,queries=queries,
                        global_shuffle=global_shuffle,session_shuffle=session_shuffle)
    recipe=dict(operation='vc_three_encoder_geometry_similarity_v1',models=entries,reference=reference,
        dataset=DATASET,selection='Matched positive-rate VC units; full-recording mean embeddings; zero-spike units excluded identically from every metric and checkpoint',
        cka='Centered linear feature-space CKA; all neurons; no PCA or alignment fit',
        method_reference='https://proceedings.mlr.press/v97/kornblith19a.html',
        rsa='Pearson and Spearman correlations between raw cosine similarities of 200000 matched random distinct-neuron pairs, sampled with replacement',
        neighbors='Exact cosine nearest neighbors, exclude self; fixed 1024 uniformly sampled queries against all neurons; shared-neighbor fraction at k=10 and 50',
        modes=list(MODES),residualization='Subtract session means; additionally remove one global linear log1p(firing_rate_hz) effect after session centering; descriptive fit on all VC neurons',
        controls='One global and one within-session neuron-identity permutation; fixed across epochs; descriptive controls, not p-values',
        sampling_sha256=file_digest(sample_path),seed=42,runner_sha256=file_digest(__file__),
        reader_sha256=file_digest(Path(__file__).with_name('compare_e10_visual_regions.py')),implementation=implementation_stamp())
    status=dict(state='running',completed_epochs=0,total_epochs=6,neurons=len(rows),sessions=len(set(sessions)))
    write_json(args.work / 'status.json',status)
    with store.build('analyses',recipe,'VC representation similarity across VB-only, IBL-only and joint encoders',
                     [dict(kind='collections',id=e['collection_id']) for e in entries]) as (stage,aid):
        if stage is not None:
            shutil.copyfile(__file__,stage/'runner.py')
            shutil.copyfile(sample_path,stage/'sampling.npz')
            write_json(stage/'coverage.json',dict(source_neurons=len(all_rows),included_neurons=len(rows),
                source_sessions=len({r['session_uid'] for r in all_rows}),included_sessions=len({r['session_uid'] for r in rows}),
                excluded_zero_rate_neurons=len(excluded),excluded_units=excluded))
            write_csv(stage/'cohort.csv',[dict(unit_uid=r['unit_uid'],session=r['session_uid'],animal=r['subject_uid'],
                brain_region=r['brain_region'],firing_rate_hz=r['firing_rate_hz']) for r in rows])
            records=[]
            tasks=[(str(store.root),e,[r for r in entries if r['epoch']==e],reference,str(sample_path),str(stage),str(args.work)) for e in EPOCHS]
            with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn')) as pool:
                futures=[pool.submit(compare_epoch,t) for t in tasks]
                for future in as_completed(futures):
                    records.extend(future.result())
                    status['completed_epochs']+=1
                    status['elapsed_seconds']=time.monotonic()-started
                    write_json(args.work/'status.json',status)
            records.sort(key=lambda r:(r['mode'],r['epoch'],r['encoder_a'],r['encoder_b']))
            write_csv(stage/'metrics.csv',records)
            render(stage,records)
            write_json(stage/'index.json',dict(neurons=len(rows),sessions=len(set(sessions)),animals=len({r['subject_uid'] for r in rows}),
                comparisons=len(records),metrics='metrics.csv',
                plots=[f'vc_similarity_{name}.{ext}' for name in ('epochs','e30') for ext in ('png','pdf','svg')],
                caveats=['Zero-spike units are excluded identically across all metrics/checkpoints; coverage.json records every exclusion.',
                    'VC was seen by the joint encoder during pretraining but was unseen by the VB-only and IBL-only encoders.',
                    'Joint encoder has 42M parameters/512 dimensions; single-dataset encoders have 10.5M/256.',
                    'CKA is a variance-weighted geometry measure, not coordinate equality or prediction agreement.',
                    'All metrics weight neurons equally; large sessions contribute more. Only paired-cosine RSA and neighborhood queries are sampled.',
                    'No confidence intervals or population inference; shuffled controls use one fixed permutation each.']))
    result=dict(state='completed',analysis_id=aid,path=str(store.path('analyses',aid)),
        elapsed_seconds=time.monotonic()-started,completed_epochs=6,comparisons=54,neurons=len(rows))
    write_json(args.work/'status.json',result)
    write_json(args.work/'completed.json',result)
    print(json.dumps(result),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store',type=Path,required=True)
    parser.add_argument('--collections',type=Path,required=True)
    parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        parser.error('Run in the explicitly authorized existing CPU allocation')
    if not 1<=args.workers<=int(os.environ.get('SLURM_CPUS_PER_TASK','1')):
        parser.error('Worker count exceeds allocation')
    args.work.mkdir(parents=True,exist_ok=True)
    try:
        run(args)
    except Exception as error:
        write_json(args.work/'status.json',dict(state='failed',error=f'{type(error).__name__}: {error}'))
        raise


if __name__=='__main__':
    main()
