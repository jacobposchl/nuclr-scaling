"""Compare supplied ZEN VB embedding tables to inductive VB-only collections.

Run numerical work inside an explicitly authorized Slurm allocation. Pair rows
by recording/unit ID, never by stored row order. No encoders are trained here.
"""
import argparse
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.artifacts.lifecycle import resolve_path
from scripts.publish_output import publish_output

import h5py
import numpy as np
from scipy.linalg import eigh
from scipy.stats import spearmanr
import torch


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def csv_write(path, records):
    with open(path, 'w') as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def cka(x, y):
    x = x - x.mean(0)
    y = y - y.mean(0)
    return float(np.sum((x.T @ y)**2) / (np.linalg.norm(x.T @ x) * np.linalg.norm(y.T @ y)))


def session_center(x, sessions):
    x = x.copy()
    for sid in np.unique(sessions):
        ix = sessions == sid
        x[ix] -= x[ix].mean(0)
    return x


def fit_map(x, y, alpha=.01):
    """Isotropic ridge, penalty = .01 times mean training feature variance."""
    mx, my = x.mean(0), y.mean(0)
    x, y = x - mx, y - my
    gram = x.T @ x / len(x)
    v, u = eigh(gram)
    scale = np.trace(gram) / len(gram)
    w = u @ ((u.T @ (x.T @ y / len(x))) / (np.maximum(v, 0) + alpha * scale)[:, None])
    return w, my - mx @ w


def load_ours(entry):
    folder = resolve_path(entry['path'])
    manifest = json.loads((folder / 'manifest.json').read_text())
    assert sha(folder / 'index.json') == manifest['files']['index.json']
    index = json.loads((folder / 'index.json').read_text())
    rows, arrays, consumed = [], [], []
    for s in index['sessions']:
        if s['dataset_id'] != 'allen_visual_behavior':
            continue
        shard = folder / s['shard']
        for name in ['units.json', 'windows.json']:
            assert sha(shard / name) == manifest['files'][s['shard'] + '/' + name]
        rr = json.loads((shard / 'units.json').read_text())
        with h5py.File(shard / 'embeddings.h5') as h:
            x = h['unit_mean'][:]
            count = h['observation_count'][:]
        assert x.shape == (len(rr), 256)
        assert np.all(count == s['windows'])
        assert all(r['session_id'] == s['session_id'] and r['split'] == s['split'] for r in rr)
        rows.extend(rr)
        arrays.append(x)
        consumed.append(dict(shard=s['shard'], unit_mean_sha256=hashlib.sha256(x.tobytes()).hexdigest()))
    return rows, np.concatenate(arrays).astype(float), consumed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', required=True)
    ap.add_argument('--expected-job-id', required=True, help='Existing user-authorized allocation')
    args = ap.parse_args()
    if os.environ.get('SLURM_JOB_ID') != args.expected_job_id or not os.environ.get('SLURM_STEP_ID'):
        raise RuntimeError('Run inside the specified existing user-authorized allocation')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'maps').mkdir()
    torch.serialization.add_safe_globals([
        np._core.multiarray._reconstruct, np._core.multiarray.scalar, np.ndarray, np.dtype,
        *[v for v in vars(np.dtypes).values() if isinstance(v, type)]])
    provenance = dict(job_id=os.environ['SLURM_JOB_ID'], script_sha256=sha(__file__),
                      references=[], collections=[], ridge_relative_penalty=.01,
                      caveat='Reference: active block, eval cut before test with 20s guard; ours: full-recording means. Reference encoder pretraining provenance not audited.')
    tables, reference_ids, reference_splits = {}, None, None
    for p in sorted(resolve_path('vinams_embs').glob('*.pt')):
        d = torch.load(p, map_location='cpu', weights_only=True)
        ids = np.concatenate([d['train_uids'], d['eval_uids']]).astype(str)
        splits = np.array(['pretrain']*len(d['train_uids']) + ['eval']*len(d['eval_uids']))
        x = torch.cat([d['train_embs'], d['eval_embs']]).numpy().astype(float)
        assert len(set(ids)) == len(ids) and x.shape == (len(ids), 256)
        if reference_ids is None:
            reference_ids, reference_splits = ids, splits
        else:
            assert np.array_equal(ids, reference_ids) and np.array_equal(splits, reference_splits)
        name = 'Vinam seed ' + p.name.split('_')[1]
        tables[name] = x
        provenance['references'].append(dict(name=name, path=str(p.resolve()), sha256=sha(p), meta=d['meta'],
                                            finite_rows=int(np.isfinite(x).all(1).sum()), zero_rows=int((np.linalg.norm(np.nan_to_num(x),axis=1)==0).sum())))
    entries = json.loads(resolve_path('artifacts/.working/extraction/pretrain-three-variants-all-epochs-20261202/collections.json').read_text())
    entries = sorted([e for e in entries if e['label'].startswith('NuCLR-VB-pretrain88')], key=lambda e:e['epoch'])
    metadata, all_rows = None, None
    for e in entries:
        rows, x, consumed = load_ours(e)
        lookup = {r['session_id'] + '/' + r['unit_id']: i for i, r in enumerate(rows)}
        assert len(lookup) == len(rows)
        missing = set(reference_ids) - lookup.keys()
        if missing:
            raise ValueError(f'Missing {len(missing)} supplied neurons in collection')
        ix = np.array([lookup[u] for u in reference_ids])
        aligned = [rows[i] for i in ix]
        assert np.array_equal([r['split'] for r in aligned], reference_splits)
        if metadata is None:
            metadata, all_rows = aligned, rows
        else:
            assert rows == all_rows and aligned == metadata
        tables[f'Ours E{e["epoch"]}'] = x[ix]
        provenance['collections'].append(dict(epoch=e['epoch'], collection_id=e['collection_id'],
            extra_neurons=len(rows)-len(ix), consumed=consumed))
        print('Loaded', e['label'], x[ix].shape, flush=True)
    valid = np.logical_and.reduce([np.isfinite(x).all(1) & (np.linalg.norm(np.nan_to_num(x),axis=1)>0) for x in tables.values()])
    cohort = [dict(unit_id=str(reference_ids[i]), split=str(reference_splits[i]),
                   animal=metadata[i]['subject_uid'], session=metadata[i]['session_id'],
                   firing_rate_hz=metadata[i]['firing_rate_hz'], included=bool(valid[i])) for i in range(len(valid))]
    csv_write(out / 'cohort.csv', cohort)
    tables = {k:v[valid] for k,v in tables.items()}
    split = reference_splits[valid]
    sessions = np.array([r['session'] for r in cohort])[valid]
    animals = np.array([r['animal'] for r in cohort])[valid]
    train, test = split == 'pretrain', split == 'eval'
    assert not set(animals[train]) & set(animals[test])
    provenance['coverage'] = {s:dict(neurons=int(sum(split==s)), sessions=len(set(sessions[split==s])),
                                  animals=len(set(animals[split==s]))) for s in ['pretrain','eval']}
    provenance['excluded_nonfinite_or_zero'] = int(sum(~valid))
    save_json(out / 'provenance.json', provenance)
    refs = [k for k in tables if k.startswith('Vinam')]
    ours = [k for k in tables if k.startswith('Ours')]
    pairs = list(itertools.combinations(refs, 2)) + [(a,b) for a in ours for b in refs]
    metrics, per_session, map_metrics = [], [], []
    centered = {k:session_center(v, sessions) for k,v in tables.items()}
    rng = np.random.default_rng(42)
    samples = {}
    shuffles = {}
    for s in ['pretrain','eval']:
        mask = split == s
        n = sum(mask)
        left = rng.integers(n,size=50000)
        right = (left + rng.integers(1,n,size=50000)) % n
        samples[s] = left, right
        perm = np.arange(n)
        ss = sessions[mask]
        for session in np.unique(ss):
            ix = np.flatnonzero(ss == session)
            perm[ix] = rng.permutation(ix)
        shuffles[s] = perm
    distance = {}
    for name,x in tables.items():
        for s,(a,b) in samples.items():
            v = x[split==s]
            distance[name,s] = np.sum((v[a]-v[b])**2,axis=1)
    # Basic invariance and control checks on real-data subsets.
    small = tables[refs[0]][test][:500]
    np.testing.assert_allclose(cka(small, 3*small[:,::-1]+2),1,atol=1e-12)
    np.testing.assert_allclose(cka(small,small),1,atol=1e-12)
    for a,b in pairs:
        for s in ['pretrain','eval']:
            m = split == s
            x,y = tables[a][m],tables[b][m]
            xc,yc = centered[a][m],centered[b][m]
            result = dict(left=a,right=b,split=s,neurons=len(x),
                linear_cka=cka(x,y),session_centered_cka=cka(xc,yc),
                squared_distance_spearman=float(spearmanr(distance[a,s],distance[b,s]).statistic),
                within_session_shuffle_cka=cka(x,y[shuffles[s]]),
                centered_shuffle_cka=cka(xc,yc[shuffles[s]]))
            assert all(np.isfinite(result[k]) for k in ['linear_cka','session_centered_cka','squared_distance_spearman'])
            metrics.append(result)
        for session in np.unique(sessions[test]):
            m = sessions == session
            per_session.append(dict(left=a,right=b,session=session,animal=animals[m][0],neurons=int(sum(m)),linear_cka=cka(tables[a][m],tables[b][m])))
        for source,target in [(a,b),(b,a)]:
            w,bias = fit_map(tables[source][train],tables[target][train])
            pred = tables[source][test] @ w + bias
            y = tables[target][test]
            error = np.sum((y-pred)**2)
            total = np.sum((y-y.mean(0))**2)
            trainmean_total = np.sum((y-tables[target][train].mean(0))**2)
            label = source.replace(' ','_') + '_to_' + target.replace(' ','_')
            np.savez(out / 'maps' / (label+'.npz'), w=w,bias=bias)
            map_metrics.append(dict(source=source,target=target,eval_r2=float(1-error/total),
                eval_r2_training_mean_baseline=float(1-error/trainmean_total),relative_alpha=.01))
        csv_write(out / 'similarity.csv', metrics)
        csv_write(out / 'linear_maps.csv', map_metrics)
        print(a,'vs',b, 'eval CKA',round(metrics[-1]['linear_cka'],4),
              'within',round(metrics[-1]['session_centered_cka'],4),flush=True)
    csv_write(out / 'eval_session_similarity.csv', per_session)
    render(out,metrics,refs)
    save_json(out / 'completed.json',dict(state='completed', pairs=len(pairs),epochs=[e['epoch'] for e in entries],
                                        coverage=provenance['coverage'],checks=['Exact neuron ID alignment','Identical cohorts across epochs/seeds','Disjoint pretrain/eval animals','Finite nonzero common cohort','CKA rotation/scale/translation invariance']))
    publish_output(out, 'compare_vinam_vb_embeddings',
                   inputs=[entry['path'] for entry in provenance['references']],
                   parents=[dict(kind='collections', id=entry['collection_id']) for entry in entries])


def render(out, records, refs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':11,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig, axes = plt.subplots(1,2,figsize=(11.5,4.8),sharey=True)
    for ax,key,title in zip(axes,['linear_cka','session_centered_cka'],['Original embedding clouds','After removing session means']):
        baseline = [r[key] for r in records if r['split']=='eval' and r['left'].startswith('Vinam')]
        ax.axhspan(min(baseline),max(baseline),color='#777777',alpha=.17,label='Vinam seed-pair range')
        ax.axhline(np.mean(baseline),color='#777777',ls='--',lw=1)
        for ref,color in zip(refs,['#2468ad','#dc8b20','#8655aa']):
            rr = [r for r in records if r['split']=='eval' and r['left'].startswith('Ours') and r['right']==ref]
            ax.plot([int(r['left'].split('E')[1]) for r in rr],[r[key] for r in rr],marker='o',lw=2,color=color,label=ref)
        ax.set(title=title,xlabel='Our VB-only pretraining epoch',xticks=[5,10,15,20,25,30],ylim=(0,1.03))
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',alpha=.18)
    axes[0].set_ylabel('Linear CKA similarity')
    axes[1].legend(frameon=False,fontsize=9,loc='lower left')
    fig.suptitle('VB-only inductive vs supplied ZEN embeddings · held-out VB neurons',fontsize=14)
    fig.text(.5,.025,'Same matched neurons in every comparison. Gray band: three reference seed pairs, not a confidence interval.\nExtraction differs: reference active/pre-test activity; ours full-recording averages.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.12,1,.94))
    for ext in ['png','pdf','svg']:
        fig.savefig(out/f'vb_embedding_similarity.{ext}',dpi=190,facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    main()
