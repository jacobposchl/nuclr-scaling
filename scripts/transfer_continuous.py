"""Compare single and pooled source probes on a saved E41 coupling cohort."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.coupling_baselines import mouse_moments

PLAN = {'VC': ('VC', 'VB', 'IBL', 'VB+IBL'),
        'VB': ('VB', 'VC', 'IBL', 'VC+IBL'),
        'IBL': ('IBL', 'VC', 'VB', 'VC+VB')}
SOURCES = tuple(PLAN) + tuple(p[-1] for p in PLAN.values())
DRAWS, SEED = 10000, 20261221


def cohort(data, archive, split):
    """Recover the exact frozen readout rows, order and labels, including the QC exclusions."""
    ids = archive['unit_uid']
    idx = np.flatnonzero(np.isin(data['unit_uid'], ids))
    if len(np.unique(ids)) != len(ids) or set(data['split'][idx]) != {split}:
        raise ValueError('Repeated units or split mismatch')
    for name in ('unit_uid', 'subject_uid', 'probe_uid', 'session_uid', 'dataset',
                 'split', 'brain_region', 'firing_rate_hz', 'target'):
        np.testing.assert_array_equal(data[name][idx], archive[name])
    return {k: v[idx] for k, v in data.items()}


def fit(train, test, label):
    """A pooled fit uses every eligible neuron once, and a single source-only scaler."""
    if (set(train['split']) != {'pretrain'} or set(test['split']) != {'eval'} or
            set(train['subject_uid']) & set(test['subject_uid'])):
        raise ValueError('Training and test mice must be disjoint')
    if set(train['dataset']) != set(PLAN) or set(test['dataset']) != set(PLAN):
        raise ValueError('Missing domain')
    if not np.isfinite(train[label]).all() or not np.isfinite(test[label]).all():
        raise ValueError('Invalid target')
    query = test['x'].astype(float)
    heads, predictions = {}, []
    for source in SOURCES:
        mask = np.isin(train['dataset'], source.split('+'))
        x, y = train['x'][mask].astype(float), train[label][mask].astype(float)
        mean, scale = x.mean(axis=0), x.std(axis=0)
        scale[scale == 0] = 1.
        z = (x - mean) / scale
        intercept = y.mean()
        coef, _, rank, _ = np.linalg.lstsq(z, y - intercept, rcond=None)
        pred = ((query - mean) / scale) @ coef + intercept
        heads.update({source + '_' + k: v for k, v in dict(
            mean=mean, scale=scale, coef=coef, intercept=intercept,
            n=len(y), mice=len(np.unique(train['subject_uid'][mask])), rank=rank).items()})
        predictions.append(pred)
    return np.column_stack(predictions), heads


def summarize(test, label, prediction, draws=DRAWS):
    """Mean of within-mouse correlations, bootstrap mice in pairs across readouts."""
    rng = np.random.default_rng(SEED)
    per_mouse, results = [], []
    for target, plan in PLAN.items():
        mask = test['dataset'] == target
        columns = [SOURCES.index(s) for s in plan]
        mice = np.unique(test['subject_uid'][mask])
        scores, shuffled, errors, biases = [], [], [], []
        for mouse in mice:
            selected = mask & (test['subject_uid'] == mouse)
            y = test[label][selected]
            pred = prediction[selected][:, columns]
            # A permutation may never cross a session or a recording probe.
            _, group = np.unique(np.column_stack((test['session_uid'][selected],
                                                  test['probe_uid'][selected])),
                                 axis=0, return_inverse=True)
            rho, _, null, _ = mouse_moments(np.column_stack((y, pred)), group.ravel())
            error = pred - y[:, None]
            mae = np.abs(error).mean(axis=0)
            bias = error.mean(axis=0)
            scores.append(rho)
            shuffled.append(null)
            errors.append(mae)
            biases.append(bias)
            for j, source in enumerate(plan):
                per_mouse.append(dict(target=target, source=source, animal=mouse, n=len(y),
                                      rho=rho[j], shuffled=null[j], mae=mae[j], bias=bias[j]))
        scores = np.array(scores)
        order = rng.integers(len(mice), size=(draws, len(mice)))
        boot = scores[order].mean(axis=1)
        for j, source in enumerate(plan):
            lo, hi = np.quantile(boot[:, j], [.025, .975])
            dl, dh = np.quantile(boot[:, j] - boot[:, 0], [.025, .975])
            results.append(dict(target=target, source=source, mice=len(mice), units=int(mask.sum()),
                                rho=scores[:, j].mean(), low=lo, high=hi,
                                shuffled=np.mean(shuffled, axis=0)[j],
                                delta=np.mean(scores[:, j]-scores[:, 0]), delta_low=dl, delta_high=dh,
                                mae=np.mean(errors, axis=0)[j], bias=np.mean(biases, axis=0)[j]))
    return per_mouse, results


def main():
    from scripts.extract_joint_coupling import CID, CKPT, finish
    from scripts.transfer_joint_coupling import load_data, write_csv
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json
    from threadpoolctl import threadpool_limits

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--store', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--reference', required=True)
    p.add_argument('--outcome', choices=('coupling', 'rate'), required=True)
    args = p.parse_args()
    store = ArtifactStore(args.store)
    ref = store.read('analyses', args.reference)['recipe']
    if (ref['analysis'] != 'transfer_joint_population_coupling' or ref['collection'] != CID
            or ref['checkpoint'] != CKPT or ref['epoch'] != 41
            or len(ref['allen_areas']) != 6 or len(ref['ibl_areas']) != 10):
        raise ValueError('Unexpected cohort reference')
    folder = store.path('analyses', args.reference)
    label = 'target' if args.outcome == 'coupling' else 'firing_rate_hz'
    recipe = dict(analysis='continuous_probe_transfer', reference=args.reference,
                  epoch=ref['epoch'], steps=ref['steps'], checkpoint=CKPT, collection=CID,
                  outcome=args.outcome, label=label, plan=PLAN, seed=SEED, draws=DRAWS,
                  split='Exact training and evaluation cells from the regional cohort',
                  target='Same-probe population coupling' if label == 'target' else
                         'Spikes per second over the embedding windows, raw Hz',
                  fit='OLS with intercept and training-only standardization, pooled by neuron',
                  score='Mean within-mouse Spearman rho, paired mouse percentile intervals',
                  shuffle='Expected rho after shuffling truth within session and recording probe',
                  code=file_digest(__file__), implementation=implementation_stamp())
    parents = [dict(kind='collections', id=CID), dict(kind='analyses', id=args.reference),
               dict(kind='analyses', id=ref['targets'])]
    with store.build('analyses', recipe, parents=parents) as (stage, aid):
        if stage:
            data = load_data(args.store, ref['targets'])
            with np.load(folder / 'training_units.npz') as saved:
                train = cohort(data, saved, 'pretrain')
            with np.load(folder / 'predictions.npz') as saved:
                test = cohort(data, saved, 'eval')
                np.testing.assert_array_equal(saved['sources'], SOURCES[:3])
                original = saved['predictions']
            del data
            with threadpool_limits(limits=4):
                pred, heads = fit(train, test, label)
                if label == 'target':
                    np.testing.assert_allclose(pred[:, :3], original, rtol=0, atol=1e-9)
                mice, summary = summarize(test, label, pred)
            write_csv(stage / 'transfer.csv', summary)
            write_csv(stage / 'mice.csv', mice)
            np.savez_compressed(stage / 'probes.npz', **heads)
            np.savez_compressed(stage / 'predictions.npz', predictions=pred, sources=SOURCES,
                                unit_uid=test['unit_uid'], truth=test[label])
            print('Verified training and test counts', len(train[label]), len(test[label]), flush=True)
    finish(store, aid, args.output)
    receipt = args.output / 'eden-artifacts.json'
    info = json.loads(receipt.read_text())
    info['inputs'].append(dict(collectionId='nuclr-art-probe-coupling', versionId=ref['targets']))
    write_json(receipt, info)


if __name__ == '__main__':
    main()
