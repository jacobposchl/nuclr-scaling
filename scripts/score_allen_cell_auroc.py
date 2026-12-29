"""Recover held-out class probabilities for the original unfiltered Allen curves.

VB uses the saved binary heads. VC replays the released 16 outer mouse folds
only. Every class call must agree with the original prediction archive.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.metrics import f1_score, roc_auc_score
from threadpoolctl import threadpool_limits

from scripts import evaluate_vc_lolcat as lolcat


def binary_probabilities(x, saved):
    """The positive logit in the archived binary classifier is for Vip."""
    np.testing.assert_array_equal(saved['classes'], ['Sst', 'Vip'])
    z = (x - saved['mean']) / saved['scale']
    logit = (z @ saved['coef'].T + saved['intercept'])[:, 0]
    return np.column_stack((expit(-logit), expit(logit)))


def outer_probabilities(x, y, groups, plan, fit):
    """All cells enter exactly one test fold, with no labels from that mouse in training."""
    scores = np.full((len(y), 3), np.nan)
    for _, k, train, test in lolcat.splits(groups, plan):
        if k:
            continue
        model = fit(x[train], y[train], np.arange(3), C=1.0)
        scaler, head = model.named_steps['scaler'], model.named_steps['classifier']
        if (head.class_weight, head.C, head.solver, scaler.n_samples_seen_) != (
                'balanced', 1., 'newton-cg', len(train)):
            raise ValueError('Unexpected VC classifier settings')
        np.testing.assert_array_equal(model.classes_, np.arange(3))
        np.testing.assert_allclose(scaler.mean_, x[train].mean(axis=0, dtype=np.float64),
                                   rtol=1e-10, atol=1e-12)
        scores[test] = model.predict_proba(x[test])
    return scores


def metrics(y, expected, scores):
    """Compute one ROC per class on all pooled held-out cells before averaging."""
    if (scores.shape[0] != len(y) or not np.isfinite(scores).all()
            or (scores < 0).any() or (scores > 1).any()):
        raise ValueError('Incomplete held-out probabilities')
    np.testing.assert_allclose(scores.sum(axis=1), 1., rtol=0, atol=1e-12)
    np.testing.assert_array_equal(scores.argmax(axis=1), expected)
    np.testing.assert_array_equal(np.unique(y), np.arange(scores.shape[1]))
    auc = np.mean([roc_auc_score(y == k, score) for k, score in enumerate(scores.T)])
    return dict(macro_auroc_pct=100 * auc, macro_f1_pct=100 * f1_score(y, expected, average='macro'))


def run(store, stage):
    from scripts import refit_allen_cell_probes as probes
    from scripts.refit_vc_reliability import inputs, write_csv
    from src.artifacts.store import ArtifactStore

    parent = store.read('analyses', probes.VB, verify=False)
    if parent['recipe']['parent'] != probes.VB_SPLIT:
        raise ValueError('Unexpected VB split parent')
    split = store.read('analyses', probes.VB_SPLIT, verify=False)
    with np.load(probes.checked(store, split, 'VB_cell_type.npz')) as data:
        vb = dict(data)
    test = vb['test']
    if set(vb['animals'][test]) & set(vb['animals'][~test]):
        raise ValueError('VB animal overlap')
    classes, y = np.unique(vb['labels'][test], return_inverse=True)
    np.testing.assert_array_equal(classes, ['Sst', 'Vip'])
    np.testing.assert_array_equal(np.bincount(y), [108, 11])
    rows, scores, reference = [], [], None
    for entry in parent['recipe']['entries']:
        if entry['model'] not in ('VB', 'joint10'):
            continue
        source = ArtifactStore(store.root / entry['source'])
        x, reference = probes.vb_features(source, entry, vb, reference)
        file = probes.checked(store, parent, f"VB_{entry['collection_id']}.npz")
        with np.load(file) as saved:
            np.testing.assert_array_equal(saved['truth'], classes[y])
            p = binary_probabilities(x[test], saved)
            np.testing.assert_array_equal(classes[p.argmax(axis=1)], saved['predictions'])
            result = metrics(y, np.searchsorted(classes, saved['predictions']), p)
        name = 'VB-only' if entry['model'] == 'VB' else 'Joint'
        rows.append(dict(dataset='VB', pretraining=name, run=entry['run_id'], epoch=entry['epoch'],
                         optimizer_steps=entry['steps'], collection_id=entry['collection_id'],
                         checkpoint_id=entry['checkpoint_id'], **result))
        scores.append(p)
    if len(rows) != 64 or len({r['collection_id'] for r in rows}) != 64:
        raise ValueError('Incomplete VB inventory')
    np.savez_compressed(stage / 'VB.npz', units=vb['units'][test], animals=vb['animals'][test],
                        labels=y, classes=classes, probabilities=scores,
                        collections=[r['collection_id'] for r in rows])
    print('Recovered and verified 64 VB heads', flush=True)

    tagged, vc, points = inputs(store, all_checkpoints=True)
    y = vc['labels']
    np.testing.assert_array_equal(vc['classes'], ['Pvalb', 'Sst', 'Vip'])
    np.testing.assert_array_equal(np.bincount(y), [167, 293, 195])
    if len(points) != 117 or len({e['collection_id'] for e in points}) != 117:
        raise ValueError('Incomplete VC inventory')
    scores, reference = [], {}
    for entry, expected in zip(points, vc['baseline'], strict=True):
        source = ArtifactStore(store.root / entry['source'])
        x, meta = lolcat.read_features(source, entry['collection_id'], tagged, eval_only=entry['eval_only'])
        if reference.setdefault(entry['pretraining'], meta) != meta:
            raise ValueError('VC units or windows changed')
        p = outer_probabilities(x, y, vc['groups'], vc['plan'], probes.fit_logreg)
        rows.append(dict(dataset='VC', pretraining=entry['pretraining'], run=entry['run'],
                         epoch=entry['epoch'], optimizer_steps=entry['steps'],
                         collection_id=entry['collection_id'], checkpoint_id=entry['checkpoint_id'],
                         **metrics(y, expected, p)))
        scores.append(p)
        if len(scores) % 10 == 0:
            print(f'Verified {len(scores)}/117 VC checkpoints', flush=True)
    np.savez_compressed(stage / 'VC.npz', units=vc['units'], animals=vc['animals'], groups=vc['groups'],
                        labels=y, classes=vc['classes'], probabilities=scores,
                        collections=[e['collection_id'] for e in points])
    write_csv(stage / 'metrics.csv', rows)


def main():
    from scripts import refit_allen_cell_probes as probes
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    store = ArtifactStore(args.store)
    args.output.mkdir(parents=True, exist_ok=True)
    scripts = [Path(__file__).name, 'refit_allen_cell_probes.py', 'refit_vc_reliability.py',
               'decode_pretrain_eval_cosmos.py', 'evaluate_vc_lolcat.py']
    recipe = dict(operation='score_allen_cell_auroc', VB=probes.VB, VB_split=probes.VB_SPLIT,
                  VC=probes.VC, VC_labels=probes.VC_LABELS, joint_store=probes.JOINT_STORE,
                  method='Saved VB heads, unfiltered VC C=1 balanced logistic replay with training-only '
                         'scaling in 16 outer folds. Pooled macro one-vs-rest AUROC on probabilities.',
                  implementation=implementation_stamp(),
                  scripts={s: file_digest(Path(__file__).with_name(s)) for s in scripts})
    write_json(args.output / 'resolved.json', recipe)
    parents = [dict(kind='analyses', id=a) for a in
               (probes.VB, probes.VB_SPLIT, probes.VC_LABELS, *probes.VC.values())]
    with store.build('analyses', recipe, 'Held-out Allen cell-type AUROC', parents) as (stage, aid):
        if stage is not None:
            with threadpool_limits(limits=1):
                run(store, stage)
    manifest = store.read('analyses', aid, verify=True)
    for name in manifest['files']:
        (args.output / name).write_bytes((store.path('analyses', aid) / name).read_bytes())
    write_json(args.output / 'eden-result.json', dict(artifactId=aid, resolvedConfig='output/resolved.json',
                                                      hashes=manifest['files']))
    print('Verified', aid, flush=True)


if __name__ == '__main__':
    main()
