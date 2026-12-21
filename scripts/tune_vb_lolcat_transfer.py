"""Compare VB-only versus leave-one-VC-mouse-out selection for VB-trained probes."""
import argparse
import csv
from pathlib import Path

import numpy as np

from scripts.evaluate_vc_lolcat import (
    PLAN_SHA, SPLIT_SHA, checksum, inventory, parse_plan, read_features, read_labels,
)
from scripts.transfer_vb_lolcat import PAIR, checked, test_cohort as target_cohort, vb_features


GRID = tuple(10.**i for i in range(-6, 4))
DEFAULT = GRID.index(1.)
METHODS = ('default', 'vb_c', 'vb_cut', 'vb_both', 'vc_c', 'vc_cut', 'vc_both')


def macro(y, pred):
    tn, fp, fn, tp = np.bincount(2*y.astype(int) + pred, minlength=4)
    if not (tn+fp and tp+fn):
        raise ValueError('Both classes required for pooled macro F1')
    return tn/(2*tn+fp+fn) + tp/(2*tp+fp+fn)


def cutoff(y, score):
    """Search distinct gaps. Keep zero on ties, else pick the best gap nearest zero."""
    raw = macro(y, score > 0)
    order = np.argsort(-score, kind='stable')
    z = score[order]
    idx = np.flatnonzero(z[1:] < z[:-1]) + 1
    cuts = np.r_[z[0]+1., (z[idx-1]+z[idx])*.5, z[-1]-1.]
    n = np.r_[0, idx, len(y)]
    tp = np.r_[0, y[order].cumsum()][n]
    tn = len(y)-y.sum()-(n-tp)
    f = tp/(y.sum()+n) + tn/(2*len(y)-y.sum()-n)
    if f.max() <= raw + 1e-12:
        return 0., raw, raw
    tied = np.flatnonzero(f >= f.max()-1e-12)
    j = tied[np.argmin(np.abs(cuts[tied]))]
    measured = macro(y, score > cuts[j])
    if abs(measured-f[j]) > 1e-10:
        raise ValueError('Cutoff does not reproduce objective')
    return cuts[j], raw, measured


def choose(y, scores):
    """Return grid index, cutoff and validation macro F1 for each of three rules."""
    if scores.shape != (len(GRID), len(y)) or not np.isfinite(scores).all():
        raise ValueError('Invalid validation scores')
    cut, raw, adjusted = np.array([cutoff(y, z) for z in scores]).T
    a = np.flatnonzero(raw >= raw.max()-1e-12)[0]
    b = np.flatnonzero(adjusted >= adjusted.max()-1e-12)[0]
    return [(a, 0., raw[a]), (DEFAULT, cut[DEFAULT], adjusted[DEFAULT]),
            (b, cut[b], adjusted[b])]


def vc_choices(y, groups, scores):
    for g in np.unique(groups):
        train = groups != g
        yield g, choose(y[train], scores[:, train])


def score_grid(x, y, folds, animals, target, fit):
    """Cross-fit on VB for source selection. Use all VB training mice for transfer."""
    if set(folds) != {0, 1, 2} or len(folds) != len(y):
        raise ValueError('Expected three VB folds')
    oof = np.full((len(GRID), len(y)), np.nan)
    for f in np.unique(folds):
        keep = folds != f
        if set(animals[keep]) & set(animals[~keep]) or set(y[~keep]) != {0, 1}:
            raise ValueError('VB animal overlap or missing class')
        for j, c in enumerate(GRID):
            head = fit(x[keep], y[keep], np.arange(2), C=c)
            oof[j, ~keep] = head.decision_function(x[~keep])
    scores = np.stack([fit(x, y, np.arange(2), C=c).decision_function(target) for c in GRID])
    if not np.isfinite(scores).all() or not np.isfinite(oof).all():
        raise ValueError('Incomplete scores')
    return oof, scores


def evaluate(source_choice, scores, y, groups):
    """Each query uses its own held-out fold's parameters. Return signed VIP margins."""
    margins = np.full((len(METHODS), len(y)), np.nan)
    margins[0] = scores[DEFAULT]
    for i, (j, threshold, _) in enumerate(source_choice, 1):
        margins[i] = scores[j]-threshold
    settings = []
    for group, choices in vc_choices(y, groups, scores):
        test = groups == group
        for i, (j, threshold, _) in enumerate(choices, 4):
            margins[i, test] = scores[j, test]-threshold
        settings.append(choices)
    if not np.isfinite(margins).all():
        raise ValueError('Incomplete predictions')
    return margins, np.array(settings)


def verify_vb(folder, lookup, choices, oof, labels, folds):
    """Check all archived source-only settings, including the earlier baseline."""
    with np.load(lookup(folder+'selection.npz'), allow_pickle=False) as saved:
        for k, val in [('labels', labels), ('folds', folds), ('C', GRID)]:
            np.testing.assert_array_equal(saved[k], val)
        cut, raw, adj = np.array([cutoff(labels, z) for z in oof]).T
        np.testing.assert_allclose(saved['raw'], raw, atol=1e-12, rtol=0)
        np.testing.assert_allclose(saved['adjusted'], adj, atol=1e-12, rtol=0)
        np.testing.assert_allclose(saved['offsets'][:, 1], -cut, atol=1e-8, rtol=1e-7)
    for name, (j, cut, obj) in zip(('C_only', 'threshold_only', 'tuned'), choices):
        with np.load(lookup(folder+name+'.npz'), allow_pickle=False) as head:
            np.testing.assert_allclose([float(head['C']), float(head['validation_f1'])],
                                       [GRID[j], obj], atol=1e-12, rtol=0)
            np.testing.assert_allclose(head['offsets'], [0., -cut], atol=1e-8, rtol=1e-7)


def run(store, source, stage, args, entries, tagged, plan):
    from scripts.decode_pretrain_eval_cosmos import fit_logreg
    from sklearn.metrics import f1_score, roc_auc_score
    from src.artifacts.store import digest, write_json
    from threadpoolctl import threadpool_limits

    base, prior, frozen = [store.read('analyses', aid, verify=False)
                           for aid in (args.base, args.macro, args.frozen)]
    with np.load(checked(store, args.base, base, 'VB_cell_type.npz'), allow_pickle=False) as f:
        cohort = dict(f)
    key = digest([cohort[k].tolist() for k in ('units', 'labels', 'animals', 'test')])
    if (prior['recipe']['parent'] != args.base or prior['recipe']['folds']['VB_cell_type']['cohort'] != key
            or frozen['recipe']['entries'] != entries or frozen['recipe']['target'] != args.labels
            or frozen['recipe']['source'] != args.base):
        raise ValueError('Cohort or checkpoint mismatch')

    def lookup(path):
        return checked(store, args.macro, prior, path)

    train = ~cohort['test']
    labels = (cohort['labels'][train] == PAIR[1]).astype(int)
    animals = cohort['animals'][train]
    folds = np.load(lookup('VB_cell_type_folds.npy'), allow_pickle=False)
    take, target = target_cohort(tagged, plan)
    y, groups = target['labels'], target['groups']
    if {str(a).split('/')[-1] for a in animals} & {r['subject_id'] for r in tagged.values()}:
        raise ValueError('Source animal appears in VC')
    with np.load(checked(store, args.frozen, frozen, 'predictions.npz'), allow_pickle=False) as ref:
        for field, val in target.items():
            np.testing.assert_array_equal(val, ref[field])
        baseline, pred = ref['margins'], ref['predictions']

    rows, grid, oofs, predictions, vb_sel, vc_sel = [], [], [], [], [], []
    reference = None
    with threadpool_limits(limits=1):
        for t, entry in enumerate(entries):
            cid = entry['collection_id']
            vb, a = vb_features(source, cid, cohort)
            vc, b = read_features(source, cid, tagged)
            if reference is not None and reference != (a, b):
                raise ValueError('Metadata drift')
            reference = a, b
            oof, scores = score_grid(vb[train], labels, folds, animals, vc[take], fit_logreg)
            np.testing.assert_allclose(scores[DEFAULT], baseline[t], atol=1e-9, rtol=1e-8)
            np.testing.assert_array_equal(scores[DEFAULT] > 0, pred[t])
            choices = choose(labels, oof)
            verify_vb(f"VB_cell_type_{args.run}_E{entry['epoch']}/", lookup, choices, oof, labels, folds)
            margins, held_out = evaluate(choices, scores, y, groups)
            grid.append(scores)
            oofs.append(oof)
            vb_sel.append(choices)
            vc_sel.append(held_out)
            predictions.append((margins > 0).astype(np.uint8))
            for name, m in zip(METHODS, margins):
                rows.append(dict(**entry, method=name, macro_f1=f1_score(y, m > 0, average='macro'),
                                 pooled_margin_auroc=roc_auc_score(y, m)))
            print('epoch', entry['epoch'], 'verified', len(METHODS), 'methods', flush=True)
    with (stage/'curve.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(stage/'predictions.npz', **target, predictions=predictions, methods=METHODS,
                        grid=GRID, vc_margins=grid, vb_oof=oofs, vb_labels=labels, vb_folds=folds,
                        vb_selected=vb_sel, vc_selected=vc_sel, vc_outer=np.unique(groups))
    write_json(stage/'summary.json', dict(fits=len(entries)*4*len(GRID), checkpoints=len(entries),
               methods=METHODS, grid=GRID, selection_fields=['grid_index', 'threshold', 'validation_macro_f1'],
               vb_cells=len(labels), vb_mice=len(set(animals)), vc_cells=len(y), vc_mice=len(set(groups)),
               vc_selection='Per outer group in vc_outer order. Selection order C, cutoff, both.',
               validation='Matched archived VB grid scores and selected rules, and all frozen VC predictions.'))


def main():
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('store', 'output', 'inventory', 'run', 'collections-sha', 'labels', 'plan', 'base', 'macro', 'frozen'):
        parser.add_argument('--'+key, required=True)
    args = parser.parse_args()
    store, out = ArtifactStore(Path(args.store)), Path(args.output)
    out.mkdir(exist_ok=True, parents=True)
    if checksum(args.plan) != PLAN_SHA:
        raise ValueError('Different fold plan')
    plan = parse_plan(args.plan)
    tagged = read_labels(store, args.labels)
    path = store.root / args.inventory
    source = ArtifactStore(path.parent / 'artifacts')
    entries = inventory(source, path, args.run, args.collections_sha, 'joint')
    parents = [dict(kind='analyses', id=k) for k in (args.base, args.macro, args.labels, args.frozen)]
    parents.extend(dict(kind='collections', id=e['collection_id']) for e in entries)
    recipe = dict(operation='tune_vb_to_vc_lolcat_v1', run=args.run, entries=entries, grid=GRID,
                  baseline=args.frozen, methods=METHODS,
                  source=args.base, vb_reference=args.macro, target=args.labels, classes=PAIR,
                  published_split_sha256=SPLIT_SHA, folds=plan.tolist(),
                  probe='VB pretrain only. StandardScaler and balanced L2 logistic, newton-cg at each C.',
                  selection='Maximize pooled macro F1 on three VB animal folds or non-test VC mice. '
                            'Choose smaller C on ties. Keep zero cutoff unless strictly improved.',
                  evaluation='Pool VC outer predictions. Pooled margin AUROC uses score minus cutoff '
                             'and can reflect different scales and cutoffs across folds.',
                  implementation=implementation_stamp(),
                  scripts={p: file_digest(Path(__file__).with_name(p)) for p in (
                      Path(__file__).name, 'transfer_vb_lolcat.py', 'evaluate_vc_lolcat.py', 'compare_e10_visual_regions.py',
                      'decode_pretrain_eval_cosmos.py')})
    write_json(out/'resolved.json', recipe)
    with store.build('analyses', recipe, 'VB and VC tuning for VB transfer to LOLCAT', parents) as (stage, aid):
        if stage is not None:
            run(store, source, stage, args, entries, tagged, plan)
    manifest = store.read('analyses', aid, verify=True)
    for name in manifest['files']:
        (out/name).write_bytes((store.path('analyses', aid)/name).read_bytes())
    write_json(out/'eden-result.json', dict(artifactId=aid, resolvedConfig='output/resolved.json',
                                           hashes=manifest['files']))
    print('Verified', aid, flush=True)


if __name__ == '__main__':
    main()
