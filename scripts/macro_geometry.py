"""SST/VIP geometry, frozen E5 directions and joint transfer under the Allen probe."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.compare_joint_cell_geometry import (
    REGIONS, arrays, contrast, inputs, projection, read_verified,
)

MACRO = 'e3848603d315ca05e49069cad2a8a89c6b86b5dd802ad50b36d4187c598491fc'
SUBSETS = '27809ef61e0b8ddd68d2e34ca3e0c4ee8fb5b067240f42020aa65b257bf8f47c'
PAIR = ('Sst', 'Vip')
CLASSES = {'VB': PAIR, 'VC': ('Pvalb', *PAIR)}
BUDGETS = {20: (18, 2), 30: (27, 3), 40: (36, 4), 50: (45, 5), 60: (54, 6), 71: (64, 7)}


def raw(head, classes):
    """Pull the affine scores back through the *source* scaler, including bias."""
    w = head['coef'] / head['scale']
    b = head['intercept'] - w @ head['mean']
    return dict(coef=w, intercept=b, offsets=head['offsets'], classes=classes)


def scores(head, x, classes):
    from scripts.tune_original_macro import logits
    z = (x - head['mean']) / head['scale']
    value = logits(z, head['coef'], head['intercept']) + head['offsets']
    r = raw(head, classes)
    np.testing.assert_allclose(value, logits(x, r['coef'], r['intercept']) + r['offsets'],
                               atol=1e-9, rtol=1e-9)
    return value


def cloud(x, y):
    groups = [x[y == label] for label in PAIR]
    var = [a.var(axis=0).sum() for a in groups]
    distance = np.linalg.norm(groups[1].mean(0) - groups[0].mean(0))
    radius = np.sqrt(np.mean(var))
    return dict(var_sst=var[0], var_vip=var[1], radius=radius,
                distance=distance, relative=distance/radius)


def features(store, prior, entry, d, cohort, reference):
    from scripts.tune_inductive_joint import ALLEN, matched_index, read_means
    from src.artifacts.store import ArtifactStore
    if entry['model'] == 'joint10':
        source = ArtifactStore(store.root / entry['source'])
        if not reference or matched_index(source, entry['collection_id'], d) != reference:
            raise ValueError('Joint neuron or window drift')
        x = read_means(source, entry, d)[cohort['indices']].astype(float)
    else:
        cache = arrays(read_verified(store, ALLEN, prior,
                       f"epochs/{d}/E{entry['epoch']}/cell_data.npz"))
        train, query = cohort['pretrain_order'], cohort['eval_order']
        for field, col, which in [('train_y', 'labels', train), ('truth', 'labels', query),
                                  ('unit_uid', 'units', query), ('animals', 'animals', query)]:
            np.testing.assert_array_equal(cache[field], cohort[col][which])
        x = np.empty((len(cohort['test']), 256))
        x[train], x[query] = cache['training'], cache['query']
    if x.shape != (len(cohort['test']), 256) or not np.isfinite(x).all():
        raise ValueError('Invalid raw embeddings')
    return x


def load_head(store, macro, d, run, epoch, method='tuned'):
    return arrays(read_verified(store, MACRO, macro, f'{d}_cell_type_{run}_E{epoch}/{method}.npz'))


def geometry(store, macro, entry, d, cohort, x):
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score, f1_score
    run, epoch, model = (entry[k] for k in ('run_id', 'epoch', 'model'))
    key = dict(dataset=d, model=model, run_id=run, epoch=epoch, steps=entry['steps'],
               collection_id=entry['collection_id'])
    y, test = cohort['labels'], cohort['test']
    classes, yi = np.unique(y, return_inverse=True)
    np.testing.assert_array_equal(classes, CLASSES[d])
    scaler = StandardScaler().fit(x[~test])
    heads, metrics = {}, []
    for method in ('original', 'tuned'):
        h = load_head(store, macro, d, run, epoch, method)
        for field, target in [('mean', scaler.mean_), ('scale', scaler.scale_)]:
            np.testing.assert_allclose(h[field], target, atol=1e-10, rtol=1e-10)
        pred = scores(h, x, classes).argmax(1)
        rel = f'{d}_cell_type_{run}_E{epoch}/{method}_pred.npy'
        np.testing.assert_array_equal(pred[test], np.load(read_verified(store, MACRO, macro, rel)))
        metrics.append(dict(**key, method=method, C=float(h['C']), cv=float(h['validation_f1']),
                            train=f1_score(yi[~test], pred[~test], average='macro'),
                            heldout=f1_score(yi[test], pred[test], average='macro')))
        if method == 'tuned':
            heads['refit'] = (d, h)
    if epoch >= 5:
        heads['fixed'] = (d, load_head(store, macro, d, run, 5))
    if model == 'joint10':
        other = 'VC' if d == 'VB' else 'VB'
        heads['transfer'] = (other, load_head(store, macro, other, run, epoch))
    clouds, axes, margins = [], [], {}
    for split, mask in [('eval', test), ('pretrain', ~test)]:
        sel = mask & np.isin(y, PAIR)
        z, labels = x[sel], y[sel]
        fields = dict(**key, split=split)
        clouds.append(dict(**fields, **cloud(z, labels)))
        for name, (source, h) in heads.items():
            w, bias = contrast(raw(h, CLASSES[source]), *PAIR)
            result = projection(z, labels, *PAIR, w, bias)
            logits = scores(h, z, CLASSES[source])
            margin = logits[:, -1] - logits[:, -2]
            np.testing.assert_allclose(result['auc'], roc_auc_score(labels == 'Vip', margin))
            axes.append(dict(**fields, axis=name, source=source, C=float(h['C']), **result))
            if split == 'eval':
                margins[f'{d}_{run}_{epoch}_{name}'] = margin
                margins[d + '_truth'] = (labels == 'Vip').astype(int)
    return clouds, axes, metrics, margins


def binary(store, macro, subset, cohorts, x, stage):
    """Use the exact archived VC draws. Neither branch sees evaluation labels at fit time."""
    from scripts.tune_inductive_joint import check_folds
    from scripts.tune_original_macro import train
    from sklearn.metrics import f1_score, roc_auc_score
    from src.artifacts.store import digest
    vc, vb = cohorts['VC'], cohorts['VB']
    y, test = vc['labels'], vc['test']
    keep = np.isin(y, PAIR)
    itrain, query = ~test & keep, test & keep
    labels, truth = (y[itrain] == 'Vip').astype(int), (y[query] == 'Vip').astype(int)
    np.testing.assert_array_equal(np.bincount(labels), [64, 7])
    np.testing.assert_array_equal(np.bincount(truth), [18, 9])
    np.testing.assert_array_equal(np.unique(vb['labels'][~vb['test']], return_counts=True)[1], [592, 24])
    if set(vb['animals'][~vb['test']]) & set(vc['animals'][test]):
        raise ValueError('Source animal in target evaluation set')
    folds = np.load(read_verified(store, MACRO, macro, 'VC_cell_type_folds.npy'))[keep[~test]]
    archive = arrays(read_verified(store, SUBSETS, subset, 'fits.npz'))
    for field, value in [('training_folds', folds), ('training_labels', labels),
                         ('training_units', vc['units'][itrain]), ('evaluation_units', vc['units'][query]),
                         ('truth', truth), ('training_animals', vc['animals'][itrain])]:
        np.testing.assert_array_equal(value, archive[field])
    draws = json.loads(read_verified(store, SUBSETS, subset, 'draws.json').read_text())
    expected = [(n, i) for n in BUDGETS for i in range(1 if n == 71 else 100)]
    if [(s['n'], s['draw']) for s in draws] != expected:
        raise ValueError('Unexpected subset inventory')
    records, margins, saved = [], [], []

    def assess(h, method, n=0, i=0):
        value = scores(h, x[query], PAIR)
        margin = value[:, 1] - value[:, 0]
        pred = (margin > 0).astype(int)
        records.append(dict(source='VC' if n else 'VB', method=method, vc_labels=n, draw=i,
                            C=float(h['C']), cv=float(h['validation_f1']),
                            sst_correct=int(sum((truth == 0) & (pred == 0))),
                            vip_correct=int(sum((truth == 1) & (pred == 1))),
                            macro_f1=f1_score(truth, pred, average='macro'),
                            auc=roc_auc_score(truth, margin)))
        margins.append(margin)
        saved.append(h)

    for method in ('original', 'tuned'):
        assess(load_head(store, macro, 'VB', 'gy8rikh7', 41, method), method)
    with TemporaryDirectory(dir=stage) as tmp:
        for row in draws:
            idx, n = np.array(row['indices']), row['n']
            if len(np.unique(idx)) != n or np.any(idx < 0) or digest(vc['units'][itrain][idx].tolist()) != row['units_hash']:
                raise ValueError('Subset changed')
            np.testing.assert_array_equal(np.bincount(labels[idx]), BUDGETS[n])
            check_folds(labels[idx], vc['animals'][itrain][idx], folds[idx], vc['animals'][test])
            train(x[itrain][idx], labels[idx], folds[idx], Path(tmp))
            for method in ('original', 'tuned'):
                assess(arrays(Path(tmp)/(method+'.npz')), method, n, row['draw'])
            if row['draw'] == 0:
                print('Started VC subset size', n, flush=True)
    np.savez_compressed(stage/'binary_heads.npz', **{k: np.stack([a[k] for a in saved]) for k in saved[0]})
    np.savez_compressed(stage/'binary_scores.npz', truth=truth, margins=margins)
    return records


def main():
    from scripts.tune_inductive_joint import ALLEN, BASE, GRID, matched_index
    from scripts.tune_original_macro import OPTIONS
    from scripts.decode_scaling_logistic import table
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json
    from threadpoolctl import threadpool_limits
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    store, out = ArtifactStore(args.store.resolve()), args.output.resolve()
    out.mkdir(exist_ok=True, parents=True)
    parents = [dict(kind='analyses', id=i) for i in (BASE, ALLEN, MACRO, SUBSETS)]
    base, prior, macro, subset = [store.read('analyses', p['id'], verify=False) for p in parents]
    pre = macro['recipe']
    if (pre['parent'] != BASE or pre['folds_source'] != ALLEN or pre['classifier'] != OPTIONS or
            pre['grid'] != GRID or 'StandardScaler' not in pre['scaler'] or
            pre['entries'] != base['recipe']['entries'] or set(base['recipe']['allen_areas']) != REGIONS):
        raise ValueError('Wrong parent or classifier')
    entries = [e for e in pre['entries'] if e['model'] in ('VB', 'VC', 'joint10')]
    joint = [e for e in entries if e['model'] == 'joint10']
    last, = [e for e in joint if e['epoch'] == 41]
    if last != subset['recipe']['entry'] or len(entries) != 107 or len(joint) != 41:
        raise ValueError('Unexpected checkpoints for transfer')
    cohorts = {d: inputs(store, base, prior, macro, d) for d in CLASSES}
    refs = {d: matched_index(ArtifactStore(store.root/joint[0]['source']), joint[0]['collection_id'], d)
            for d in CLASSES}
    recipe = dict(operation='allen_macro_geometry_and_transfer_v1', parents=parents,
                  entries=entries, implementation=implementation_stamp(), script=file_digest(Path(__file__)),
                  regions=sorted(REGIONS), classifier=OPTIONS, grid=GRID, selection=pre['selection'],
                  scaler=pre['scaler'], folds={d: pre['folds'][d+'_cell_type'] for d in CLASSES},
                  clouds='Raw unit means. Equal-class RMS population radius. Euclidean centroid distance.',
                  contrasts='VIP minus SST logits of the tuned source probe. Include the source scaler. '
                  'Compare full E5 versus refit. VC uses the three-class contrast. AUROC gives ties half credit.',
                  transfer='Joint E41 binary macro F1. Frozen VB and binary VC. Original and tuned. '
                  'Re-use 501 archived label subsets and animal folds. Exclude PV from this binary task.')
    write_json(out/'resolved.json', recipe)
    dependencies = parents + [dict(kind='collections', id=e['collection_id']) for e in joint]
    with store.build('analyses', recipe, 'SST-VIP geometry and transfer with balanced probes', dependencies) as (stage, aid):
        if stage is not None:
            with threadpool_limits(limits=1):
                jobs = [(entry, d) for entry in entries for d in CLASSES if entry['model'] in (d, 'joint10')]

                def compute(job):
                    e, d = job
                    x = features(store, prior, e, d, cohorts[d], refs[d])
                    result = geometry(store, macro, e, d, cohorts[d], x)
                    return result, x if e == last and d == 'VC' else None

                clouds, axes, metrics, margins = [], [], [], {}
                final_x = None
                with ThreadPoolExecutor(max_workers=4) as pool:
                    for i, ((c, a, m, z), features_last) in enumerate(pool.map(compute, jobs), 1):
                        clouds.extend(c)
                        axes.extend(a)
                        metrics.extend(m)
                        margins.update(z)
                        if features_last is not None:
                            final_x = features_last
                        if i % 10 == 0 or i == len(jobs):
                            print(f'Checked {i}/{len(jobs)} datasets and checkpoints', flush=True)
                if len(jobs) != 148 or len(axes) != 2*(148+140+82) or final_x is None:
                    raise ValueError('Incomplete geometry')
                table(stage/'clouds.csv', clouds)
                table(stage/'projections.csv', axes)
                table(stage/'validation.csv', metrics)
                np.savez_compressed(stage/'projections.npz', **margins)
                binary_results = binary(store, macro, subset, cohorts, final_x, stage)
                if len(binary_results) != 1004:
                    raise ValueError('Incomplete classification')
                table(stage/'binary.csv', binary_results)
                write_json(stage/'index.json', dict(geometries=len(clouds), projections=len(axes),
                           saved_predictions_checked=len(metrics), binary_scores=len(binary_results)))
    manifest = store.read('analyses', aid, verify=True)
    folder = store.path('analyses', aid)
    for name in manifest['files']:
        if name != 'binary_heads.npz':
            (out/name).write_bytes((folder/name).read_bytes())
    write_json(out/'eden-result.json', dict(artifactId=aid, resolvedConfig='output/resolved.json',
                                           hashes=manifest['files']))
    print('Verified', aid, flush=True)


if __name__ == '__main__':
    main()
