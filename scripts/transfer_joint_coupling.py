"""Frozen linear population-coupling probes in the joint E41 unit-mean space."""
import argparse
import csv
import json
from pathlib import Path

from scripts.extract_joint_coupling import CID, CKPT, DATASETS, finish, joint_collection, read_rows

import h5py
import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

SOURCES = tuple(DATASETS.values())
VISUAL_AREAS = ('VISal', 'VISam', 'VISl', 'VISp', 'VISpm', 'VISrl')
LAYERS = ('1', '2/3', '4', '5', '6a', '6b')
SEED = 20261221
DRAWS = 10000


def load_data(root, targets):
    from src.artifacts.store import ArtifactStore
    store = ArtifactStore(root)
    recipe = store.read('analyses', targets)['recipe']
    if (recipe['collection'] != CID or recipe['checkpoint'] != CKPT or
            recipe['analysis'] != 'joint_e41_probe_population_coupling'):
        raise ValueError('Wrong target collection')
    labels = store.path('analyses', targets)
    folder, entries = joint_collection(root)
    keys = ['unit_uid', 'subject_uid', 'probe_uid', 'session_uid', 'firing_rate_hz', 'split', 'brain_region']
    parts = {k: [] for k in keys + ['dataset', 'x', 'target', 'peers']}
    for entry in entries:
        name = entry['shard']
        rows = read_rows(folder, entry)
        for k in keys:
            parts[k].append(np.array([r[k] for r in rows]))
        parts['dataset'].append(np.full(len(rows), DATASETS[entry['dataset_id']]))
        with np.load(labels / (name + '.npz')) as z:
            np.testing.assert_array_equal(z['units'], parts['unit_uid'][-1])
            for k in ('target', 'peers'):
                parts[k].append(z[k])
        with h5py.File(folder / name / 'embeddings.h5', 'r') as h:
            x = h['unit_mean'][:]
            if x.shape != (len(rows), 256) or not np.isfinite(x).all() or not (
                    h['observation_count'][:] == entry['windows']).all():
                raise ValueError(f'Invalid unit means for {name}')
            parts['x'].append(x)
    data = {k: np.concatenate(v) for k, v in parts.items()}
    animal, train = data['subject_uid'], data['split'] == 'pretrain'
    if set(animal[train]) & set(animal[~train]) or len(set(data['unit_uid'])) != len(animal):
        raise ValueError('Overlapping animals or duplicated units')
    if np.any(np.abs(data['target']) > 1 + 1e-10):
        raise ValueError('Invalid correlation')
    return data


def regional_subset(data, ibl_cosmos=None):
    """Restrict readout rows only. Preserve coupling to the original same-probe peers."""
    # Exact names and layer suffixes in E41. VISpl, VISli and VISpor are distinct areas.
    ibl = {area + layer: area for area in VISUAL_AREAS for layer in LAYERS}
    allen = {area: area for area in VISUAL_AREAS}
    mappings = {'VC': allen, 'VB': allen, 'IBL': {**allen, **ibl}}
    if ibl_cosmos is not None:
        missing = set(data['brain_region'][data['dataset'] == 'IBL']) - ibl_cosmos.keys()
        if missing:
            raise ValueError(f'Unknown IBL atlas labels: {sorted(missing)}')
        mappings['IBL'] = {raw: parent for raw, parent in ibl_cosmos.items() if parent}
    areas = np.array([mappings[d].get(raw, '') for raw, d in zip(data['brain_region'], data['dataset'])])
    keep = areas != ''
    return {**{k: v[keep] for k, v in data.items()}, 'area': areas[keep]}


def regional_counts(data, ibl_areas=VISUAL_AREAS):
    for dataset in SOURCES:
        for split in ('pretrain', 'eval'):
            pool = (data['dataset'] == dataset) & (data['split'] == split)
            for area in (ibl_areas if dataset == 'IBL' else VISUAL_AREAS):
                sel = pool & (data['area'] == area) & np.isfinite(data['target'])
                yield dict(dataset=dataset, split=split, area=area, units=sel.sum(),
                           mice=len(set(data['subject_uid'][sel])),
                           probes=len(set(data['probe_uid'][sel])))


def fit_sources(x, y, dataset, split):
    """All three predictions use the same test rows, in their original order."""
    held = (split == 'eval') & np.isfinite(y)
    query = x[held].astype(float)
    heads, columns = {}, []
    for source in SOURCES:
        train = (split == 'pretrain') & (dataset == source) & np.isfinite(y)
        features = x[train].astype(float)
        scaler = StandardScaler().fit(features)
        head = LinearRegression().fit(scaler.transform(features), y[train])
        pred = head.predict(scaler.transform(query))
        w = head.coef_ / scaler.scale_
        np.testing.assert_allclose(pred, query @ w + (head.intercept_ - scaler.mean_ @ w), atol=1e-9)
        for k, value in dict(mean=scaler.mean_, scale=scaler.scale_, coef=head.coef_,
                             intercept=head.intercept_, rank=head.rank_, n=train.sum()).items():
            heads[f'{source}_{k}'] = value
        columns.append(pred)
    return held, np.column_stack(columns), heads


def matched_pairs(probes, hz, y, predictions):
    """Concordance at fixed recording probe and <=1.10 rate ratio, ignoring target ties."""
    total, correct = 0, np.zeros(predictions.shape[1])
    for probe in np.unique(probes):
        ix = np.flatnonzero(probes == probe)
        a, b = np.triu_indices(len(ix), k=1)
        i, j = ix[a], ix[b]
        keep = ((np.maximum(hz[i], hz[j]) <= 1.10 * np.minimum(hz[i], hz[j])) &
                (y[i] != y[j]) & (np.minimum(hz[i], hz[j]) > 0))
        i, j = i[keep], j[keep]
        sign = np.sign((y[i] - y[j])[:, None] * (predictions[i] - predictions[j]))
        correct += ((1 + sign) / 2).sum(axis=0)
        total += len(i)
    return total, correct / total if total else np.full_like(correct, np.nan)


def score(test, prediction):
    rng = np.random.default_rng(SEED)
    by_mouse, summary = [], []
    for target in SOURCES:
        mask = test['dataset'] == target
        animals = np.unique(test['subject_uid'][mask])
        truth, preds = test['target'][mask], prediction[mask]
        rows = []
        for animal in animals:
            sel = mask & (test['subject_uid'] == animal)
            y, pred = test['target'][sel], prediction[sel]
            values = np.column_stack((y, pred))
            rho = np.corrcoef(rankdata(values, axis=0).T)[0, 1:]
            pearson = np.corrcoef(values.T)[0, 1:]
            if not np.isfinite(rho).all():
                raise ValueError(f'Undefined mouse correlation for {animal}')
            pairs, concordance = matched_pairs(test['probe_uid'][sel], test['firing_rate_hz'][sel], y, pred)
            for j, source in enumerate(SOURCES):
                row = dict(target=target, source=source, animal=animal, n=len(y), rho=rho[j],
                           pearson=pearson[j], mae=np.mean(np.abs(pred[:, j] - y)),
                           bias=np.mean(pred[:, j] - y), matched_pairs=pairs, concordance=concordance[j])
                by_mouse.append(row)
                rows.append(row)
        order = rng.integers(len(animals), size=(DRAWS, len(animals)))
        scores = np.array([r['rho'] for r in rows]).reshape(len(animals), len(SOURCES))
        boot = scores[order].mean(axis=1)
        baseline = SOURCES.index(target)
        for j, source in enumerate(SOURCES):
            group = rows[j::len(SOURCES)]
            lo, hi = np.quantile(boot[:, j], [.025, .975])
            delta = scores[:, j] - scores[:, baseline]
            dlo, dhi = np.quantile(boot[:, j] - boot[:, baseline], [.025, .975])
            summary.append(dict(target=target, source=source, mice=len(animals), units=len(truth),
                                rho=scores[:, j].mean(), low=lo, high=hi, delta=delta.mean(),
                                delta_low=dlo, delta_high=dhi,
                                pearson=np.mean([r['pearson'] for r in group]),
                                mae=np.mean([r['mae'] for r in group]), bias=np.mean([r['bias'] for r in group]),
                                pooled_r2=r2_score(truth, preds[:, j]),
                                matched_mice=sum(r['matched_pairs'] > 0 for r in group),
                                matched_pairs=sum(r['matched_pairs'] for r in group),
                                concordance=np.nanmean([r['concordance'] for r in group])))
    return by_mouse, summary


def counts(data):
    for dataset in SOURCES:
        for split in ('pretrain', 'eval'):
            ix = (data['dataset'] == dataset) & (data['split'] == split)
            ok = ix & np.isfinite(data['target'])
            yield dict(dataset=dataset, split=split, total=ix.sum(), valid=ok.sum(),
                       undefined=ix.sum()-ok.sum(), mice=len(set(data['subject_uid'][ok])),
                       sessions=len(set(data['session_uid'][ok])), probes=len(set(data['probe_uid'][ok])),
                       mean_coupling=data['target'][ok].mean(), sd_coupling=data['target'][ok].std(),
                       median_peers=np.median(data['peers'][ok]), median_hz=np.median(data['firing_rate_hz'][ok]))


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json
    from scripts import plot_joint_coupling
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--store', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--targets', required=True)
    selection = p.add_mutually_exclusive_group()
    selection.add_argument('--six-vis', action='store_true',
                           help='Fit and score the six visual areas in all three datasets.')
    selection.add_argument('--allen-vis-ibl-cosmos', type=Path, metavar='ALLEN_TREE',
                           help='Use six visual areas for Allen and pool the ten Cosmos regions for IBL.')
    args = p.parse_args()
    store = ArtifactStore(args.store)
    recipe = dict(analysis='transfer_joint_population_coupling', run='gy8rikh7', epoch=41, steps=149978,
                  collection=CID, checkpoint=CKPT, targets=args.targets, order=SOURCES,
                  features='unit_mean (256), pooled valid source pretrain units, source-only StandardScaler',
                  probe='OLS with intercept per source, frozen on all eval animals, no clipping',
                  score='mean per-mouse Spearman rho across neurons, equal weights for mice',
                  uncertainty='paired percentile bootstrap of target mice, conditional on fitted probes',
                  secondary='mouse-mean Pearson, MAE, signed bias, pooled R2, same-probe concordance at rate ratio <=1.10',
                  draws=DRAWS, bootstrap_seed=SEED, code=file_digest(__file__),
                  plot=file_digest(plot_joint_coupling.__file__), implementation=implementation_stamp())
    regional = args.six_vis or args.allen_vis_ibl_cosmos is not None
    ibl_cosmos, ibl_areas = None, VISUAL_AREAS
    if regional:
        from scripts import coupling_baselines
        recipe.update(population='unchanged, all retained other units on the recording probe',
                      shuffle='exact mean over within-probe permutations of eligible evaluation ranks only',
                      baseline_code=file_digest(coupling_baselines.__file__))
        if args.six_vis:
            recipe.update(readout_areas=VISUAL_AREAS, ibl_layers=LAYERS)
        else:
            from scripts import decode_pretrain_eval_cosmos as cosmos
            ibl_cosmos = cosmos.cosmos_mapping(args.allen_vis_ibl_cosmos)
            ibl_areas = cosmos.CLASSES
            recipe.update(allen_areas=VISUAL_AREAS, ibl_areas=ibl_areas, ibl_pooling='one pooled readout',
                          tree_sha256=file_digest(args.allen_vis_ibl_cosmos), mapping_code=file_digest(cosmos.__file__))
    parents = [dict(kind='collections', id=CID), dict(kind='analyses', id=args.targets)]
    with store.build('analyses', recipe, parents=parents) as (stage, aid):
        if stage:
            data = load_data(args.store, args.targets)
            if regional:
                data = regional_subset(data, ibl_cosmos)
                write_csv(stage / 'areas.csv', list(regional_counts(data, ibl_areas)))
                fit = (data['split'] == 'pretrain') & np.isfinite(data['target'])
                if set(data['area'][fit & (data['dataset'] == 'IBL')]) != set(ibl_areas):
                    raise ValueError('Missing expected IBL training region')
                np.savez_compressed(stage / 'training_units.npz',
                                    **{k: v[fit] for k, v in data.items() if k != 'x'})
            write_csv(stage / 'cohorts.csv', list(counts(data)))
            held, pred, heads = fit_sources(data['x'], data['target'], data['dataset'], data['split'])
            test = {k: v[held] for k, v in data.items() if k != 'x'}
            by_mouse, summary = score(test, pred)
            write_csv(stage / 'mice.csv', by_mouse)
            write_csv(stage / 'transfer.csv', summary)
            np.savez_compressed(stage / 'probes.npz', **heads)
            np.savez_compressed(stage / 'predictions.npz', **test, predictions=pred, sources=SOURCES)
            if regional:
                refs = coupling_baselines.baseline_rows(stage, aid)
                write_csv(stage / 'baselines.csv', list(refs.values()))
                plot_joint_coupling.render(stage, baselines=refs)
            else:
                plot_joint_coupling.render(stage)
            print('Ranks', [heads[s + '_rank'] for s in SOURCES], flush=True)
    finish(store, aid, args.output)
    receipt = args.output / 'eden-artifacts.json'
    data = json.loads(receipt.read_text())
    data['inputs'].append(dict(collectionId='nuclr-art-probe-coupling', versionId=args.targets))
    write_json(receipt, data)


if __name__ == '__main__':
    main()
