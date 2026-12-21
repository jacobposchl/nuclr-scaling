"""Replot E41 scores with exact permutation baselines, using the saved evaluation rows."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def mouse_moments(values, probes):
    """Rank within mouse first. The prediction vectors stay fixed in both nulls."""
    ranks = pd.DataFrame(values).rank(method='average').to_numpy(copy=True)
    ranks -= ranks.mean(axis=0)
    norm = np.linalg.norm(ranks, axis=0)
    if len(ranks) < 2 or np.any(norm == 0) or not np.isfinite(norm).all():
        raise ValueError('Each mouse needs varying targets and predictions')
    ranks /= norm
    target, forecasts = ranks[:, 0], ranks[:, 1:]
    observed = target @ forecasts
    # Under random permutation, each centered target rank has expectation zero.
    # For unit-norm centered vectors the variance of the dot product is 1/(n-1).
    random_var = 1 / (len(ranks) - 1)
    # Within each recording probe replace each target rank by its expectation
    # across permutations. Center inside each block only for its variance.
    mean, var = np.zeros_like(observed), np.zeros_like(observed)
    for probe in np.unique(probes):
        group = ranks[probes == probe]
        mean += group[:, 0].mean() * group[:, 1:].sum(axis=0)
        if len(group) > 1:
            ss = np.sum((group - group.mean(axis=0)) ** 2, axis=0)
            var += ss[0] * ss[1:] / (len(group) - 1)
    return observed, random_var, mean, var


def baselines(folder):
    manifest = json.loads((folder / 'manifest.json').read_text())
    for name in ('predictions.npz', 'transfer.csv', 'mice.csv'):
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != manifest['files'][name]:
            raise ValueError(f'Saved results changed in {name}')
    return baseline_rows(folder, manifest['id'])


def baseline_rows(folder, analysis_id):
    """Compute references in the same cohort used for the saved predictions."""
    with np.load(folder / 'predictions.npz') as f:
        z = dict(f)
    if set(z['split']) != {'eval'} or len(set(z['unit_uid'])) != len(z['target']):
        raise ValueError('Expected unique evaluation units')
    sources = list(z['sources'])
    mice = pd.read_csv(folder / 'mice.csv').set_index(['target', 'animal', 'source'])
    original = pd.read_csv(folder / 'transfer.csv').set_index(['target', 'source'])
    rows = {}
    for dataset in sources:
        sel = z['dataset'] == dataset
        animals = np.unique(z['subject_uid'][sel])
        moments = []
        for animal in animals:
            mask = sel & (z['subject_uid'] == animal)
            values = np.column_stack((z['target'][mask], z['predictions'][mask]))
            moments.append(mouse_moments(values, z['probe_uid'][mask]))
            np.testing.assert_allclose(moments[-1][0], [mice.loc[(dataset, animal, s), 'rho']
                                                       for s in sources], atol=1e-12, rtol=0)
        obs, null_var, block_mean, block_var = map(np.array, zip(*moments))
        # The mice are shuffled independently and their correlations averaged equally.
        sd = np.sqrt(null_var.sum()) / len(animals)
        within_sd = np.sqrt(block_var.sum(axis=0)) / len(animals)
        for j, source in enumerate(sources):
            score = obs[:, j].mean()
            np.testing.assert_allclose(score, original.loc[(dataset, source), 'rho'], atol=1e-12, rtol=0)
            reference = original.loc[(dataset, dataset), 'rho']
            rows[dataset, source] = dict(target=dataset, source=source, mice=len(animals),
                neurons=int(sel.sum()), rho=score, random_mean=0., random_sd=sd,
                same_probe_mean=block_mean[:, j].mean(), same_probe_sd=within_sd[j],
                within_dataset_rho=reference, ratio_to_within=score / reference, parent=analysis_id)
    return rows


if __name__ == '__main__':
    from scripts.plot_joint_coupling import render
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path, help='Saved E41 transfer analysis')
    p.add_argument('output', type=Path, help='Separate figure directory')
    args = p.parse_args()
    rows = baselines(args.folder)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'baselines.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(next(iter(rows.values()))))
        writer.writeheader()
        writer.writerows(rows.values())
    render(args.folder, baselines=rows, output=args.output)
