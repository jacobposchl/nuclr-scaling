"""Independently reconstruct saved predictions, metrics, and removal projections."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits


def validate(folder):
    metrics = pd.read_csv(folder / 'metrics.csv')
    classes = pd.read_csv(folder / 'per_class.csv')
    cohort = pd.read_csv(folder / 'cohorts/neurons.csv')
    recipe = json.loads((folder / 'recipe.json').read_text())
    regions = set(recipe['config']['regions'])
    if regions != {'VISp', 'VISal', 'VISam', 'VISl', 'VISpm', 'VISrl'}:
        raise ValueError('The requested six shared regions must be configured')
    if not cohort.region.isin(regions).all():
        raise ValueError('An excluded region entered the analysis')
    for (_, _), group in cohort.groupby(['dataset', 'task']):
        train = group[group.split == 'pretrain']
        test = group[group.split == 'eval']
        assert not set(train.animal) & set(test.animal)
        assert not set(train.unit_uid) & set(test.unit_uid)
        assert group.unit_uid.is_unique
        assert set(train.region) == set(test.region) == regions
    fitted = 0
    for short in ['VB', 'VC']:
        folds = pd.read_csv(folder / 'cohorts' / f'{short}_tuning_folds.csv')
        assert folds.groupby('animal').fold.nunique().max() == 1
        expected = cohort.query('dataset == @short and task == "cell_type" and split == "pretrain"')
        np.testing.assert_array_equal(folds.unit_uid, expected.unit_uid)
        anchor = np.load(folder / 'cohorts' / f'{short}_E5_head.npz')
        for epoch in sorted(metrics.query('dataset == @short').epoch.unique()):
            root = folder / 'epochs' / short / f'E{epoch}'
            data = np.load(root / 'cell_data.npz')
            oof = np.load(root / 'tuning_oof.npz')
            candidates = pd.read_csv(root / 'tuning_candidates.csv')
            np.testing.assert_array_equal(oof['folds'], folds.fold)
            np.testing.assert_array_equal(oof['truth'], folds.label)
            for i, candidate in candidates.iterrows():
                predicted = oof['classes'][(oof['logits'][i] + oof['offsets'][i]).argmax(1)]
                bacc = np.mean([np.mean(predicted[oof['truth'] == c] == c) for c in oof['classes']])
                np.testing.assert_allclose(bacc, candidate.oof_balanced_accuracy, atol=1e-12)
            best = candidates.oof_balanced_accuracy.max()
            tied = candidates[np.isclose(candidates.oof_balanced_accuracy, best, atol=1e-12, rtol=0)]
            chosen = int(tied.C.idxmin())
            assert chosen == int(oof['selected'])
            for row in metrics.query('dataset == @short and epoch == @epoch').itertuples():
                saved = np.load(root / f'{row.task}_{row.method}.npz')
                expected = cohort.query('dataset == @short and task == @row.task and split == "eval"')
                np.testing.assert_array_equal(saved['unit_uid'], expected.unit_uid)
                np.testing.assert_array_equal(saved['truth'], expected.label)
                if row.task == 'cell_type':
                    raw = data['query'] @ saved['coef'].T + saved['intercept']
                    scores = np.column_stack([np.zeros(len(raw)), raw[:, 0]]) if len(saved['classes']) == 2 else raw
                    scores += saved['offsets']
                    np.testing.assert_allclose(scores, saved['scores'], atol=1e-10, rtol=1e-9)
                    if row.method == 'E5_fixed':
                        np.testing.assert_array_equal(saved['coef'], anchor['coef'])
                        np.testing.assert_array_equal(saved['intercept'], anchor['intercept'])
                    if row.method == 'tuned':
                        np.testing.assert_array_equal(saved['offsets'], oof['offsets'][chosen])
                else:
                    np.testing.assert_array_equal(saved['classes'], sorted(regions))
                    assert set(saved['truth']) == regions
                prediction = saved['classes'][saved['scores'].argmax(1)]
                np.testing.assert_array_equal(prediction, saved['prediction'])
                present = np.unique(saved['truth'])
                bacc = np.mean([np.mean(prediction[saved['truth'] == c] == c) for c in present])
                np.testing.assert_allclose(bacc, row.balanced_accuracy, atol=1e-12)
                np.testing.assert_allclose(f1_score(saved['truth'], prediction, labels=present,
                    average='macro', zero_division=0), row.macro_f1, atol=1e-12)
                records = classes.query('dataset == @short and epoch == @epoch and task == @row.task and method == @row.method')
                for r in records.itertuples():
                    np.testing.assert_allclose(f1_score(saved['truth'] == r.cell_type,
                        prediction == r.cell_type, zero_division=0), r.f1, atol=1e-12)
                fitted += 1
    removals = pd.read_csv(folder / 'direction_removal.csv')
    for short in ['VB', 'VC']:
        available = metrics.loc[metrics.dataset == short, 'epoch']
        expected = {int(available.max()) if e == 'last' else e for e in recipe['config']['removal_epochs']}
        assert set(removals.loc[removals.dataset == short, 'epoch']) == expected
    assert not removals.duplicated(['dataset', 'epoch', 'directions_removed']).any()
    states, tuned_states = 0, 0
    for (short, epoch), group in removals.groupby(['dataset', 'epoch']):
        group = group.sort_values('directions_removed')
        root = folder / 'removal' / short / f'E{epoch}'
        data = np.load(folder / 'epochs' / short / f'E{epoch}' / 'cell_data.npz')
        folds = pd.read_csv(folder / 'cohorts' / f'{short}_tuning_folds.csv')
        baseline = np.load(folder / 'epochs' / short / f'E{epoch}' / 'cell_type_tuned.npz')
        all_directions = np.load(root / 'removed_directions.npy')
        limit = recipe['config']['removal_directions']
        assert len(all_directions) == limit
        assert group.directions_removed.iloc[0] == 0
        assert group.directions_removed.iloc[-1] == limit
        increments = group.directions_removed.diff().dropna()
        assert increments.between(1, len(np.unique(data['train_y'])) - 1).all()
        np.testing.assert_allclose(all_directions @ all_directions.T, np.eye(len(all_directions)), atol=1e-9)
        previous = None
        for row in group.itertuples():
            count = row.directions_removed
            predictions = np.load(root / f'removal_{count:03d}_predictions.npz')
            np.testing.assert_array_equal(predictions['truth'], data['truth'])
            np.testing.assert_array_equal(predictions['animals'], data['animals'])
            bacc = np.mean([np.mean(predictions['prediction'][data['truth'] == c] == c)
                            for c in np.unique(data['truth'])])
            np.testing.assert_allclose(bacc, row.balanced_accuracy, atol=1e-12)
            basis = np.zeros((data['query'].shape[1], 0))
            if row.remaining_dimensions:
                saved = np.load(root / f'removal_{count:03d}_head.npz')
                basis = saved['basis']
                assert basis.shape == (data['query'].shape[1], data['query'].shape[1] - count)
                np.testing.assert_allclose(basis.T @ basis, np.eye(basis.shape[1]), atol=1e-9)
                np.testing.assert_allclose(all_directions[:count] @ basis, 0, atol=1e-9)
                raw = data['query'] @ basis @ saved['coef'].T + saved['intercept']
                scores = np.column_stack([np.zeros(len(raw)), raw[:, 0]]) if len(saved['classes']) == 2 else raw
                indices = (scores + saved['offsets']).argmax(1)
                np.testing.assert_array_equal(saved['classes'][indices], predictions['prediction'])
                tuning = np.load(root / f'removal_{count:03d}_tuning.npz')
                np.testing.assert_array_equal(tuning['truth'], folds.label)
                np.testing.assert_array_equal(tuning['folds'], folds.fold)
                objectives = []
                for i in range(len(tuning['penalties'])):
                    pred = tuning['classes'][(tuning['logits'][i] + tuning['offsets'][i]).argmax(1)]
                    objectives.append(np.mean([np.mean(pred[tuning['truth'] == c] == c)
                                               for c in tuning['classes']]))
                np.testing.assert_allclose(objectives, tuning['candidate_balanced_accuracy'], atol=1e-12)
                tied = np.flatnonzero(np.isclose(objectives, max(objectives), atol=1e-12, rtol=0))
                selected = min(tied, key=lambda i: tuning['penalties'][i])
                assert selected == int(tuning['selected'])
                assert float(saved['selected_C']) == row.selected_C == tuning['penalties'][selected]
                np.testing.assert_array_equal(saved['offsets'], tuning['offsets'][selected])
                if count == 0:
                    np.testing.assert_array_equal(predictions['prediction'], baseline['prediction'])
                    np.testing.assert_allclose(saved['coef'], baseline['coef'], atol=1e-10)
                    np.testing.assert_allclose(saved['offsets'], baseline['offsets'], atol=1e-10)
                if previous is not None:
                    weights = previous['coef'] if len(saved['classes']) == 2 else previous['coef'] - previous['coef'].mean(0)
                    _, singular, vectors = np.linalg.svd(weights, full_matrices=False)
                    rank = int(np.sum(singular > singular[0] * 1e-10))
                    previous_count = data['query'].shape[1] - previous['basis'].shape[1]
                    step = min(rank, limit - previous_count)
                    assert count - previous_count == step
                    np.testing.assert_allclose(vectors[:step] @ previous['basis'].T @ basis, 0, atol=1e-9)
                previous = dict(saved)
                tuned_states += 1
            for split, key in [('pretrain', 'training'), ('eval', 'query')]:
                x = data[key] - data[key].mean(0)
                retained = np.sum((x @ basis) ** 2) / np.sum(x ** 2)
                np.testing.assert_allclose(retained, getattr(row, split + '_variance_retained'), atol=1e-10)
            states += 1
        assert (group.pretrain_variance_retained.diff().dropna() <= 1e-10).all()
        assert (group.eval_variance_retained.diff().dropna() <= 1e-10).all()
    assert fitted == 5 * len(recipe['entries'])
    assert len(list((folder / 'figures').glob('*.png'))) == 6
    return dict(prediction_and_metric_archives=fitted, reconstructed_removal_states=states,
                regions=sorted(regions), animal_splits_verified=True, OOF_selections_verified=True,
                frozen_heads_verified=True, tuned_removal_selections_verified=tuned_states, figures=6)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        print(json.dumps(validate(args.folder), indent=2))
