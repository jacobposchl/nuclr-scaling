"""Combine verified saved probe results and plot checkpoint epoch comparisons."""

import argparse
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis', type=Path, action='append', required=True,
                        help='Saved probe analysis; repeat to combine checkpoint coverage')
    parser.add_argument('--baseline-analysis', type=Path)
    parser.add_argument('--matching-dataset-only', action='store_true',
                        help='Show each single-dataset model only on its matching cohort panel')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.matching_dataset_only and args.baseline_analysis:
        parser.error('Choose per-dataset epoch curves or fixed E10 baselines')
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    import pandas as pd
    import numpy as np
    from sklearn.metrics import balanced_accuracy_score
    from src.artifacts.probe_epoch_comparison import render_epoch_comparison
    from src.artifacts.store import ArtifactStore

    sources = [path.resolve(strict=True) for path in args.analysis]
    reference = args.baseline_analysis.resolve(strict=True) if args.baseline_analysis else None
    paths = list(dict.fromkeys(sources + ([reference] if reference else [])))
    recipes = [ArtifactStore(path.parent.parent).read('analyses', path.name)['recipe']
               for path in paths]
    for recipe in recipes[1:]:
        for field in ('metadata_identity', 'annotations', 'atlas_files', 'probe', 'validation',
                      'selection', 'cell_types', 'representation'):
            if recipes[0][field] != recipe[field]:
                raise ValueError(f'Analysis protocol differs: {field}')
        for package in ('numpy', 'scikit-learn'):
            if recipes[0]['implementation']['packages'][package] != recipe['implementation']['packages'][package]:
                raise ValueError(f'Analysis numerical package differs: {package}')

    entries, scores, predictions = {}, {}, {}
    identity_columns = ['unit_uid', 'animal', 'dataset', 'source_region', 'true_label', 'fold']
    baseline_metrics = []
    for source, recipe in zip(paths, recipes):
        is_baseline = reference is not None and source == reference and source not in sources
        if not is_baseline:
            for entry in recipe['models']:
                key = (entry['variant'], int(entry['epoch']))
                if key in entries and entries[key]['collection_id'] != entry['collection_id']:
                    raise ValueError(f'Conflicting embedding collections: {key}')
                entries[key] = entry
        table = pd.read_csv(source / 'metrics.csv')
        for (task, cohort), group in table.groupby(['task', 'cohort']):
            filename = f'{task}_{cohort}'.replace(' + ', '_plus_') + '.csv'
            frame = pd.read_csv(source / 'predictions' / filename)
            if filename in predictions:
                previous = predictions[filename]
                pd.testing.assert_frame_equal(frame[identity_columns], previous[identity_columns], obj=filename)
                shared = sorted(set(frame.columns) & set(previous.columns))
                pd.testing.assert_frame_equal(frame[shared], previous[shared], obj=filename)
                predictions[filename] = previous.join(frame[frame.columns.difference(previous.columns)])
            else:
                predictions[filename] = frame
            for row in group.to_dict('records'):
                measured = balanced_accuracy_score(frame['true_label'], frame[row['model']])
                if not np.isclose(measured, row['balanced_accuracy'], rtol=0, atol=1e-12):
                    raise ValueError(f'Saved score disagrees with predictions: {row["model"]}/{filename}')
                if source == reference and cohort in ('VB', 'VC', 'IBL') and row['model'] == f'10M {cohort} E10':
                    baseline_metrics.append(row)
                if not is_baseline:
                    key = (task, cohort, row['model'])
                    if key in scores and scores[key] != row:
                        raise ValueError(f'Conflicting saved metrics: {key}')
                    scores[key] = row
    if reference:
        expected = {('brain_region', c) for c in ('VB', 'VC', 'IBL')} | {
            ('cell_type', c) for c in ('VB', 'VC')}
        if len(baseline_metrics) != 5 or {(r['task'], r['cohort']) for r in baseline_metrics} != expected:
            raise ValueError('Expected five matching per-dataset E10 baseline scores')

    output = args.output.resolve()
    if any(output.is_relative_to(path.parent) for path in paths):
        raise ValueError('Save rendered plots outside the immutable analyses directory')
    output.mkdir(parents=True, exist_ok=True)
    metrics = list(scores.values())
    pd.DataFrame(metrics).to_csv(output / 'metrics.csv', index=False)
    render_epoch_comparison(output, metrics, list(entries.values()), baseline_metrics,
                            matching_dataset_only=args.matching_dataset_only)
    print(f'Verified {len(entries)} checkpoints against saved held-out predictions')
    print(f'Saved brain-region and cell-type epoch plots to {output}')


if __name__ == '__main__':
    main()
