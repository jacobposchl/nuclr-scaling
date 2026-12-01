"""Compare four NuCLR variants using verified, already fitted E10 predictions."""
import argparse
from itertools import combinations
import json
import os
from pathlib import Path

from scripts.compare_e10_visual_regions import DATASETS, REGIONS
from scripts.plot_visual_region_decoding_epochs import write_csv

SMALL = '617e9f5ff9ca4190c7e52d36ea8c3dcb352bedb525d35d87b57838bcbfd44c54'
LARGE = 'de4a2ff18b691b2f7682bafd2656940f6570accf50b0c364a31eba29f71efaa4'
MODELS = ('10M single dataset', '10M scaled', '42M wide scaled', '95M wide scaled')
SOURCES = ((SMALL, 'NuCLR 10M single', 256), (SMALL, 'NuCLR 10M scaled', 256),
           (SMALL, 'NuCLR 42M scaled', 512), (LARGE, '95M standard E10', 768))


def combine(store, folder):
    import numpy as np
    from sklearn.metrics import balanced_accuracy_score
    from src.artifacts.brain_region_decoding import paired_animal_bootstrap
    from src.artifacts.store import write_json

    source_results = {aid: json.loads((store.path('analyses', aid) / 'results.json').read_text())
                      for aid in (SMALL, LARGE)}
    results = []
    for dataset in DATASETS:
        prior = {aid: next(r for r in rows if r['dataset'] == dataset) for aid, rows in source_results.items()}
        for field in ('cohort_identity', 'pooling_identity'):
            if prior[SMALL][field] != prior[LARGE][field]:
                raise ValueError(f'Different evaluation cohort or pooling: {dataset}, {field}')
        with np.load(store.path('analyses', SMALL) / dataset / 'predictions.npz', allow_pickle=False) as small, \
                np.load(store.path('analyses', LARGE) / dataset / 'predictions.npz', allow_pickle=False) as large:
            for key in ('unit_uid', 'labels', 'animal', 'folds', 'regions'):
                np.testing.assert_array_equal(small[key], large[key])
            # Both shared controls must reproduce exactly, not only their average scores.
            for old, new in [('NuCLR 10M scaled', '10M original E10'), ('NuCLR 42M scaled', '42M original E10')]:
                i, j = list(small['model_names']).index(old), list(large['model_names']).index(new)
                np.testing.assert_array_equal(small[f'model_{i}_predictions'], large[f'model_{j}_predictions'])
            arrays = {key: small[key].copy() for key in ('unit_uid', 'labels', 'animal', 'folds', 'regions')}
            arrays['model_names'] = np.array(MODELS)
            metrics, recalls, predictions = [], [], []
            for number, (model, (aid, original_name, dimensions)) in enumerate(zip(MODELS, SOURCES)):
                source = small if aid == SMALL else large
                i = list(source['model_names']).index(original_name)
                prediction = source[f'model_{i}_predictions'].copy()
                metric = next(r for r in prior[aid]['metrics'] if r['model'] == original_name)
                assert metric['epoch'] == 10 and metric['dimensions'] == dimensions
                assert abs(balanced_accuracy_score(arrays['labels'], prediction) - metric['balanced_accuracy']) < 1e-12
                metrics.append(dict(metric, model=model, source_analysis=aid, source_model=original_name))
                recalls.extend(dict(r, model=model) for r in prior[aid]['recalls'] if r['model'] == original_name)
                predictions.append(prediction)
                arrays[f'model_{number}_predictions'] = prediction
        differences = []
        for i, j in combinations(range(len(MODELS)), 2):
            low, high = paired_animal_bootstrap(arrays['labels'], arrays['animal'], predictions[i], predictions[j])
            differences.append(dict(dataset=dataset, baseline=MODELS[i], candidate=MODELS[j],
                balanced_accuracy_difference=metrics[j]['balanced_accuracy'] - metrics[i]['balanced_accuracy'],
                bootstrap_low=float(low), bootstrap_high=float(high)))
        output = folder / dataset
        output.mkdir()
        np.savez_compressed(output / 'predictions.npz', **arrays)
        result = dict(dataset=dataset, metrics=metrics, recalls=recalls, differences=differences,
                      cohort_identity=prior[SMALL]['cohort_identity'], pooling_identity=prior[SMALL]['pooling_identity'])
        write_json(output / 'index.json', result)
        results.append(result)
    return results


def render(folder, results):
    import matplotlib.pyplot as plt
    import numpy as np

    colors = ['#98a5b4', '#3476b5', '#d07830', '#c43c47']
    ticks = ['10M\nsingle dataset', '10M\nscaled', '42M wide\nscaled', '95M wide\nscaled']
    names = ['Allen Visual Behavior', 'Allen Visual Coding', 'IBL']
    fig, axes = plt.subplots(1, 3, figsize=(15, 6.2), sharey=True)
    fig.subplots_adjust(left=.065, right=.99, bottom=.29, top=.80, wspace=.12)
    for ax, dataset, title in zip(axes, DATASETS, names):
        rows = next(r['metrics'] for r in results if r['dataset'] == dataset)
        scores = np.array([r['balanced_accuracy'] for r in rows]) * 100
        ax.bar(range(4), scores, color=colors, width=.66)
        for i, row in enumerate(rows):
            low, high = row['bootstrap_low']*100, row['bootstrap_high']*100
            ax.vlines(i, low, high, color='#242424', linewidth=1.2)
            ax.hlines([low, high], i-.075, i+.075, color='#242424', linewidth=1.2)
            ax.text(i, high+1.7, f'{scores[i]:.1f}%', ha='center', fontsize=10.5)
        ax.axhline(100/6, color='#777777', linestyle='--', linewidth=1)
        ax.set(title=f"{title}\n{rows[0]['neurons']:,} neurons · {rows[0]['animals']} animals",
               xticks=range(4), xticklabels=ticks, ylim=(0, 104))
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=.18)
        ax.set_axisbelow(True)
        ax.tick_params(axis='x', length=0, labelsize=10)
    axes[0].set_ylabel('Held-out-animal balanced accuracy (%)')
    fig.suptitle('NuCLR region decoding at epoch 10\nSingle-dataset 10M vs. scaled 10M, 42M wide and 95M wide',
                 fontsize=17, y=.98)
    fig.text(.5, .075,
             'Scaled: pretrained on VB + VC + IBL. Single dataset: pretrained on the evaluated dataset only. All use standard sampling.\n'
             'Six shared visual regions; identical neurons and five animal folds within each dataset. Chance: 16.7%. Bars: 95% animal-bootstrap intervals.\n'
             'Epoch matching does not match training compute or learning-rate schedules; embedding widths are 256 / 256 / 512 / 768.\n'
             'Animal holdout applies to decoder fitting; encoders saw these animals. IBL VISal has only three animals.',
             ha='center', fontsize=9, linespacing=1.55)
    for extension in ('png', 'pdf', 'svg'):
        fig.savefig(folder / f'e10_four_nuclr_sizes.{extension}', dpi=220, facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        raise RuntimeError('Use an existing compute allocation')
    import matplotlib
    matplotlib.use('Agg')
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json
    store = ArtifactStore(args.store)
    args.work.mkdir(parents=True, exist_ok=True)
    for aid in (SMALL, LARGE):
        store.read('analyses', aid)
    recipe = dict(operation='e10_four_nuclr_sizes_verified_oof_comparison_v1', epochs=[10], models=list(MODELS),
                  sources=[dict(analysis=aid, model=model, dimensions=dim) for aid, model, dim in SOURCES],
                  regions=list(REGIONS), sampling='standard',
                  evaluation='reuse_verified_five_animal_fold_shrinkage_LDA_predictions_no_refitting',
                  validation='exact_cohort_pooling_labels_animals_folds_and_both_shared_control_predictions',
                  uncertainty='2000_paired_animal_bootstrap_draws_fixed_predictions',
                  implementation=implementation_stamp(), script=file_digest(Path(__file__)),
                  caveats='Epochs do not match training compute or LR schedules; native embedding widths change decoder capacity. '
                          'Decoder-held-out animals were seen by encoders. IBL VISal has three animals. '
                          '95M uses validated fused BF16 inference; prior controls use eager BF16. '
                          'Bootstrap intervals exclude encoder-seed and probe-refit uncertainty.')
    parents = [dict(kind='analyses', id=aid) for aid in (SMALL, LARGE)]
    with store.build('analyses', recipe, 'E10 NuCLR: single dataset versus scaled 10M, 42M wide and 95M wide', parents) as (stage, aid):
        if stage is not None:
            results = combine(store, stage)
            for name in ('metrics', 'recalls', 'differences'):
                write_csv(stage / f'{name}.csv', [row for result in results for row in result[name]])
            write_json(stage / 'results.json', results)
            render(stage, results)
            write_json(stage / 'index.json', dict(primary_plot='e10_four_nuclr_sizes.png', epoch=10,
                       exact_cohort_and_control_prediction_checks_passed=True, caveats=recipe['caveats']))
    result = dict(analysis_id=aid, directory=str(store.path('analyses', aid)))
    write_json(args.work / 'completed.json', result)
    print('COMPARISON_COMPLETE', json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
