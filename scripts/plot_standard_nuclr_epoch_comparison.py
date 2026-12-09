"""Render saved six-region decoding metrics; no model fitting or embedding reads."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.publish_output import publish_output


SOURCE_ID = 'de4a2ff18b691b2f7682bafd2656940f6570accf50b0c364a31eba29f71efaa4'
EPOCHS = (5, 10, 20)
REGIONS = ('VISal', 'VISam', 'VISl', 'VISp', 'VISpm', 'VISrl')
DATASETS = (
    ('allen_visual_behavior', 'Allen Visual Behavior (VB)'),
    ('allen_visual_coding', 'Allen Visual Coding (VC)'),
    ('ibl_brain_wide_bench_2026', 'IBL'),
)
MODELS = (
    ('10M original', '10M scaled', 256, '#237c91', 'o'),
    ('42M original', '42M wide', 512, '#d47b27', 's'),
    ('95M standard', '95M wide', 768, '#8454ad', '^'),
)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    assert source.name == SOURCE_ID
    manifest = json.loads((source / 'manifest.json').read_text())
    recipe = manifest['recipe']
    assert tuple(recipe['epochs']) == EPOCHS
    assert tuple(recipe['regions']) == REGIONS
    assert json.loads((source / 'index.json').read_text())['previous_control_predictions_reproduced']
    for name in ('metrics.csv', 'results.json'):
        assert hashlib.sha256((source / name).read_bytes()).hexdigest() == manifest['files'][name]
    with (source / 'metrics.csv').open(newline='') as handle:
        source_rows = list(csv.DictReader(handle))
    source_results = json.loads((source / 'results.json').read_text())
    rows = []
    for dataset, _ in DATASETS:
        matched = next(r for r in source_results if r['dataset'] == dataset)
        for source_name, label, dimensions, _, _ in MODELS:
            for epoch in EPOCHS:
                matches = [r for r in source_rows if r['dataset'] == dataset
                           and r['model'] == f'{source_name} E{epoch}' and int(r['epoch']) == epoch]
                assert len(matches) == 1
                row = matches[0]
                saved = next(r for r in matched['metrics'] if r['model'] == row['model'])
                assert int(row['dimensions']) == dimensions and int(row['regions']) == 6
                for field in ('balanced_accuracy', 'bootstrap_low', 'bootstrap_high', 'chance'):
                    assert float(row[field]) == saved[field]
                rows.append(dict(row, model=label, source_model=row['model']))
        for field in ('neurons', 'animals', 'regions', 'chance'):
            assert len({r[field] for r in rows if r['dataset'] == dataset}) == 1
    assert len(rows) == 27
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'metrics.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 11,
        'axes.labelcolor': '#283446', 'text.color': '#283446',
        'xtick.color': '#526174', 'ytick.color': '#526174',
        'axes.edgecolor': '#b7c1ce', 'svg.fonttype': 'none',
        'pdf.fonttype': 42,
    })
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 6.7), sharey=True)
    fig.subplots_adjust(left=.072, right=.985, bottom=.245, top=.72, wspace=.13)
    for ax, (dataset, title) in zip(axes, DATASETS):
        data = [r for r in rows if r['dataset'] == dataset]
        for _, label, _, color, marker in MODELS:
            selected = [r for r in data if r['model'] == label]
            assert [int(r['epoch']) for r in selected] == list(EPOCHS)
            y = [100 * float(r['balanced_accuracy']) for r in selected]
            low = [100 * float(r['bootstrap_low']) for r in selected]
            high = [100 * float(r['bootstrap_high']) for r in selected]
            ax.fill_between(EPOCHS, low, high, color=color, alpha=.11, linewidth=0)
            ax.plot(EPOCHS, y, color=color, marker=marker, markersize=7,
                    linewidth=2.4, markeredgecolor='white', markeredgewidth=.7, label=label)
        ax.axhline(100 / 6, color='#87909a', linestyle=(0, (4, 4)), linewidth=1.1)
        ax.set(xlim=(3.5, 21.5), ylim=(0, 100), xticks=EPOCHS,
               yticks=[0, 20, 40, 60, 80, 100], xlabel='Pretraining epoch')
        ax.set_title(title, fontsize=13, fontweight='bold', pad=31)
        ax.text(.5, 1.035,
                f"{int(data[0]['neurons']):,} neurons · {int(data[0]['animals'])} animals",
                transform=ax.transAxes, ha='center', color='#637083', fontsize=10.5)
        ax.grid(axis='y', color='#e5eaf0', linewidth=.8)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(length=3)
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    axes[0].set_ylabel('Brain-region decoding · balanced accuracy', labelpad=12)
    axes[-1].text(21.1, 100 / 6 + 2, 'Chance: 16.7%', ha='right', fontsize=9, color='#727e8c')
    fig.text(.072, .955, 'Brain-region decoding across pretraining', fontsize=23, fontweight='bold')
    fig.text(.072, .904,
             'Six shared visual regions · all models pretrained on VB + VC + IBL with standard sampling',
             fontsize=12.5, color='#637083')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='center', bbox_to_anchor=(.525, .845), ncol=3,
               frameon=False, fontsize=12, columnspacing=3.2, handlelength=2.8)
    fig.text(.072, .151,
             'VISal · VISam · VISl · VISp · VISpm · VISrl', fontsize=11.5, fontweight='bold')
    fig.text(.072, .111,
             'Five animal folds; same neurons and splits across models and epochs within each dataset. '
             'Shading: 95% animal-bootstrap intervals.', fontsize=10, color='#637083')
    fig.text(.072, .075,
             'Animals are held out from decoder fitting, but were included in encoder pretraining. '
             'IBL VISal is represented by only three animals.', fontsize=10, color='#637083')
    fig.text(.072, .039,
             'Linear decoder: shrinkage LDA. Embedding widths: 256 / 512 / 768. '
             'Matching epochs does not match training compute.', fontsize=10, color='#637083')
    for suffix in ('png', 'svg', 'pdf'):
        fig.savefig(output / f'shared_six_regions_epochs_5_10_20.{suffix}', dpi=200, facecolor='white')
    plt.close(fig)
    provenance = dict(
        source_analysis=SOURCE_ID, source_directory=str(source),
        source_files_sha256={name: hashlib.sha256((source / name).read_bytes()).hexdigest()
                             for name in ('metrics.csv', 'results.json', 'manifest.json')},
        operation='render_existing_verified_metrics_without_refitting', epochs=EPOCHS,
        regions=REGIONS, models=[m[1] for m in MODELS], pretraining_sampling='standard',
        probe=recipe['probe'], validation=recipe['validation'], uncertainty=recipe['uncertainty'],
        cohorts=[{k: r[k] for k in ('dataset', 'cohort_identity', 'pooling_identity')}
                 for r in source_results],
        caveats=['Decoder-held-out animals were included in encoder pretraining.',
                 'Embedding dimension differs between models; epoch matching does not match compute.',
                 'IBL VISal has three animals; its six-region estimates have substantial uncertainty.',
                 'Intervals use fixed predictions and exclude encoder-seed and decoder-refit uncertainty.',
                 '95M uses validated fused BF16 inference; earlier models used eager BF16.'],
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    (output / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    output = publish_output(output, 'plot_standard_nuclr_epoch_comparison', artifact_root=source.parents[1],
                            parents=[dict(kind='analyses', id=SOURCE_ID)])
    print(json.dumps({'output': str(output), 'points': len(rows), 'source_analysis': SOURCE_ID}))


if __name__ == '__main__':
    main()
