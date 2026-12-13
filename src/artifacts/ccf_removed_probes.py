"""Matched VC checkpoint evaluations after removing continuous CCF readouts."""

from collections import Counter
import csv
from pathlib import Path
from urllib.parse import unquote

import numpy as np

from src.datasets.ccf_coordinates import ALLEN_FIELDS, CONVENTION, standardize
from .brain_region_decoding import beryl_gray_mapping, region_cohorts
from .ccf_coordinates import read_vc_metadata
from .collections import load_unit_means
from .embedding_overview import add_coding_labels
from .rate_variant_comparison import matched_order
from .region_removed_probes import COLORS, describe_geometry, evaluate_remaining, fit_heldout_removal
from .store import ArtifactStore, file_digest, implementation_stamp, write_json
from .vc_cell_type_decoding import cell_type_cohort
from .vc_region_decoding import verify_pooling


REPRESENTATIONS = ('original', 'ccf_removed', 'random_removed')


def match_vc_coordinates(rows, annotations_path):
    """Join verified coordinates by exact session/unit, checking probe and channel."""
    annotations, _ = read_vc_metadata(annotations_path)
    raw = np.full((len(rows), 3), np.nan)
    for i, row in enumerate(rows):
        if row['dataset_id'] != 'allen_visual_coding':
            raise ValueError('CCF removal expects VC neurons only')
        local = unquote(row['unit_uid'].rsplit('/', 1)[-1]).split('/')
        if len(local) not in (1, 3) or not all(part.isdigit() for part in local):
            raise ValueError('Unexpected VC neuron identifier')
        annotation = annotations.get(local[-1])
        if annotation is None:
            raise ValueError(f"Missing VC annotation: {row['unit_uid']}")
        probe = unquote(row['probe_uid'].rsplit('/', 1)[-1])
        if (annotation['session_id'] != unquote(row['session_uid'].rsplit('/', 1)[-1])
                or annotation['probe_id'] != probe
                or annotation['ecephys_structure_acronym'] != row['brain_region']
                or (len(local) == 3 and (local[0] != probe
                    or int(local[1]) != int(annotation['probe_channel_number'])))):
            raise ValueError(f"CCF identity mismatch: {row['unit_uid']}")
        raw[i] = [float(annotation[field]) if annotation[field].strip() else np.nan for field in ALLEN_FIELDS]
    metadata = standardize([row['unit_uid'] for row in rows], raw, source='allen')
    usable = metadata.usable()
    coordinates = np.where(usable[:, None], metadata.ccf_apdvml_um, np.nan)
    coverage = [dict(status=reason, neurons=count) for reason, count in sorted(Counter(metadata.reason).items())]
    return coordinates, usable, coverage


def plot_ccf_comparison(path, metrics):
    import matplotlib.pyplot as plt

    epochs = sorted({row['epoch'] for row in metrics})
    names = ['Original', 'CCF\nremoved', 'Random\nremoved']
    fig, axes = plt.subplots(len(epochs), 4, figsize=(20, 4.7 * len(epochs)),
                             layout='constrained', squeeze=False)
    for row_axes, epoch in zip(axes, epochs):
        table = {(row['task'], row['representation']): row for row in metrics if row['epoch'] == epoch}
        for ax, task, title in zip(row_axes[:3], ('brain_region', 'cell_type', 'firing_rate_hz'),
                                   ('Brain region', 'Cell type', 'Firing rate')):
            classification = task != 'firing_rate_hz'
            metric = 'balanced_accuracy' if classification else 'r2'
            scale = 100 if classification else 1
            scores = [table[task, name][metric] * scale for name in REPRESENTATIONS]
            bars = ax.bar(range(3), scores, color=COLORS)
            ax.bar_label(bars, fmt='%.1f' if classification else '%.3f', padding=4)
            ax.set(xticks=range(3), xticklabels=names, title=f'E{epoch} · {title}',
                   ylabel='Balanced accuracy (%)' if classification else 'R²',
                   ylim=(0, 105) if classification else (min(0, min(scores) - .05), 1.05))
            if classification:
                ax.axhline(table[task, 'original']['chance'] * 100, color='#555555', linestyle='--', label='Chance')
                ax.legend(frameon=False)
        ax = row_axes[3]
        low = 0.
        for j, (name, color) in enumerate(zip(REPRESENTATIONS, COLORS)):
            scores = [table[f'ccf_{axis}_um', name]['r2'] for axis in ('ap', 'dv', 'ml')]
            low = min(low, min(scores) - .05)
            bars = ax.bar(np.arange(3) + (j - 1) * .25, scores, width=.25, color=color,
                          label=names[j].replace('\n', ' '))
            ax.bar_label(bars, fmt='%.2f', padding=3, fontsize=8)
        ax.set(xticks=range(3), xticklabels=['AP', 'DV', 'ML'], ylabel='R²',
               title=f'E{epoch} · CCF coordinates', ylim=(low, 1.15))
        ax.axhline(0, color='#555555', linewidth=.8)
        ax.legend(frameon=False, fontsize=8, loc='upper left', ncols=1)
    for ax in axes.flat:
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('NuCLR VC-only · CCF probe removal · held-out animals', fontsize=18)
    fig.savefig(path, dpi=180, facecolor='white')
    plt.close(fig)


def analyze_ccf_removal(config):
    store = ArtifactStore(config['store'])
    annotations = Path(config['labels']).resolve(strict=True)
    atlas = Path(config['atlas_directory']).resolve(strict=True)
    output = Path(config['output']).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f'Choose a fresh output directory: {output}')
    models = []
    for collection in config['collections']:
        source = store.read('collections', collection, verify=False)
        checkpoint = store.read('checkpoints', source['recipe']['checkpoint_id'])
        if checkpoint['recipe']['training']['family'] != 'NuCLR':
            raise ValueError('Expected original NuCLR checkpoints')
        models.append(dict(collection=collection, epoch=checkpoint['recipe']['training']['completed_epochs']))
    if not models or len({m['epoch'] for m in models}) != len(models):
        raise ValueError('Provide one collection per checkpoint epoch')
    models.sort(key=lambda model: model['epoch'])
    for model in models[1:]:
        verify_pooling(store, models[0]['collection'], model['collection'])
    recipe = dict(operation='vc_ccf_probe_removal_v1', models=models, seed=config['seed'],
        annotations=dict(path=str(annotations), sha256=file_digest(annotations)),
        atlas_files={name: file_digest(atlas / name) for name in ('allen_structure_tree.csv', 'beryl.npy')},
        coordinates=CONVENTION, fields=ALLEN_FIELDS,
        removal='OLS embeddings -> AP/DV/ML, with intercept. Project embeddings into coefficient nullspace; no centering across target axes, no embedding rescaling.',
        fit_cohort='All positive-rate VC neurons with finite, nonzero, in-bounds CCF triplets; all test-animal neurons excluded.',
        evaluation='Region/cell/rate cohorts and five stratified animal folds match prior analysis, including neurons without CCF. Coordinate evaluation uses five GroupKFold animal splits on valid positive-rate neurons.',
        probes='Fresh equal-prior auto-shrinkage LDA for region and cell type; OLS for each CCF axis and raw firing rate',
        control='One random subspace per fold, matched removed rank, seed+fold',
        geometry='Descriptive full-cohort removal; variance measured on the original supported-region cohort for comparison with region removal',
        uncertainty='2000 paired animal-bootstrap draws for classification differences conditional on fixed OOF predictions',
        implementation=implementation_stamp())
    with store.build('analyses', recipe, 'VC E5/E10 CCF-probe removal',
                     [dict(kind='collections', id=m['collection']) for m in models]) as (stage, aid):
        if stage is not None:
            combined = {name: [] for name in ('metrics', 'fold_metrics', 'paired_differences', 'geometry', 'spectrum')}
            reference, prediction_identity = None, None
            for model in models:
                epoch = model['epoch']
                print(f'Epoch {epoch}: loading VC embeddings', flush=True)
                values, rows = load_unit_means(store, [model['collection']], max_rows=config['max_rows'],
                    row_filter=lambda row: row['dataset_id'] == 'allen_visual_coding')
                values = values.astype(np.float64)
                if reference is None:
                    reference = add_coding_labels(rows, annotations)
                    coordinates, usable, coordinate_coverage = match_vc_coordinates(reference, annotations)
                    rates = np.array([row['firing_rate_hz'] for row in reference])
                    if not np.isfinite(rates).all() or np.any(rates < 0):
                        raise ValueError('Firing rates must be finite and nonnegative')
                    coordinate_selected = np.flatnonzero(usable & (rates > 0))
                    mapping = beryl_gray_mapping(atlas)
                    cohorts, region_coverage = region_cohorts(reference, mapping)
                    region_selected = cohorts['allen_visual_coding']
                    region_labels = np.array([mapping[reference[i]['brain_region']] for i in region_selected])
                    cell_selected, cell_coverage = cell_type_cohort(reference)
                    print(f'CCF usable: {len(coordinate_selected):,}/{len(rows):,} neurons', flush=True)
                else:
                    values = values[matched_order(reference, rows)]
                results = evaluate_remaining(values, reference, region_selected, region_labels,
                    cell_selected, config['seed'], ccf_coordinates=coordinates)
                metrics, fold_metrics, predictions, differences, projections = results
                identity = [(r['task'], r['unit_uid'], r['animal'], r['target'], r['fold']) for r in predictions]
                if prediction_identity is not None and identity != prediction_identity:
                    raise ValueError('Epochs differ in evaluated neurons, targets, or folds')
                prediction_identity = identity
                mean, basis, readout = fit_heldout_removal(values[coordinate_selected], coordinates[coordinate_selected],
                    np.array([reference[i]['subject_uid'] for i in coordinate_selected]), [], regression=True)
                geometry, spectra = describe_geometry(values[region_selected], basis, config['seed'], REPRESENTATIONS)
                folder = stage / f'epoch_{epoch}'
                folder.mkdir()
                np.savez_compressed(folder / 'fold_projections.npz', **projections)
                np.savez_compressed(folder / 'descriptive_residuals.npz',
                    coordinates=(values - mean) @ basis, mean=mean, basis=basis,
                    unit_uid=np.array([row['unit_uid'] for row in reference]),
                    fit_unit_uid=np.array([reference[i]['unit_uid'] for i in coordinate_selected]),
                    ccf_apdvml_um=coordinates, axes=np.array(['AP', 'DV', 'ML']),
                    coefficients=readout.coef_, intercept=readout.intercept_)
                with (folder / 'predictions.csv').open('w', newline='') as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(predictions[0]))
                    writer.writeheader()
                    writer.writerows(predictions)
                for name, table in zip(combined, (metrics, fold_metrics, differences, geometry, spectra)):
                    combined[name].extend(dict(epoch=epoch, **row) for row in table)
            combined.update(ccf_coverage=coordinate_coverage, region_coverage=region_coverage, cell_coverage=cell_coverage)
            for name, table in combined.items():
                with (stage / f'{name}.csv').open('w', newline='') as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(table[0]))
                    writer.writeheader()
                    writer.writerows(table)
            if file_digest(annotations) != recipe['annotations']['sha256'] or any(
                    file_digest(atlas / name) != checksum for name, checksum in recipe['atlas_files'].items()):
                raise ValueError('Annotations or atlas changed during analysis')
            plot_ccf_comparison(stage / 'ccf_removal.png', combined['metrics'])
            write_json(stage / 'index.json', dict(plots=['ccf_removal.png'], metrics='metrics.csv',
                geometry='geometry.csv', epochs=[m['epoch'] for m in models],
                per_epoch_files=['predictions.csv', 'fold_projections.npz', 'descriptive_residuals.npz'],
                ccf_neurons=len(coordinate_selected), all_vc_neurons=len(reference),
                caveats=['Single-pass readout removal does not guarantee elimination of all coordinate information.',
                    'This removes embeddings-to-CCF probe directions; it does not subtract a CCF-to-embeddings regression.',
                    'Coordinates are source-provided AP/DV/ML micrometers, with no hemisphere folding or session centering.',
                    'Missing CCF neurons remain in region/cell/rate evaluation but do not train the coordinate readout.',
                    'Animals are held out from removal and evaluation probes, not encoder pretraining.',
                    'Cell types are supplied LOLCAT labels, not independent biological ground truth.',
                    'Full-cohort residual exports are descriptive and must not be used for held-out evaluation.',
                    'Random removal is one matched-rank control, not a null distribution.']))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.symlink_to(store.path('analyses', aid), target_is_directory=True)
    print(f'COMPLETED {output}', flush=True)
    return store.path('analyses', aid)
