"""Cell/region contrasts and variance growth along tuned decoder directions."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .collections import load_unit_means
from .store import ArtifactStore, file_digest, implementation_stamp, write_json
from .tuned_cell_retention import VARIANTS
from .vc_region_decoding import verify_pooling


def within_covariance(values):
    centered = values - values.mean(axis=0)
    return centered.T @ centered / (len(values) - 1)


def between_regions(values, labels):
    """Equal weight per supported region; center its mean vectors."""
    regions = sorted(set(labels))
    means = np.stack([values[labels == region].mean(axis=0) for region in regions])
    centered = means - means.mean(axis=0)
    return centered.T @ centered / len(means), regions, means


def leading_basis(matrix, maximum=5):
    eigenvalues, vectors = np.linalg.eigh(matrix)
    order = np.argsort(eigenvalues)[::-1]
    positive = order[eigenvalues[order] > max(np.max(np.abs(eigenvalues)) * 1e-10, 1e-12)]
    selected = positive[:maximum]
    return vectors[:, selected], eigenvalues[selected]


def analyze(reference, region_reference, output):
    reference, region_reference, output = Path(reference), Path(region_reference), Path(output)
    if output.exists():
        raise FileExistsError(output)
    provenance = json.loads((reference / 'provenance.json').read_text())
    entries = sorted(provenance['collections'], key=lambda r: r['epoch'])
    store = ArtifactStore(provenance['config']['store'])
    readouts = np.load(reference / 'selected_readouts.npz', allow_pickle=False)
    training = pd.read_csv(reference / 'training_folds.csv')
    previous = pd.read_csv(reference / 'predictions.csv')
    evaluation = previous.query('method == "tuned_default" and epoch == 5')
    regional = pd.read_csv(region_reference / 'predictions.csv')
    regional = regional.query('task == "brain_region" and protocol == "pretrain_animal_cv" and epoch == 5')
    cohorts = {'pretrain': training, 'eval': evaluation}
    if set(training.animal) & set(evaluation.animal):
        raise ValueError('Animal overlap')
    alignment, growth, separation, regional_scores, archive = [], [], [], [], {}
    baseline = None
    sst_regions, matched_regions = None, None
    support = []
    for entry in entries:
        epoch = entry['epoch']
        verify_pooling(store, entries[0]['collection_id'], entry['collection_id'], dataset=None)
        values, rows = load_unit_means(store, [entry['collection_id']], max_rows=100000)
        lookup = {r['unit_uid']: i for i, r in enumerate(rows)}
        if len(lookup) != len(rows):
            raise ValueError('Duplicate neuron IDs')
        geometry = {}
        for split, cohort in cohorts.items():
            for row in cohort.itertuples():
                actual = rows[lookup[row.unit_uid]]
                if (actual['split'], actual['subject_uid'], actual['cell_type']) != (split, row.animal, row.true_label):
                    raise ValueError('Cell cohort changed')
            x = values[[lookup[u] for u in cohort.unit_uid]].astype(float)
            labels = cohort.true_label.to_numpy()
            sst, vip = x[labels == 'Sst'], x[labels == 'Vip']
            delta = vip.mean(axis=0) - sst.mean(axis=0)
            within = .5 * (within_covariance(sst) + within_covariance(vip))
            geometry[split] = (delta, within)
            archive[f'e{epoch}_{split}_cell_delta'] = delta
            archive[f'e{epoch}_{split}_cell_within'] = within
            if split == 'pretrain':
                train_values, train_labels = x, labels
        region_values = values[[lookup[u] for u in regional.unit_uid]].astype(float)
        if any(rows[lookup[u]]['split'] != 'pretrain' for u in regional.unit_uid):
            raise ValueError('Region geometry contains evaluation neurons')
        region_between, region_names, region_means = between_regions(region_values, regional.true_label.to_numpy())
        metadata = pd.DataFrame([rows[lookup[u]] for u in training.unit_uid])
        if sst_regions is None:
            counts = metadata.groupby(['cell_type', 'brain_region']).agg(neurons=('unit_uid', 'size'), animals=('subject_uid', 'nunique'))
            sst_regions = [r for (label, r), row in counts.iterrows() if label == 'Sst' and row.neurons >= 10 and row.animals >= 2]
            matched_regions = [r for (label, r), row in counts.iterrows() if label == 'Vip' and row.neurons >= 3 and row.animals >= 2
                               and ('Sst', r) in counts.index and counts.loc[('Sst', r), 'neurons'] >= 10]
            support = counts.reset_index().to_dict('records')
            if len(sst_regions) < 2 or len(matched_regions) < 2:
                raise ValueError('Insufficient region support')
            print(f'SST control: {len(sst_regions)} regions; matched cell contrast: {matched_regions}', flush=True)
        sst_mask = (train_labels == 'Sst') & metadata.brain_region.isin(sst_regions).to_numpy()
        sst_values = train_values[sst_mask].copy()
        sst_animals = metadata.subject_uid.to_numpy()[sst_mask]
        for animal in set(sst_animals):
            mask = sst_animals == animal
            sst_values[mask] -= sst_values[mask].mean(axis=0)
        sst_between, sst_names, sst_means = between_regions(sst_values, metadata.brain_region.to_numpy()[sst_mask])
        matched_delta = np.mean([train_values[(train_labels == 'Vip') & (metadata.brain_region.to_numpy() == region)].mean(axis=0)
                                - train_values[(train_labels == 'Sst') & (metadata.brain_region.to_numpy() == region)].mean(axis=0)
                                for region in matched_regions], axis=0)
        operators = {'cell_between': .25 * np.outer(geometry['pretrain'][0], geometry['pretrain'][0]),
                     'cell_within': geometry['pretrain'][1], 'region_between': region_between,
                     'sst_region_between': sst_between}
        if baseline is None:
            baseline = {name: matrix.copy() for name, matrix in operators.items()}
        bases = {name: leading_basis(matrix) for name, matrix in operators.items()}
        growth_bases = {}
        for name, matrix in operators.items():
            archive[f'e{epoch}_{name}'] = matrix
            if epoch > 5:
                growth_bases[name, 'raw'] = leading_basis(matrix - baseline[name])
                growth_bases[name, 'trace_normalized'] = leading_basis(matrix / np.trace(matrix) - baseline[name] / np.trace(baseline[name]))
        archive[f'e{epoch}_matched_cell_delta'] = matched_delta
        archive[f'e{epoch}_region_means'] = region_means
        archive[f'e{epoch}_sst_region_means'] = sst_means
        for variant in VARIANTS:
            early = readouts[f'e5_{variant}_coef']; early = early / np.linalg.norm(early)
            current = readouts[f'e{epoch}_{variant}_coef']; current = current / np.linalg.norm(current)
            directions = {'retained_e5': early, 'refit': current}
            residual = current - (current @ early) * early
            if np.linalg.norm(residual) > 1e-10:
                directions['new_component'] = residual / np.linalg.norm(residual)
            for name, unit in directions.items():
                for split, (delta, within) in geometry.items():
                    signal = float(unit @ delta)
                    variance = float(unit @ within @ unit)
                    separation.append(dict(epoch=epoch, variant=variant, direction=name, split=split,
                        mean_gap=signal, within_variance=variance, dprime=signal / np.sqrt(variance),
                        mean_difference_cosine=signal / np.linalg.norm(delta)))
                record = dict(epoch=epoch, variant=variant, direction=name,
                    matched_region_cell_cosine=float(unit @ matched_delta / np.linalg.norm(matched_delta)))
                for operator, matrix in operators.items():
                    basis, eigenvalues = bases[operator]
                    record[f'{operator}_top5_overlap'] = float(np.sum((unit @ basis) ** 2))
                    record[f'{operator}_variance_fraction'] = float(unit @ matrix @ unit / np.trace(matrix))
                alignment.append(record)
                for (operator, normalization), (basis, eigenvalues) in growth_bases.items():
                    growth.append(dict(epoch=epoch, variant=variant, direction=name, operator=operator,
                        normalization=normalization, dimensions=basis.shape[1],
                        overlap=float(np.sum((unit @ basis) ** 2)), eigenvalue_sum=float(eigenvalues.sum())))
                for kind, names, means in [('all_neurons', region_names, region_means), ('sst_animal_centered', sst_names, sst_means)]:
                    scores = (means - means.mean(axis=0)) @ unit
                    for region, score in zip(names, scores):
                        regional_scores.append(dict(epoch=epoch, variant=variant, direction=name, population=kind,
                            region=region, centered_mean_projection=float(score)))
        print(f'E{epoch}: cell contrasts, region contrasts, and covariance-growth alignment complete', flush=True)
    output.mkdir(parents=True)
    for name, table in [('alignment', alignment), ('variance_growth', growth), ('cell_separation', separation),
                        ('region_projections', regional_scores), ('cell_region_support', support)]:
        pd.DataFrame(table).to_csv(output / f'{name}.csv', index=False)
    np.savez_compressed(output / 'geometry.npz', **archive)
    write_json(output / 'provenance.json', dict(reference=str(reference.resolve()), region_reference=str(region_reference.resolve()),
        readouts_sha256=file_digest(reference / 'selected_readouts.npz'), collections=entries, sst_regions=sst_regions,
        matched_cell_regions=matched_regions, region_names=region_names, sst_region_names=sst_names,
        implementation=implementation_stamp(),
        directions='Unit native-coordinate readout weights; retained E5, current refit, and normalized component of current refit perpendicular to E5. Scores oriented toward VIP. Threshold/intercept excluded.',
        operators='Cell between = delta delta.T / 4; cell within = equal-class average unbiased covariance; region between = population covariance of equally weighted region centroids. Global Beryl regions use the previous fixed 29-region pretraining cohort.',
        controls='SST-only raw regions have >=10 neurons and >=2 animals; subtract each animal mean within this supported SST cohort before computing region centroids. Region-matched cell contrast averages within-region VIP-minus-SST means over regions with >=3 VIP neurons in >=2 animals and >=10 SST neurons.',
        growth='Leading up-to-five positive eigenvectors of covariance(epoch)-covariance(E5), in native coordinates; also repeat after trace normalization to separate scale growth from redistribution. All bases use pretraining animals only.',
        evaluation='Evaluation cell mean gaps and within-class variances are descriptive validation of fixed directions, not inputs to direction selection.',
        limitations='Descriptive association, not causal attribution. Rare VIP neurons and animal/region composition confound population interpretation. Animal centering removes additive animal offsets, not all animal-region confounding. Euclidean overlap depends on embedding coordinates; large within-class variance is not itself evidence of usefulness.'))
    render(output, pd.DataFrame(alignment), pd.DataFrame(separation), pd.DataFrame(growth), pd.DataFrame(regional_scores))


def render(output, alignment, separation, growth, regional_scores):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    styles = [('retained_e5', 'Retained E5', '#0072B2'), ('refit', 'Refit', '#777777'),
              ('new_component', 'New component perpendicular to E5', '#D55E00')]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout='constrained')
    columns = [('matched_region_cell_cosine', 'Region-matched cell contrast', 'Signed cosine'),
               ('region_between_top5_overlap', 'Top 5 region-mean directions', 'Squared direction overlap (%)'),
               ('sst_region_between_top5_overlap', 'Top 5 region directions within SST\nAnimal means removed', 'Squared direction overlap (%)')]
    for i, (variant, title) in enumerate(VARIANTS.items()):
        for j, (metric, label, ylabel) in enumerate(columns):
            for name, legend, color in styles:
                table = alignment.query('variant == @variant and direction == @name')
                axes[i, j].plot(table.epoch, table[metric] * (1 if j == 0 else 100), 'o-', color=color, label=legend, markersize=3)
            axes[i, j].set(title=f'{title}\n{label}', xlabel='Embedding checkpoint epoch', ylabel=ylabel, xticks=[5, 10, 20, 30, 40, 50])
            axes[i, j].spines[['top', 'right']].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncol=3, frameon=False)
    fig.savefig(output / 'decoder_alignment.png', dpi=180); plt.close(fig)
    for name, table, columns, metric, ylabel, filename in [
        ('split', separation, [('pretrain', 'Pretraining animals'), ('eval', 'Evaluation animals')], 'dprime', 'Cell mean gap / pooled within-class SD', 'cell_separation.png'),
        ('operator', growth.query('normalization == "raw"'), [('cell_within', 'Within-cell covariance growth since E5'), ('region_between', 'Between-region covariance growth since E5')], 'overlap', 'Overlap with top 5 growth directions', 'variance_growth_alignment.png')]:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
        for i, (variant, title) in enumerate(VARIANTS.items()):
            for j, (value, label) in enumerate(columns):
                for direction, legend, color in styles:
                    part = table[(table.variant == variant) & (table.direction == direction) & (table[name] == value)]
                    axes[i, j].plot(part.epoch, part[metric], 'o-', color=color, label=legend, markersize=3)
                axes[i, j].set(title=f'{title}\n{label}', xlabel='Embedding checkpoint epoch', ylabel=ylabel, xticks=[5, 10, 20, 30, 40, 50])
                axes[i, j].spines[['top', 'right']].set_visible(False)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='outside upper center', ncol=3, frameon=False)
        fig.savefig(output / filename, dpi=180); plt.close(fig)
    last_epoch = regional_scores.epoch.max()
    selected = regional_scores.query('epoch == @last_epoch and direction == "new_component" and population == "sst_animal_centered"')
    order = selected.groupby('region').centered_mean_projection.mean().sort_values().index
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout='constrained', sharex=True, sharey=True)
    for ax, (variant, title) in zip(axes, VARIANTS.items()):
        table = selected.query('variant == @variant').set_index('region').loc[order]
        scores = table.centered_mean_projection.to_numpy()
        ax.barh(order, scores, color=np.where(scores >= 0, '#D55E00', '#0072B2'))
        ax.axvline(0, color='#777777', linewidth=1)
        ax.set(title=f'{title}\nE{last_epoch} new component', xlabel='Mean projection within SST (animal means removed)')
        ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(output / 'new_component_region_contrast.png', dpi=180); plt.close(fig)
