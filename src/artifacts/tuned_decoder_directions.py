"""Compare saved logistic readout weights in native embedding coordinates."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .store import file_digest, write_json
from .tuned_cell_retention import VARIANTS


def analyze(reference, output):
    reference, output = Path(reference), Path(output)
    if output.exists():
        raise FileExistsError(output)
    provenance = json.loads((reference / 'provenance.json').read_text())
    epochs = sorted(entry['epoch'] for entry in provenance['collections'])
    readouts = np.load(reference / 'selected_readouts.npz', allow_pickle=False)
    matrices, records = {}, []
    for variant in VARIANTS:
        weights = np.stack([readouts[f'e{epoch}_{variant}_coef'] for epoch in epochs])
        norms = np.linalg.norm(weights, axis=1)
        if weights.shape[1] != 256 or not np.isfinite(weights).all() or np.any(norms == 0):
            raise ValueError('Expected finite, nonzero native 256-dimensional readout weights')
        normalized = weights / norms[:, None]
        similarity = np.clip(normalized @ normalized.T, -1, 1)
        np.testing.assert_allclose(np.diag(similarity), 1, atol=1e-12)
        np.testing.assert_allclose(similarity, similarity.T, atol=1e-12)
        matrices[variant] = similarity
        for i, first in enumerate(epochs):
            for j, second in enumerate(epochs):
                records.append(dict(variant=variant, first_epoch=first, second_epoch=second,
                    cosine=float(similarity[i, j]), angle_degrees=float(np.degrees(np.arccos(similarity[i, j])))))
        print(f'{variant}: E5/E50 cosine={similarity[0,-1]:.6f}, angle={np.degrees(np.arccos(similarity[0,-1])):.2f} degrees; minimum pairwise cosine={similarity.min():.6f}')
    output.mkdir(parents=True)
    pd.DataFrame(records).to_csv(output / 'direction_similarities.csv', index=False)
    write_json(output / 'provenance.json', dict(reference=str(reference.resolve()), epochs=epochs,
        readouts_sha256=file_digest(reference / 'selected_readouts.npz'),
        calculation='Signed cosine between unit-normalized native-coordinate coefficient vectors; all scores oriented toward VIP. Source standardization is already incorporated into the saved weights. No rotation or alignment.',
        interpretation='Compares boundary normal directions only, excluding weight magnitude, intercept and threshold. Per-epoch tuning may change scaling and C, so direction changes are not attributable solely to representation changes.'))
    render(output, matrices, epochs)


def render_slides(reference, output):
    """Separate, consistently scaled heatmaps for the two tuned readout families."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    reference, output = Path(reference), Path(output)
    provenance = json.loads((reference / 'provenance.json').read_text())
    epochs = provenance['epochs']
    readout_path = Path(provenance['reference']) / 'selected_readouts.npz'
    if file_digest(readout_path) != provenance['readouts_sha256']:
        raise ValueError('Saved readouts changed since direction analysis')
    readouts = np.load(readout_path, allow_pickle=False)
    table = pd.read_csv(reference / 'direction_similarities.csv')
    output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 15,
                         'text.color': '#292929', 'axes.labelcolor': '#333333',
                         'xtick.color': '#505050', 'ytick.color': '#505050'}):
        for variant in ('tuned_threshold', 'tuned_default'):
            matrix = table.query('variant == @variant').pivot(
                index='first_epoch', columns='second_epoch', values='cosine').loc[epochs, epochs].to_numpy()
            weights = np.stack([readouts[f'e{e}_{variant}_coef'] for e in epochs])
            weights /= np.linalg.norm(weights, axis=1, keepdims=True)
            np.testing.assert_allclose(matrix, weights @ weights.T, atol=1e-12)
            if matrix.min() < .7 or matrix.max() > 1 + 1e-12:
                raise ValueError('Similarity outside the slide color scale')
            fig, ax = plt.subplots(figsize=(10.8, 8.6))
            fig.subplots_adjust(left=.13, right=.90, top=.82, bottom=.13)
            im = ax.imshow(matrix, cmap='Blues', vmin=.7, vmax=1, interpolation='nearest')
            for i in range(len(epochs)):
                for j in range(len(epochs)):
                    ax.text(j, i, f'{matrix[i,j]:.2f}', ha='center', va='center',
                            fontsize=11.5, color='white' if matrix[i,j] >= .88 else '#292929')
            ax.set(xticks=np.arange(len(epochs)), yticks=np.arange(len(epochs)),
                   xticklabels=epochs, yticklabels=epochs,
                   xlabel='Decoder fitting epoch', ylabel='Decoder fitting epoch')
            ax.tick_params(length=0, pad=9)
            ax.xaxis.labelpad = 10
            ax.yaxis.labelpad = 10
            ax.spines[:].set_visible(False)
            title = 'Logreg · tuned scaling + C' + (' + threshold' if variant == 'tuned_threshold' else '')
            fig.suptitle(f'Refitted cell-type decoder directions\n{title}', fontsize=21, y=.96, linespacing=1.5)
            colorbar = fig.colorbar(im, ax=ax, fraction=.045, pad=.05, ticks=[.7, .8, .9, 1.0])
            colorbar.set_label('Cosine similarity', labelpad=12)
            colorbar.outline.set_visible(False)
            fig.savefig(output / f'vb_cell_direction_similarity_{variant}.png', dpi=220, facecolor='white')
            plt.close(fig)


def render(output, matrices, epochs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), layout='constrained')
    minimum = min(matrix.min() for matrix in matrices.values())
    for ax, (variant, title) in zip(axes, VARIANTS.items()):
        matrix = matrices[variant]
        image = ax.imshow(matrix, cmap='viridis', vmin=0 if minimum >= 0 else -1, vmax=1, interpolation='nearest')
        for i in range(len(epochs)):
            for j in range(len(epochs)):
                ax.text(j, i, f'{matrix[i,j]:.2f}', ha='center', va='center', fontsize=8,
                        color='black' if matrix[i,j] > .6 else 'white')
        ax.set(title=title, xticks=range(len(epochs)), yticks=range(len(epochs)),
               xticklabels=epochs, yticklabels=epochs, xlabel='Decoder fitting epoch', ylabel='Decoder fitting epoch')
    fig.colorbar(image, ax=axes, shrink=.8, label='Cosine similarity of decoder directions')
    fig.savefig(output / 'decoder_direction_similarity.png', dpi=200)
    plt.close(fig)
