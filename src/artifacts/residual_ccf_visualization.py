"""Recolor saved residual projections using exact unit-level CCF metadata joins."""

from collections import defaultdict
import csv
from pathlib import Path
from urllib.parse import unquote

import numpy as np

from src.datasets.allen_sessions import AllenRegistry
from src.datasets.ccf_coordinates import CONVENTION
from .ccf_coordinates import read_session
from .store import file_digest, write_json


def plot_residual_ccf(output, registry_path):
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    output = Path(output)
    registry = AllenRegistry(registry_path)
    coverage = []
    for name in ('vb', 'ibl'):
        source = output / f'{name}_coordinates.csv'
        with source.open() as stream:
            rows = list(csv.DictReader(stream))
        sessions = defaultdict(list)
        for i, row in enumerate(rows):
            sessions[row['session']].append(i)
        ccf = np.full((len(rows), 3), np.nan)
        status = np.full(len(rows), '', dtype='U40')
        alignment = np.full(len(rows), '', dtype='U20')
        for session, indices in sessions.items():
            dataset, recording = session.split('/', 1)
            path = registry.path(dataset, unquote(recording))
            metadata = read_session(path, dataset, {})
            lookup = {uid: j for j, uid in enumerate(metadata.unit_ids)}
            local_ids = []
            for i in indices:
                prefix = session + '/'
                if not rows[i]['unit_uid'].startswith(prefix):
                    raise ValueError('Unit/session namespace mismatch')
                local_ids.append(unquote(rows[i]['unit_uid'][len(prefix):]))
            selected = metadata.select(np.array([lookup[uid] for uid in local_ids]))
            usable = selected.usable()
            ccf[indices] = np.where(usable[:, None], selected.ccf_apdvml_um, np.nan)
            status[indices] = np.where(selected.alignment_quality == 'FAIL', 'alignment_fail', selected.reason)
            alignment[indices] = selected.alignment_quality
        valid = np.isfinite(ccf).all(axis=1)
        if not valid.any():
            raise ValueError(f'{name}: no usable CCF coordinates')
        coverage.append(dict(dataset=name.upper(), neurons=len(rows), usable=int(valid.sum()),
                             missing_or_masked=int((~valid).sum()),
                             warnings_retained=int(np.sum(valid & (alignment == 'WARNING'))),
                             source_coordinates_sha256=file_digest(source)))
        with (output / f'{name}_ccf_colors.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['unit_uid', 'ap_um', 'dv_um', 'ml_um', 'usable', 'reason', 'alignment'])
            writer.writeheader()
            for i, row in enumerate(rows):
                writer.writerow(dict(unit_uid=row['unit_uid'], ap_um=ccf[i, 0], dv_um=ccf[i, 1],
                                     ml_um=ccf[i, 2], usable=bool(valid[i]), reason=status[i], alignment=alignment[i]))
        fig, axes = plt.subplots(2, 3, figsize=(17, 10), layout='constrained')
        order = np.random.default_rng(42).permutation(len(rows))
        chosen = order[valid[order]]
        for row_axes, (method, fields) in zip(axes, [('PCA', ('pc1', 'pc2')), ('UMAP', ('umap1', 'umap2'))]):
            xy = np.array([[float(row[field]) for field in fields] for row in rows])
            for ax, (axis, index) in zip(row_axes, [('DV', 1), ('ML', 2), ('AP', 0)]):
                ax.scatter(*xy[~valid].T, color='#cccccc', s=3, alpha=.35, linewidths=0)
                artist = ax.scatter(*xy[chosen].T, c=ccf[chosen, index], s=4, alpha=.8, linewidths=0,
                    cmap='viridis', norm=Normalize(ccf[valid, index].min(), ccf[valid, index].max()))
                fig.colorbar(artist, ax=ax, label=f'CCF {axis} (µm)', shrink=.8)
                ax.set(title=f'{method} · {axis}', xlabel='PC1' if method == 'PCA' else 'UMAP 1',
                       ylabel='PC2' if method == 'PCA' else 'UMAP 2')
                ax.spines[['top', 'right']].set_visible(False)
        fig.suptitle(f'{name.upper()} visual cortex · Scaled residual · CCF position', fontsize=18)
        fig.savefig(output / f'{name}_residual_ccf.png', dpi=180, facecolor='white')
        plt.close(fig)
        print(coverage[-1], flush=True)
    write_json(output / 'ccf_coverage.json', dict(coverage=coverage, convention=CONVENTION,
        registry=str(registry_path), registry_sha256=file_digest(registry_path),
        method='Saved PCA/UMAP coordinates unchanged. Exact dataset/session/unit join to source HDF5 metadata. Native CCF, no hemisphere folding. Nonfinite, out-of-bounds, Allen zero sentinel and failed alignment masked gray; alignment warnings retained.'))
