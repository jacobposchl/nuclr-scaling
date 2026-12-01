"""Render revised figures from a published layerwise analysis without refitting probes."""
import argparse
import csv
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--work', type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        raise RuntimeError('Use an existing compute allocation')
    import matplotlib
    matplotlib.use('Agg')
    from scripts.analyze_layerwise_rates import plot
    from src.artifacts.store import ArtifactStore, file_digest, write_json
    store = ArtifactStore('artifacts')
    source = store.read('analyses', args.source)
    if source['recipe']['operation'] != 'layerwise_final_rate_probes_v1':
        raise ValueError('Expected a published layerwise rate analysis')
    with (store.path('analyses', args.source) / 'metrics.csv').open() as stream:
        metrics = list(csv.DictReader(stream))
    for row in metrics:
        for key in ('epoch', 'layer_index', 'dimensions', 'neurons', 'animals', 'zero_rate_neurons'):
            row[key] = int(row[key])
        for key in ('r2', 'mae'):
            row[key] = float(row[key])
    recipe = dict(operation='layerwise_rate_figures_v1', source_analysis=args.source,
        renderer_sha256=file_digest(__file__),
        plot_script_sha256=file_digest(Path(__file__).with_name('analyze_layerwise_rates.py')))
    with store.build('analyses', recipe, 'Layerwise rate figures',
                     [dict(kind='analyses', id=args.source)]) as (stage, aid):
        if stage is not None:
            for target in ('raw_hz', 'log1p_hz'):
                plot(stage, metrics, target)
            write_json(stage / 'index.json', dict(primary_plot='layerwise_rate_raw_hz.png',
                secondary_plot='layerwise_rate_log1p_hz.png', source_analysis=args.source))
    result = dict(analysis_id=aid, directory=str(store.path('analyses', aid)))
    write_json(args.work / 'rate_figures.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
