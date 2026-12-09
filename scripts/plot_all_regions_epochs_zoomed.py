"""Zoom the saved all-region results without refitting any decoders."""
import argparse
import json
from pathlib import Path
import shutil

from scripts.compare_all_regions_epochs import render
from scripts.publish_output import publish_output
from src.artifacts.store import ArtifactStore, file_digest, write_json


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = args.source.resolve()
    store = ArtifactStore(source.parents[1])
    manifest = store.read('analyses', source.name)
    assert manifest['recipe']['operation'] == 'all_supported_regions_three_standard_nuclr_sizes_epochs_v1'
    results = json.loads((source / 'results.json').read_text())
    selections = json.loads((source / 'selection.json').read_text())
    assert len(results) == 27
    args.output.mkdir(parents=True, exist_ok=True)
    render(args.output, results, selections, zoom=True)
    shutil.copy2(source / 'metrics.csv', args.output / 'metrics.csv')
    write_json(args.output / 'provenance.json', dict(source_analysis=source.name,
        source_manifest_sha256=file_digest(source / 'manifest.json'),
        operation='replot_verified_saved_results_with_panel_specific_y_limits_no_refit',
        y_limits_percent={'VB': [50, 64], 'VC': [48, 68], 'IBL': [15, 27]},
        scripts={name:file_digest(Path(__file__).with_name(name)) for name in
                 ('plot_all_regions_epochs_zoomed.py', 'compare_all_regions_epochs.py')}))
    args.output = publish_output(args.output, 'plot_all_regions_epochs_zoomed', artifact_root=store.root,
                                 parents=[dict(kind='analyses', id=source.name)])
    print('ZOOM_COMPLETE', args.output, flush=True)


if __name__ == '__main__':
    main()
