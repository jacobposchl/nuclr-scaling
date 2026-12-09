"""Render a verified completed cell-type analysis without refitting."""
import argparse
import json
from pathlib import Path
import shutil

from scripts.compare_cell_types_epochs import render
from scripts.publish_output import publish_output
from src.artifacts.store import ArtifactStore, file_digest, write_json


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    source = args.source.resolve()
    store = ArtifactStore(source.parents[1])
    manifest = store.read('analyses', source.name)
    assert manifest['recipe']['operation'] == 'three_standard_nuclr_sizes_all_vis_cell_types_epochs_v1'
    results = json.loads((source / 'results.json').read_text())
    assert len(results) == 2 and all(len(r['metrics']) == 10 for r in results)
    renderer = Path(__file__).with_name('compare_cell_types_epochs.py')
    renderer_hash = file_digest(renderer)
    args.output.mkdir(parents=True, exist_ok=True)
    render(args.output, results, all_vis=True)
    assert file_digest(renderer) == renderer_hash
    for filename in ('metrics.csv', 'coverage.csv', 'selection.json'):
        shutil.copy2(source / filename, args.output / filename)
    write_json(args.output / 'provenance.json', dict(source_analysis=source.name,
        source_manifest_sha256=file_digest(source / 'manifest.json'),
        operation='replot_saved_verified_results_without_refitting', renderer_sha256=renderer_hash,
        script_sha256=file_digest(__file__)))
    args.output = publish_output(args.output, 'plot_cell_types_epochs_saved', artifact_root=store.root,
                                 parents=[dict(kind='analyses', id=source.name)])
    print(args.output, flush=True)


if __name__ == '__main__':
    main()
