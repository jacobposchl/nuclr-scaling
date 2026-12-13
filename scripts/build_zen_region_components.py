"""Build region and residual collections for the completed VB reward baseline."""

import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.artifacts.store import ArtifactStore, write_json
from src.artifacts.zen_region_components import build_components


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-results", type=Path, required=True)
    parser.add_argument("--atlas-directory", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-neurons", type=int, default=50)
    parser.add_argument("--min-animals", type=int, default=5)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite an existing experiment specification")
    os.environ["WANDB_MODE"] = "disabled"
    result = build_components(ArtifactStore(args.artifact_root), args.baseline_results,
                              args.atlas_directory, args.min_neurons, args.min_animals)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
