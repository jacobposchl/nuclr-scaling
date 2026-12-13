"""Extract compact rate features for a fixed VB reward extraction domain."""

import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.artifacts.store import ArtifactStore, write_json
from src.artifacts.zen_rate_statistics import build_rate_collection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-results", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists() or args.workers < 1:
        parser.error("Output must be new and workers must be positive")
    os.environ["WANDB_MODE"] = "disabled"
    result = build_rate_collection(ArtifactStore(args.artifact_root), args.baseline_results, args.workers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
