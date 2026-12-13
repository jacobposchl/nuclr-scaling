"""Compare completed VB reward decoders using saved per-recording metrics."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.artifacts.lifecycle import atomic_json
from src.decoding.vb_epoch_comparison import write_comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    result = write_comparison(config)
    atomic_json(Path(config["queue_directory"]) / "comparison.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
