"""Compare paper and current VB embeddings on identical pretrain/eval neurons."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.publish_output import publish_output
from src.artifacts.zen_paper_geometry import compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    result = compare(config)
    inputs = result.pop("inputs")
    result["published"] = str(publish_output(result["output"], "zen_paper_embedding_geometry",
        artifact_root=config["store"], inputs=[*inputs, args.config, Path(__file__),
            Path(__file__).resolve().parents[1] / "src/artifacts/zen_paper_geometry.py"]))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
