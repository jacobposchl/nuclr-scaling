"""Wait for the VB comparison queue, then analyze reference-checkpoint stability."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from src.artifacts.lifecycle import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.environ["WANDB_MODE"] = "disabled"
    with (args.queue / "reference-analysis.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = args.queue / "reference-analysis-status.json"
        if path.exists():
            raise ValueError("Analysis already has status; inspect it before restarting")
        state = dict(state="waiting_for_decoders", pid=os.getpid())

        def update():
            state["updated_at"] = datetime.now(timezone.utc).isoformat()
            atomic_json(path, state)

        update()
        try:
            while True:
                queue = json.loads((args.queue / "queue-status.json").read_text())
                if queue["state"] == "complete":
                    break
                if queue["state"] == "failed":
                    raise RuntimeError(f"Decoder queue failed: {queue.get('error')}")
                try:
                    os.kill(queue["pid"], 0)
                except ProcessLookupError as error:
                    raise RuntimeError("Decoder queue exited before completion") from error
                time.sleep(30)
            subprocess.run(["sha256sum", "--check", "--quiet", "source.sha256"], cwd=PROJECT, check=True)
            state["state"] = "analyzing"
            update()
            from src.decoding.vb_epoch_comparison import write_reference_analysis
            config = json.loads((args.queue / "comparison_config.json").read_text())
            result = write_reference_analysis(config, args.output)
            atomic_json(args.queue / "reference-analysis.json", result)
            state.update(state="complete", results=result["path"],
                         reference_choice=result["reference_choice"])
            print(json.dumps(result, indent=2), flush=True)
        except BaseException as error:
            state.update(state="failed", error=str(error))
            raise
        finally:
            update()


if __name__ == "__main__":
    main()
