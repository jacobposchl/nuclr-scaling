"""Check or preserve ready transport packages and verify their durable replacements."""

import argparse
import gzip
import json
import os
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.artifacts import working_packages as packages
from src.artifacts.inputs import add_input_args, parse_handoff, registration
from src.artifacts.store import ArtifactStore


def save(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, sort_keys=True, separators=(",", ":"), allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_input_args(parser, require_host=True)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--mode", choices=("check", "publish", "verify"), required=True)
    parser.add_argument("--inventory-sha256", required=True)
    parser.add_argument("--plan-sha256")
    parser.add_argument("--require-retired", action="store_true")
    args = parser.parse_args()
    root = packages.direct(args.store)
    output = packages.direct(Path(os.environ["EDEN_OUTPUT_DIR"]))
    if (args.host != "workstation" or os.environ.get("CUDA_VISIBLE_DEVICES") != ""
            or os.environ.get("WANDB_MODE") != "disabled" or not output.is_dir()
            or output.is_relative_to(root) or root.is_relative_to(output)):
        parser.error("Use CPU-only workstation validation and separate Job output")
    if bool(args.eden_inputs) != (args.mode == "verify") or (args.require_retired and args.mode != "verify"):
        parser.error("Verification needs a selected archive and accepts optional --require-retired")
    if bool(args.plan_sha256) != (args.mode != "check"):
        parser.error("Publish and verify require the reviewed check digest")
    for name in ("summary.json", "locations.json", "proof.json", "proof.json.gz",
                 "registration.json", "canonical.json"):
        if os.path.lexists(output / name):
            parser.error("Use fresh Job output")

    selected = parse_handoff(args.eden_inputs, args.host)
    store = ArtifactStore(root, inputs=selected)
    expected = args.inventory_sha256
    version = None
    with packages.locked(root):
        if args.mode == "verify":
            if len(selected) != 1 or next(iter(selected.values()))["kind"] != "analysis":
                parser.error("Select exactly one package archive analysis")
            version = next(iter(selected))
            plan = packages.read_archive(store, version, expected, args.plan_sha256)
            if args.require_retired:
                packages.require(not os.path.lexists(root / ".working/packages"),
                                 "Original packages are still present")
            else:
                packages.require(packages.inspect_source(store, expected) == plan,
                                 "Source differs from archived proof")
        else:
            plan = packages.inspect_source(store, expected)
        if args.mode == "publish":
            version = packages.publish(store, plan, expected, args.plan_sha256)
            packages.require(packages.read_archive(store, version, expected, args.plan_sha256) == plan,
                             "Changed archive after publication")
        if version:
            save(output / "canonical.json", packages.verify_products(store, plan))
            save(output / "registration.json", registration(store, args.host, "analysis", [version]))
        save(output / "locations.json", plan["locations"])
        proof = output / "proof.json"
        save(proof, plan)
        checksum = packages.file_digest(proof)
        if version:
            packages.require(checksum == args.plan_sha256, "Proof digest mismatch")
        compressed = output / "proof.json.gz"
        with proof.open("rb") as source, gzip.open(compressed, "xb", compresslevel=3) as dest:
            shutil.copyfileobj(source, dest)
        summary = dict(state="passed", mode=args.mode, archive_id=version,
                       job_id=os.environ.get("EDEN_JOB_ID"), inventory_sha256=expected,
                       plan_sha256=checksum, proof_bytes=proof.stat().st_size,
                       compressed_bytes=compressed.stat().st_size,
                       compressed_sha256=packages.file_digest(compressed),
                       packages=len(plan["packages"]), versions=len(plan["locations"]),
                       source_files=len(plan["files"]), require_retired=args.require_retired)
        save(output / "summary.json", summary)
        print(json.dumps(summary))


if __name__ == "__main__":
    main()
