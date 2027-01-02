"""Check a reviewed extraction inventory, publish one archive, or verify a registered copy."""

import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.artifacts import extraction_archive as archive
from src.artifacts.inputs import add_input_args, parse_handoff, registration
from src.artifacts.store import ArtifactStore, digest


def save(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, allow_nan=False, sort_keys=True)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_input_args(parser, require_host=True)
    parser.add_argument("--mode", choices=("check", "publish", "verify"), required=True)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--inventory-sha256", required=True)
    parser.add_argument("--provenance-sha256", help="Reviewed provenance digest from check")
    parser.add_argument("--require-retired", action="store_true")
    parser.add_argument("--state-sha256", help="Pinned state of shared collection metadata after retirement")
    args = parser.parse_args()
    root = archive.direct(args.store)
    output = archive.direct(Path(os.environ["EDEN_OUTPUT_DIR"]))
    if (args.host != "workstation" or os.environ.get("CUDA_VISIBLE_DEVICES") != ""
            or os.environ.get("WANDB_MODE") != "disabled" or not output.is_dir()
            or root.is_relative_to(output) or output.is_relative_to(root)
            or os.path.lexists(root / "catalog")):
        parser.error("Use CPU-only workstation validation, independent Job output and a catalog-free store")
    if bool(args.eden_inputs) != (args.mode == "verify") or (args.require_retired and args.mode != "verify"):
        parser.error("Only verify accepts a required archive handoff and optional --require-retired")
    if (args.provenance_sha256 is not None) != (args.mode != "check"):
        parser.error("Publish and verify require --provenance-sha256 from check")
    if args.state_sha256 is not None:
        if not args.require_retired:
            parser.error("--state-sha256 requires --mode verify --require-retired")
        from src.artifacts.working_packages import locked
        with locked(root):
            return run(args, root, output)
    return run(args, root, output)


def run(args, root, output):
    store = ArtifactStore(root, inputs=parse_handoff(args.eden_inputs, args.host))
    expected = args.inventory_sha256
    version = None
    selections = {}
    if args.mode == "verify":
        version = archive.selected_archive(store)
        checked = archive.read_archive(store, version)
        folder, plan, links, hashes = checked
        archive.require(digest(plan) == expected, "Wrong archived inventory")
        if args.require_retired:
            archive.require(not os.path.lexists(root / "extraction_runs"), "Source still present")
            current = archive.link_map(store, plan, retired=True, state_sha256=args.state_sha256)
            archive.require(current == links, "Retired links changed")
        else:
            archive.require(archive.inspect_source(store, expected) == (plan, links, hashes),
                            "Original records changed")
        for name in archive.CONFIGS:
            path = Path(__file__).resolve().parents[1] / "configs/analyses" / (name + ".json")
            config = archive.resolve_config(json.loads(path.read_text()), store, checked)
            rows = json.loads(Path(config["collections"]).read_text())
            selections[name] = [r["collection_id"] for r in sorted(rows, key=lambda r: r["epoch"])]
    else:
        plan, links, hashes = archive.inspect_source(store, expected)
    if args.mode != "check":
        archive.require(digest(hashes) == args.provenance_sha256, "Provenance digest mismatch")
    if args.mode == "publish":
        version = archive.publish(store, expected, plan, links, hashes)
    if version:
        archive.verify_copy(store, version, plan, links, hashes)
        rows = registration(store, args.host, "analysis", [version])
        if args.mode == "publish":
            save(output / "registration.json", rows)
    report = dict(state="passed", mode=args.mode, archive_id=version, inventory_sha256=expected,
                  provenance_files=len(hashes), provenance_sha256=digest(hashes),
                  payload_links=len(links), links_sha256=digest(links), runs=len(plan["runs"]),
                  collections=len(plan["manifests"]), require_retired=args.require_retired,
                  selections=selections, job_id=os.environ.get("EDEN_JOB_ID"))
    if args.state_sha256 is not None:
        report["state_sha256"] = args.state_sha256
    save(output / "archive-summary.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
