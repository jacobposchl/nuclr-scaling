"""Reconstruct migration report text locally from the historical ledger."""

import argparse

from upload_wandb_migration import REPORTS, migration_directory, read, write


def documents(data, ledger, base):
    def link(record):
        row = ledger["runs"].get(record["id"])
        return f"[{record['label']}]({row['url']})" if row else record["label"] + " (not synced yet)"

    overview = ["Imported historical runs and results. The source snapshot is " + data["created_at"] + ".",
        "Use **research** for pretraining, embedding extraction, decoding and scientific analyses. "
        "Use **sandbox** for smoke tests, calibration and validation. Filter by Job Type to narrow the runs list.",
        "## Pretraining runs", "Checkpoint epochs in **bold** have a registered embedding collection. "
        "This marks availability; some collections cover only a subset of sessions.",
        "| Run | Recorded state | Completed epochs | Saved checkpoints | Embedding epochs | Optimizer steps at last completed epoch |",
        "|---|---|---:|---|---|---:|"]
    for r in data["runs"]:
        if r["kind"] != "nuclr_pretrain" or r["scope"] != "research":
            continue
        imported = ledger["runs"].get(r["id"])
        snapshot_path = base / "upload_metadata" / ("metadata-" + r["proposed_wandb_run_id"] + ".json")
        if imported and snapshot_path.exists():
            r = read(snapshot_path)["run"]
        emb = set(r.get("embedding_epochs", []))
        epochs = ", ".join(f"**E{e}**" if e in emb else f"E{e}" for e in r["checkpoint_epochs"]) or "none recorded"
        overview.append(f"| {link(r)} | {r['recorded_state']} | {r['completed_epochs'] if r['completed_epochs'] is not None else 'unknown'} | {epochs} | "
            + (", ".join(f"E{e}" for e in sorted(emb)) or "none recorded")
            + f" | {r['optimizer_steps'] if r['optimizer_steps'] is not None else 'unknown'} |")
    overview += ["## Reward decoders", "These values come from the validation-selected checkpoint in each saved run.",
        "| Run | CCF | Selected epoch | Test balanced accuracy | Test AUROC |",
        "|---|---|---:|---:|---:|"]
    for r in data["runs"]:
        if r["kind"] == "zen_decode" and r["scope"] == "research" and r.get("best_result"):
            b = r["best_result"]
            overview.append(f"| {link(r)} | {'yes' if r['ccf_enabled'] else 'no'} | {b.get('best_epoch_1based', 'unknown')} | "
                            f"{b['test/avg_binary_bacc']:.4f} | {b['test/avg_auroc']:.4f} |")
    overview += ["## What was imported", f"{len(ledger['runs'])} training/decoding records and "
        f"{len(ledger['artifacts'])} registered artifact manifests have completed import so far. "
        "Extraction and analysis operations also appear as runs so their inputs and outputs can be followed in the artifact graph.",
        "Saved epoch and step histories were reconstructed where available. Completed W&B offline runs retain their original IDs and history. "
        "Large checkpoints, embeddings and per-neuron data remain on the cluster; W&B stores their paths and manifests. "
        "Small result tables, figures and source notes are uploaded. Cluster references are not portable backups, and payload hashes were not rechecked during migration.",
        "## Status and provenance", "For reconstructed records, W&B's Finished state means the import finished. "
        "Use `migration/recorded_state` to see whether the source training was complete, interrupted or still running. "
        "Run rows show the source state captured at import. Active source runs are snapshots, not live monitoring. Missing historical information remains unknown.",
        "The `old-probe-qc` tags are preserved. Dataset coverage counts do not establish that evaluation sessions were excluded from pretraining. "
        "The original ZEN reference's exact pretraining cohort remains unresolved; its external embedding cache has a separate provenance record.",
        "Two planned extraction workflows had unpublished outputs at inventory time. Those planned outputs were not imported as completed artifacts.",
        "## Notes and source evidence", "The Migration inventory and research notes run contains the original filesystem notes, workflow records, "
        "checkpoint listings, local inventory and upload ledger in its `migration-evidence` artifact. "
        "Original note contents are retained; this report is a retrospective summary prepared during migration."]
    if ledger.get("overviews", {}).get("research"):
        overview.append("[Open the inventory and source notes](" + ledger["overviews"]["research"] + ").")
    if ledger.get("deferred"):
        overview.append("Offline runs still awaiting sync: " + ", ".join(r["run_id"] for r in ledger["deferred"].values()) + ".")

    pilot = [r for r in data["runs"] if set(r["local_execution_ids"]) & {"xxq1w39m", "af2xrc4m"}]
    comparison = ["Reward decoding using the same NuCLR IBL-only E10 embedding collection, with and without CCF sinusoidal features.",
        "The saved protocol matches: 288 training recordings, 40 validation recordings and 29 test recordings. "
        "Both runs use seed 42, batch size 512 and 30 epochs. The checkpoint is selected using validation balanced accuracy.",
        "| Run | CCF | Selected epoch | Validation balanced accuracy | Test balanced accuracy | Test AUROC | Test average precision |",
        "|---|---|---:|---:|---:|---:|---:|"]
    for r in pilot:
        b = r["best_result"]
        comparison.append(f"| {link(r)} | {'yes' if r['ccf_enabled'] else 'no'} | {b['best_epoch_1based']} | "
            f"{b['val/avg_binary_bacc']:.4f} | {b['test/avg_binary_bacc']:.4f} | {b['test/avg_auroc']:.4f} | "
            f"{b['test/avg_binary_macro_aurpc']:.4f} |")
    baseline = next(r["best_result"] for r in pilot if not r["ccf_enabled"])
    ccf = next(r["best_result"] for r in pilot if r["ccf_enabled"])
    delta = 100 * (ccf["test/avg_binary_bacc"] - baseline["test/avg_binary_bacc"])
    comparison += [f"CCF changes test balanced accuracy by {delta:+.2f} percentage points in this pair. "
        "AUROC and average precision are higher with CCF. These are mixed results from one seed; they do not establish a consistent improvement.",
        "This compares two decoders using the same frozen representation. The NuCLR IBL-only encoder was pretrained with the full 452-session pool, "
        "including the decoding evaluation sessions. This is not an evaluation of pretraining on entirely held-out sessions.",
        "Metrics beginning with `selected/` describe the validation-selected checkpoint. Unprefixed summary metrics may describe the final epoch. "
        "The plots below retain the original logged-step axis; the table above reports one-based selected epochs.",
        "Follow each run's input artifacts to see the shared embeddings and the CCF coordinate artifact. "
        "The comparison text was prepared retrospectively during migration from saved configs, protocol files and best.json results."]
    def markdown(parts):
        blocks, table = [], []
        for part in parts:
            if part.startswith("|"):
                table.append(part)
                continue
            if table:
                blocks.append("\n".join(table))
                table = []
            blocks.append(part)
        if table:
            blocks.append("\n".join(table))
        return "\n\n".join(blocks)
    return {"overview": markdown(overview), "ccf_reward": markdown(comparison)}


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.parse_args()
    base = migration_directory(with_ledger=True)
    data, ledger = read(base / "inventory.json"), read(base / "upload_ledger.json")
    docs = documents(data, ledger, base)
    write(REPORTS / "report_content.json", docs)
    print(str(REPORTS / "report_content.json"))


if __name__ == "__main__":
    main()
