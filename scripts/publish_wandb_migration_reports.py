"""Publish/update W&B migration reports; requires wandb-workspaces.

Run after upload_wandb_migration.py. No training, payload loading, or plotting.
Default writes the report text locally; --publish updates the saved report URLs.
"""
import argparse
from datetime import datetime, timezone
import os

from upload_wandb_migration import BASE, read, write


def documents(data, ledger):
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
        snapshot_path = BASE / "upload_metadata" / ("metadata-" + r["proposed_wandb_run_id"] + ".json")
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
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    data, ledger = read(BASE / "inventory.json"), read(BASE / "upload_ledger.json")
    docs = documents(data, ledger)
    write(BASE / "report_content.json", docs)
    if not args.publish:
        print(str(BASE / "report_content.json"))
        return
    os.environ["WANDB_BASE_URL"] = "https://api.wandb.ai"
    for key, name in (("WANDB_CACHE_DIR", "cache"), ("WANDB_CONFIG_DIR", "config"), ("WANDB_DATA_DIR", "data")):
        os.environ.setdefault(key, "/tmp/nuclr-wandb-" + name)
    import wandb_workspaces.reports.v2 as wr
    saved_path = BASE / "reports.json"
    saved = read(saved_path) if saved_path.exists() else {}
    entity, project = data["target"]["entity"], data["target"]["project"]
    for key, title in [("overview", "NuCLR scaling: runs, analyses and migration"),
                       ("ccf_reward", "ZEN reward decoding: IBL E10 with and without CCF")]:
        report = wr.Report.from_url(saved[key]["url"]) if key in saved else wr.Report(entity=entity, project=project, title=title)
        report.title = title
        report.description = "Historical results and provenance from the nuclr-scaling project."
        report.blocks = [wr.MarkdownBlock(text=docs[key])]
        if key == "overview":
            runset = wr.Runset(entity=entity, project=project, name="NuCLR pretraining",
                filters="JobType == 'nuclr_pretrain'", visible_columns=["summary:completed_epochs", "summary:optimizer_steps",
                    "summary:checkpoint_epochs", "summary:embedding_epochs", "summary:migration/recorded_state"])
            panels = [wr.LinePlot(title="Saved epoch loss", x="training_epoch", y=["epoch/mean_loss"], aggregate=False),
                      wr.LinePlot(title="Saved step loss", x="optimizer_step", y=["train/loss"], aggregate=False)]
        else:
            runset = wr.Runset(entity=entity, project=project, name="IBL E10 CCF comparison",
                filters="ID in ['xxq1w39m', 'af2xrc4m']", visible_columns=["config:ccf_enabled.value",
                    "summary:selected/best_epoch_1based", "summary:selected/test/avg_binary_bacc", "summary:selected/test/avg_auroc"])
            panels = [wr.LinePlot(title="Validation balanced accuracy", x="Step", y=["val/avg_binary_bacc"], aggregate=False),
                      wr.LinePlot(title="Test AUROC", x="Step", y=["test/avg_auroc"], aggregate=False),
                      wr.BarPlot(title="Test balanced accuracy at selected checkpoint", metrics=[wr.SummaryMetric("selected/test/avg_binary_bacc")], aggregate=False)]
        report.blocks.append(wr.PanelGrid(runsets=[runset], panels=panels))
        report.save()
        # Preserve the app URL's /wandb prefix when the server uses one.
        # wandb-workspaces 0.4.13 drops that prefix from Report.url.
        project_url = next(row["url"].split("/runs/")[0] for row in ledger["runs"].values()
                           if row["project"] == project)
        url = project_url + "/reports/" + report.url.rsplit("/", 1)[1]
        saved[key] = {"url": url, "updated_at": datetime.now(timezone.utc).isoformat()}
        write(saved_path, saved)
        print(key, url, flush=True)


if __name__ == "__main__":
    main()
