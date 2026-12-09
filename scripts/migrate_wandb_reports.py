"""Prepare or publish copies of existing reports against migrated run records.

Original scientific text and panels are preserved. Run URLs, selected IDs and
project destinations are remapped through the verified migration ledger.
Use the pinned wandb-workspaces package. Without --publish only local plans are
written; original reports are never edited or deleted.
"""

import argparse
import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.artifacts.tracking import _write
from migrate_wandb_projects import BASE, read, now


def replace_links(value, replacements):
    if isinstance(value, dict):
        return {key: replace_links(item, replacements) for key, item in value.items()}
    if isinstance(value, list):
        return [replace_links(item, replacements) for item in value]
    if isinstance(value, str):
        for old, new in replacements.items():
            value = value.replace(old, new)
        value = value.replace(
            "Use **research** for pretraining, embedding extraction, decoding and scientific analyses. "
            "Use **sandbox** for smoke tests, calibration and validation.",
            "Use **pretraining** for NuCLR and ZEN decoder training. "
            "Use **analysis** for extraction and downstream analyses. Tests use job types and tags within these projects.")
    return value


def text_fragments(value):
    if isinstance(value, dict):
        return [text for key, item in value.items()
                for text in ([item] if key == "text" and isinstance(item, str) else text_fragments(item))]
    if isinstance(value, list):
        return [text for item in value for text in text_fragments(item)]
    return []


def remap_blocks(blocks, wr, inventory, ledger, default_source):
    for block in blocks:
        if isinstance(block, wr.PanelGrid):
            remapped = []
            colors = {}
            for runset in block.runsets:
                source_project = runset.project or default_source
                rows = [row for row in inventory["runs"] if row["source"].split("/")[1] == source_project
                        and row["source"] in ledger["runs"]]
                if not rows:
                    raise ValueError("No migrated runs for report runset in " + source_project)
                for destination in sorted({ledger["runs"][row["source"]]["project"] for row in rows}):
                    candidates = [row for row in rows if ledger["runs"][row["source"]]["project"] == destination]
                    mapping = {row["source_id"]: ledger["runs"][row["source"]]["id"] for row in candidates}
                    new = copy.deepcopy(runset)
                    new.entity, new.project = inventory["entity"], destination
                    new.name = runset.name + " / " + destination
                    filters = str(runset.filters)
                    for old, current in mapping.items():
                        filters = filters.replace(repr(old), repr(current)).replace('"' + old + '"', '"' + current + '"')
                    selected = "ID in " + repr(list(mapping.values()))
                    new.filters = "(" + filters + ") and (" + selected + ")" if filters else selected
                    new.run_settings = {mapping[k]: value for k, value in runset.run_settings.items() if k in mapping}
                    new.custom_run_colors = {mapping[k]: value for k, value in runset.custom_run_colors.items()
                                             if isinstance(k, str) and k in mapping}
                    colors.update({mapping[k]: value for k, value in block.custom_run_colors.items()
                                   if isinstance(k, str) and k in mapping})
                    remapped.append(new)
            block.runsets = remapped
            block.custom_run_colors = colors
            block.active_runset = 0
        children = getattr(block, "collapsed_blocks", None)
        if children:
            remap_blocks(children, wr, inventory, ledger, default_source)


def runsets(blocks, wr):
    for block in blocks:
        if isinstance(block, wr.PanelGrid):
            yield from block.runsets
        children = getattr(block, "collapsed_blocks", None)
        if children:
            yield from runsets(children, wr)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    import wandb_workspaces.reports.v2 as wr
    from wandb_workspaces.reports.v2 import internal
    data, ledger = read(BASE / "inventory.json"), read(BASE / "ledger.json")
    if not data or not ledger:
        parser.error("Complete the run audit and migration first")
    missing = {row["source"] for row in data["runs"]} - ledger["runs"].keys()
    if missing:
        parser.error("Reports require all source runs mapped; missing " + str(len(missing)))
    replacements = {}
    for row in data["runs"]:
        destination = ledger["runs"][row["source"]]["url"]
        replacements[row["source_url"]] = destination
        replacements["https://wandb.ai/" + row["source"].rsplit("/", 1)[0] + "/runs/" + row["source_id"]] = destination
    states_path = BASE / "reports-migration.json"
    states = read(states_path, {})
    for row in data["reports"]:
        source_url = row.get("source_url")
        if not source_url:
            attrs = row["attributes"]
            source_url = f"https://wandb.ai/{data['entity']}/{row['source_project']}/reports/report--{attrs['id']}"
        report = wr.Report.from_url(source_url)
        source_id = report.id
        original_panel_count = sum(len(b.panels) for b in report.blocks if isinstance(b, wr.PanelGrid))
        remap_blocks(report.blocks, wr, data, ledger, row["source_project"])
        report.project = "pretraining" if "ZEN" in report.title else "analysis"
        report.description = (report.description + " Preserved during the two-project migration; input runs and links now use the migrated records.").strip()
        model = replace_links(report._to_model().model_dump(by_alias=True, mode="json"), replacements)
        if text_fragments(model["spec"]) != text_fragments(replace_links(row["attributes"]["spec"], replacements)):
            raise ValueError("Report conversion changed scientific text")
        report = wr.Report._from_model(internal.ReportViewspec.model_validate(model))
        _write(BASE / "report-plans" / (source_id.replace("/", "_") + ".json"), model)
        if not args.publish:
            print(json.dumps({"title": report.title, "project": report.project, "runsets": len(list(runsets(report.blocks, wr)))}))
            continue
        prior = states.get(source_id)
        if prior is None:
            # Recover a prior successful save if a later verification/API call
            # failed before the local receipt was committed.
            import wandb
            candidates = [r for r in wandb.Api(timeout=60).reports(f"{data['entity']}/{report.project}", per_page=100)
                          if r._attrs.get("description", "").endswith("input runs and links now use the migrated records.")
                          and r._attrs.get("displayName") == report.title]
            if len(candidates) > 1:
                raise ValueError("Ambiguous prior migrated report")
            if candidates:
                prior = {"id": candidates[0].id}
        report.id = prior["id"] if prior else ""
        report.save(clone=not bool(prior))
        project_base = next(value["url"].split("/runs/")[0] for value in ledger["runs"].values()
                            if value["project"] == report.project)
        url = project_base + "/reports/" + report.url.rsplit("/", 1)[1]
        states[source_id] = {"id": report.id, "source_url": source_url, "url": url,
                             "project": report.project, "verification_pending": True}
        _write(states_path, states)
        # The report helper parses exactly /entity/project/reports/name; display
        # URLs may additionally contain CoreWeave's /wandb application prefix.
        api_url = f"https://wandb.ai/{data['entity']}/{report.project}/reports/" + report.url.rsplit("/", 1)[1]
        verified = wr.Report.from_url(api_url)
        actual_runsets = list(runsets(verified.blocks, wr))
        if (any(r.project not in {"pretraining", "analysis"} for r in actual_runsets)
                or sum(len(b.panels) for b in verified.blocks if isinstance(b, wr.PanelGrid)) != original_panel_count
                or text_fragments(verified._to_model().spec.model_dump(by_alias=True, mode="json")) != text_fragments(model["spec"])):
            raise ValueError("Report copy failed panel/destination verification")
        states[source_id] = {"id": report.id, "source_url": source_url, "url": url,
            "project": report.project, "verified_at": now(), "panels_preserved": original_panel_count,
            "scientific_text_fragments_preserved": len(text_fragments(model["spec"])),
            "runsets": [{"project": r.project, "name": r.name, "filters": str(r.filters)} for r in actual_runsets]}
        _write(states_path, states)
        print(url, flush=True)
    if args.publish:
        ledger["reports_migrated"] = {"count": len(states), "verified": len(states) == len(data["reports"]),
                                      "ledger": str(states_path)}
        _write(BASE / "ledger.json", ledger)


if __name__ == "__main__":
    main()
