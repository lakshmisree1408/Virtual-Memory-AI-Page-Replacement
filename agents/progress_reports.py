#!/usr/bin/env python3
"""Faculty-facing exports derived only from recorded agent evidence."""
from __future__ import annotations

import csv
import json
from pathlib import Path

try:
    from .progress_tracker import AGENTS, ProgressTracker, progress_by_agent
except ImportError:
    from progress_tracker import AGENTS, ProgressTracker, progress_by_agent


def line(value):
    return "Unavailable" if value is None else str(value)


def generate_reports(root: Path, tracker: ProgressTracker | None = None) -> dict:
    root = Path(root).resolve(); tracker = tracker or ProgressTracker(root)
    out = root / "reports/agent_progress"; out.mkdir(parents=True, exist_ok=True)
    records = tracker.records(); progress = progress_by_agent(records)
    csv_path = out / "execution_history.csv"
    fields = ["execution_id", "agent_id", "agent_name", "event_timestamp", "start_time", "end_time",
              "duration_seconds", "status", "tests_passed", "tests_failed", "scope_key", "source", "historical",
              "task_description", "errors", "warnings", "output_paths", "evidence_links", "git_commit"]
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for record in records:
            row = {key: record.get(key) for key in fields}
            for key in ("errors", "warnings", "output_paths", "evidence_links"):
                row[key] = json.dumps(row[key], sort_keys=True)
            writer.writerow(row)

    history = ["# Chronological Agent Execution History", "",
               "Historical/reconstructed entries are labeled and may omit unavailable timing or metrics.", "",
               "| Timestamp | Execution ID | Agent | Status | Scope | Source | Duration |",
               "|---|---|---|---|---|---|---:|"]
    for r in records:
        history.append(f"| {r['event_timestamp']} | `{r['execution_id']}` | {r['agent_name']} | {r['status']} | {r['scope_key']} | {r['source']} | {line(r['duration_seconds'])} |")
    history_path = out / "chronological_execution_history.md"; history_path.write_text("\n".join(history) + "\n")

    improvements = ["# Improvement and Regression Summary", "",
                    "Comparisons are made only with the previous execution of the same agent and scope. Missing metrics remain unavailable.", ""]
    for agent_id, name in AGENTS.items():
        item = progress[agent_id]; improvements += [f"## {name}", ""]
        if not item["latest"]: improvements += ["No verified execution recorded.", ""]; continue
        comparison = item["comparison"]
        if not comparison: improvements += ["No earlier comparable execution is recorded.", ""]; continue
        if not comparison["changes"]: improvements += ["Comparable execution exists, but no common numeric metrics were recorded.", ""]; continue
        improvements += ["| Metric | Previous | Latest | Change | Classification |", "|---|---:|---:|---:|---|"]
        for change in comparison["changes"]:
            improvements.append(f"| {change['metric']} | {change['previous']} | {change['latest']} | {change['delta']:+.6g} | {change['classification']} |")
        improvements.append("")
    improvement_path = out / "improvement_regression_summary.md"; improvement_path.write_text("\n".join(improvements) + "\n")

    evidence = ["# Evidence Index", "", "| Execution ID | Agent | Evidence | Outputs | Checksums recorded |", "|---|---|---|---|---:|"]
    for r in records:
        evidence.append(f"| `{r['execution_id']}` | {r['agent_name']} | {'<br>'.join(r['evidence_links']) or 'Unavailable'} | {'<br>'.join(r['output_paths']) or 'Unavailable'} | {len(r['artifact_checksums'])} |")
    evidence_path = out / "evidence_index.md"; evidence_path.write_text("\n".join(evidence) + "\n")

    individual_paths = []
    for agent_id, name in AGENTS.items():
        rows = [r for r in records if r["agent_id"] == agent_id]
        lines = [f"# {name} Progress Report", "", f"Recorded executions: **{len(rows)}**.", "",
                 "A PASS status confirms the recorded assigned task and validations; it does not imply that all future work is complete.", ""]
        for r in reversed(rows):
            lines += [f"## {r['event_timestamp']} — {r['status']}", "",
                      f"- Execution ID: `{r['execution_id']}`", f"- Source: `{r['source']}`",
                      f"- Scope: `{r['scope_key']}`", f"- Duration: `{line(r['duration_seconds'])}`",
                      f"- Tests passed/failed: `{line(r['tests_passed'])}` / `{line(r['tests_failed'])}`",
                      f"- Task: {r['task_description']}", f"- Errors: {json.dumps(r['errors'])}",
                      f"- Warnings: {json.dumps(r['warnings'])}", f"- Evidence: {json.dumps(r['evidence_links'])}", ""]
        path = out / f"{agent_id}_progress.md"; path.write_text("\n".join(lines) + "\n"); individual_paths.append(path)

    summary = tracker.summary()
    consolidated = ["# Consolidated Agent Progress Report", "",
                    "All totals below are calculated from the persistent SQLite execution history.", "",
                    f"- Total agents: **{summary['total_agents']}**",
                    f"- Recorded executions: **{summary['total_executions']}**",
                    f"- PASS: **{summary['successful']}**", f"- FAIL: **{summary['failed']}**",
                    f"- PARTIAL: **{summary['partial']}**", f"- SKIPPED: **{summary['skipped']}**", "",
                    "| Agent | Recorded runs | Latest status | Latest timestamp |", "|---|---:|---|---|"]
    for agent_id, name in AGENTS.items():
        item = progress[agent_id]; latest = item["latest"]
        consolidated.append(f"| {name} | {item['recorded_executions']} | {latest['status'] if latest else 'Unavailable'} | {latest['event_timestamp'] if latest else 'Unavailable'} |")
    consolidated += ["", "## Measurement boundary", "",
                     "Progress is represented by executions, validations, tests, errors, artifacts, and comparable metric changes. No invented completion percentage is used."]
    consolidated_path = out / "consolidated_agent_progress.md"; consolidated_path.write_text("\n".join(consolidated) + "\n")

    pdf_path = out / "consolidated_agent_progress.pdf"; pdf_status = "UNAVAILABLE"
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfgen import canvas
        c = canvas.Canvas(str(pdf_path), pagesize=A4); width, height = A4; y = height - 48
        for raw in consolidated:
            text = raw.replace("**", "").replace("`", "")
            for segment in [text[i:i+105] for i in range(0, len(text), 105)] or [""]:
                if y < 48: c.showPage(); y = height - 48
                c.drawString(40, y, segment); y -= 14
        c.save(); pdf_status = "CREATED"
    except ImportError:
        if pdf_path.exists(): pdf_path.unlink()

    manifest = {"records": len(records), "individual_reports": len(individual_paths),
                "csv": str(csv_path.relative_to(root)), "pdf_status": pdf_status,
                "pdf": str(pdf_path.relative_to(root)) if pdf_status == "CREATED" else None,
                "verified_measurements_only": True}
    manifest_path = out / "report_manifest.json"; manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(); parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    print(json.dumps(generate_reports(parser.parse_args().root), indent=2))
