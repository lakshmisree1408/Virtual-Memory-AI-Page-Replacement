#!/usr/bin/env python3
"""Import only verifiable pre-tracker evidence, once per evidence file."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

try:
    from .progress_tracker import ProgressTracker
except ImportError:
    from progress_tracker import ProgressTracker


DEV = {"codegen": "codegen_execution.json", "implementation": "implementation_execution.json",
       "debugging": "debugging_execution.json", "testing": "testing_execution.json",
       "frontend": "frontend_execution.json", "backend": "backend_execution.json"}


def fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def file_time(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime).astimezone().isoformat(timespec="milliseconds")


def import_history(root: Path, tracker: ProgressTracker | None = None) -> dict:
    root = Path(root).resolve(); tracker = tracker or ProgressTracker(root); imported = skipped = 0; evidence = []
    if tracker.metadata("historical_import_complete"):
        return {"imported": 0, "duplicates_skipped": 0, "evidence_files": [], "status": "ALREADY_COMPLETED"}
    # A live record proves tracking was already active. Never reinterpret refreshed
    # report files as earlier executions.
    if any(r["source"] in {"coordinator", "direct-agent"} for r in tracker.records()):
        tracker.set_metadata("historical_import_complete", now_marker := datetime.now().astimezone().isoformat())
        return {"imported": 0, "duplicates_skipped": 0, "evidence_files": [],
                "status": "SEALED_AFTER_LIVE_HISTORY", "marked_at": now_marker}
    base = root / "reports/agent_validation"
    for agent_id, filename in DEV.items():
        path = base / filename
        if not path.exists(): continue
        data = json.loads(path.read_text()); stamp = data.get("started_utc") or file_time(path)
        record = {"agent_id": agent_id, "event_timestamp": stamp, "start_time": stamp,
                  "duration_seconds": data.get("duration_seconds"), "status": data.get("status", "PARTIAL"),
                  "task_description": data.get("objective"), "input_configuration": {"evidence": str(path.relative_to(root))},
                  "actions_performed": [c.get("name") for c in data.get("checks", [])],
                  "output_paths": data.get("outputs", []), "tests_passed": data.get("tests_passed"),
                  "tests_failed": data.get("tests_failed"),
                  "validation_metrics": {"validation_passes": sum(c.get("status") == "PASS" for c in data.get("checks", [])),
                                         "validation_failures": sum(c.get("status") == "FAIL" for c in data.get("checks", [])),
                                         "errors_count": len(data.get("errors", [])),
                                         "generated_artifacts": len(data.get("outputs", []))},
                  "errors": data.get("errors", []), "warnings": data.get("warnings", []),
                  "artifact_checksums": {}, "evidence_links": [str(path.relative_to(root))],
                  "scope_key": "phase2-development-validation", "timezone": "UTC" if stamp.endswith("Z") else "from-evidence"}
        inserted = tracker.import_record(record, "development:" + fingerprint(path)); imported += inserted; skipped += not inserted; evidence.append(str(path.relative_to(root)))

    for agent_id, path in (("data", root / "reports/data_diagnostics/integrity.json"),
                           ("test", root / "reports/test_evaluation/integrity.json")):
        if not path.exists(): continue
        data = json.loads(path.read_text()); status = "PASS"
        tests_passed = tests_failed = None; metrics = {"errors_count": len(data.get("issues", []))}
        if agent_id == "data":
            status = "PASS" if data.get("original_gru", {}).get("hash_matches") and all(v.get("hash_matches") for v in data.get("traces", {}).values()) else "FAIL"
            metrics.update({"validation_passes": sum(v.get("hash_matches", False) for v in data.get("traces", {}).values()) + int(data.get("original_gru", {}).get("hash_matches", False)), "validation_failures": 0 if status == "PASS" else 1})
        else:
            tests = data.get("tests", {}); tests_passed = tests.get("tests_run") if tests.get("status") == "PASS" else 0
            tests_failed = 0 if tests.get("status") == "PASS" else None; status = "PASS" if tests.get("status") == "PASS" and not data.get("issues") else "FAIL"
            metrics.update({"validation_passes": 1 if status == "PASS" else 0, "validation_failures": 0 if status == "PASS" else 1})
        record = {"agent_id": agent_id, "event_timestamp": file_time(path), "status": status,
                  "task_description": "Reconstructed from verified pre-tracker integrity output.",
                  "input_configuration": {"evidence": str(path.relative_to(root))}, "output_paths": [str(path.relative_to(root))],
                  "tests_passed": tests_passed, "tests_failed": tests_failed, "validation_metrics": metrics,
                  "errors": data.get("issues", []), "warnings": data.get("metadata_warnings", []),
                  "artifact_checksums": {}, "evidence_links": [str(path.relative_to(root))],
                  "scope_key": "full-validation", "timezone": "filesystem-local"}
        inserted = tracker.import_record(record, f"{agent_id}:" + fingerprint(path)); imported += inserted; skipped += not inserted; evidence.append(str(path.relative_to(root)))
    tracker.set_metadata("historical_import_complete", datetime.now().astimezone().isoformat())
    return {"imported": imported, "duplicates_skipped": skipped, "evidence_files": evidence, "status": "COMPLETED"}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(); parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    print(json.dumps(import_history(parser.parse_args().root), indent=2))
