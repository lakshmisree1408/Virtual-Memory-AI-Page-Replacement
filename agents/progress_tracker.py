#!/usr/bin/env python3
"""Transactional, append-preserving execution history for deterministic agents."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


STATUSES = {"RUNNING", "PASS", "FAIL", "PARTIAL", "SKIPPED"}
AGENTS = {
    "codegen": "CODE_GENERATION_AGENT",
    "implementation": "IMPLEMENTATION_AGENT",
    "debugging": "DEBUGGING_AGENT",
    "testing": "TESTING_AGENT",
    "frontend": "FRONTEND_AGENT",
    "backend": "BACKEND_AGENT",
    "data": "DATA_DIAGNOSTICS_AGENT",
    "test": "TEST_EVALUATION_AGENT",
}
TASKS = {
    "codegen": "Generate and validate code in an isolated staging directory.",
    "implementation": "Audit module integration and frontend/backend interfaces.",
    "debugging": "Run diagnostics and identify errors without applying fixes.",
    "testing": "Run functional and simulator-control tests.",
    "frontend": "Audit Streamlit structure, navigation, visual consistency, and responsiveness.",
    "backend": "Audit policy interfaces, GRU integration, and state transitions.",
    "data": "Verify trace, preprocessing, checkpoint, and diagnostic integrity.",
    "test": "Verify tests, frozen evaluation scope, metrics, and protected artifacts.",
}


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="milliseconds")


def canonical_json(value: Any) -> str:
    return json.dumps(value if value is not None else {}, sort_keys=True, separators=(",", ":"), default=str)


def git_commit(root: Path) -> str | None:
    process = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, text=True, capture_output=True)
    return process.stdout.strip() if process.returncode == 0 else None


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def critical_checksums(root: Path) -> dict[str, str]:
    paths = ("models/gru_reuse.pt", "models/gru_reuse_v2.pt", "dataset/gcc.trace", "dataset/swim.trace")
    return {name: sha256(root / name) for name in paths if (root / name).is_file()}


class ProgressTracker:
    def __init__(self, root: Path, db_path: Path | None = None):
        self.root = Path(root).resolve()
        self.directory = self.root / "reports/agent_progress"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.db_path = Path(db_path) if db_path else self.directory / "agent_progress.sqlite3"
        self._local = threading.local()
        self.initialize()

    @contextmanager
    def connect(self):
        connection = sqlite3.connect(self.db_path, timeout=30, isolation_level=None)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout=30000")
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=FULL")
        try:
            yield connection
        finally:
            connection.close()

    def initialize(self) -> None:
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("""
                CREATE TABLE IF NOT EXISTS executions (
                    execution_id TEXT PRIMARY KEY,
                    agent_id TEXT NOT NULL,
                    agent_name TEXT NOT NULL,
                    event_timestamp TEXT NOT NULL,
                    start_time TEXT,
                    end_time TEXT,
                    duration_seconds REAL,
                    timezone TEXT NOT NULL,
                    task_description TEXT NOT NULL,
                    input_configuration TEXT NOT NULL,
                    actions_performed TEXT NOT NULL,
                    output_paths TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('RUNNING','PASS','FAIL','PARTIAL','SKIPPED')),
                    tests_passed INTEGER,
                    tests_failed INTEGER,
                    validation_metrics TEXT NOT NULL,
                    errors TEXT NOT NULL,
                    warnings TEXT NOT NULL,
                    git_commit TEXT,
                    artifact_checksums TEXT NOT NULL,
                    evidence_links TEXT NOT NULL,
                    scope_key TEXT NOT NULL,
                    source TEXT NOT NULL,
                    historical INTEGER NOT NULL DEFAULT 0,
                    record_fingerprint TEXT UNIQUE
                )
            """)
            db.execute("CREATE INDEX IF NOT EXISTS idx_execution_agent_time ON executions(agent_id, event_timestamp)")
            db.execute("CREATE INDEX IF NOT EXISTS idx_execution_scope ON executions(agent_id, scope_key, event_timestamp)")
            db.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            db.execute("COMMIT")

    def metadata(self, key: str) -> str | None:
        with self.connect() as db:
            row = db.execute("SELECT value FROM metadata WHERE key=?", (key,)).fetchone()
        return row["value"] if row else None

    def set_metadata(self, key: str, value: str) -> None:
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("INSERT INTO metadata(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, value))
            db.execute("COMMIT")

    def start_execution(self, agent_id: str, task_description: str | None = None,
                        input_configuration: dict | None = None, scope_key: str = "default",
                        source: str = "live", execution_id: str | None = None,
                        checksums: dict | None = None) -> tuple[str, bool]:
        if agent_id not in AGENTS:
            raise ValueError(f"Unknown agent ID: {agent_id}")
        execution_id = execution_id or f"{agent_id}-{uuid.uuid4()}"
        started = now_iso()
        values = (
            execution_id, agent_id, AGENTS[agent_id], started, started, None, None,
            datetime.now().astimezone().tzname() or "local", task_description or TASKS[agent_id],
            canonical_json(input_configuration), "[]", "[]", "RUNNING", None, None, "{}", "[]", "[]",
            git_commit(self.root), canonical_json(checksums if checksums is not None else critical_checksums(self.root)),
            "[]", scope_key, source, 0, None,
        )
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            cursor = db.execute("INSERT OR IGNORE INTO executions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", values)
            db.execute("COMMIT")
        return execution_id, cursor.rowcount == 1

    def finalize_execution(self, execution_id: str, status: str, *, actions: list | None = None,
                           outputs: list | None = None, tests_passed: int | None = None,
                           tests_failed: int | None = None, validation_metrics: dict | None = None,
                           errors: list | None = None, warnings: list | None = None,
                           evidence_links: list | None = None, checksums: dict | None = None) -> bool:
        if status not in STATUSES - {"RUNNING"}:
            raise ValueError(f"Invalid final status: {status}")
        ended = now_iso()
        with self.connect() as db:
            row = db.execute("SELECT start_time,status FROM executions WHERE execution_id=?", (execution_id,)).fetchone()
            if row is None:
                return False
            start = datetime.fromisoformat(row["start_time"])
            duration = max(0.0, (datetime.fromisoformat(ended) - start).total_seconds())
            db.execute("BEGIN IMMEDIATE")
            cursor = db.execute("""UPDATE executions SET end_time=?,duration_seconds=?,actions_performed=?,output_paths=?,
                status=?,tests_passed=?,tests_failed=?,validation_metrics=?,errors=?,warnings=?,artifact_checksums=?,evidence_links=?
                WHERE execution_id=? AND status='RUNNING'""",
                (ended, duration, canonical_json(actions or []), canonical_json(outputs or []), status,
                 tests_passed, tests_failed, canonical_json(validation_metrics), canonical_json(errors or []),
                 canonical_json(warnings or []), canonical_json(checksums if checksums is not None else critical_checksums(self.root)),
                 canonical_json(evidence_links or []), execution_id))
            db.execute("COMMIT")
        return cursor.rowcount == 1

    def import_record(self, record: dict, fingerprint: str) -> bool:
        if record["status"] not in STATUSES - {"RUNNING"}:
            raise ValueError("Historical record requires a final status")
        agent_id = record["agent_id"]
        if agent_id not in AGENTS:
            raise ValueError(f"Unknown agent ID: {agent_id}")
        execution_id = record.get("execution_id") or f"historical-{agent_id}-{uuid.uuid4()}"
        timestamp = record["event_timestamp"]
        values = (
            execution_id, agent_id, AGENTS[agent_id], timestamp, record.get("start_time"), record.get("end_time"),
            record.get("duration_seconds"), record.get("timezone", "unavailable"), record.get("task_description", TASKS[agent_id]),
            canonical_json(record.get("input_configuration")), canonical_json(record.get("actions_performed", [])),
            canonical_json(record.get("output_paths", [])), record["status"], record.get("tests_passed"),
            record.get("tests_failed"), canonical_json(record.get("validation_metrics")),
            canonical_json(record.get("errors", [])), canonical_json(record.get("warnings", [])),
            record.get("git_commit"), canonical_json(record.get("artifact_checksums")),
            canonical_json(record.get("evidence_links", [])), record.get("scope_key", "historical-unavailable"),
            "historical-reconstructed", 1, fingerprint,
        )
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            cursor = db.execute("INSERT OR IGNORE INTO executions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", values)
            db.execute("COMMIT")
        return cursor.rowcount == 1

    def records(self, agent_id: str | None = None) -> list[dict]:
        query = "SELECT * FROM executions"
        values: tuple = ()
        if agent_id:
            query += " WHERE agent_id=?"; values = (agent_id,)
        query += " ORDER BY event_timestamp, execution_id"
        with self.connect() as db:
            rows = db.execute(query, values).fetchall()
        output = []
        json_fields = ("input_configuration", "actions_performed", "output_paths", "validation_metrics",
                       "errors", "warnings", "artifact_checksums", "evidence_links")
        for row in rows:
            item = dict(row)
            for field in json_fields:
                item[field] = json.loads(item[field])
            output.append(item)
        return output

    def summary(self) -> dict:
        rows = self.records()
        return {
            "total_agents": len(AGENTS), "total_executions": len(rows),
            "successful": sum(r["status"] == "PASS" for r in rows),
            "failed": sum(r["status"] == "FAIL" for r in rows),
            "partial": sum(r["status"] == "PARTIAL" for r in rows),
            "skipped": sum(r["status"] == "SKIPPED" for r in rows),
        }


def comparable_change(previous: dict, latest: dict) -> dict:
    if previous["agent_id"] != latest["agent_id"] or previous["scope_key"] != latest["scope_key"]:
        return {"comparable": False, "reason": "Different agent or execution scope", "changes": []}
    changes = []
    metrics = (
        ("tests_passed", 1), ("tests_failed", -1), ("errors_count", -1),
        ("validation_passes", 1), ("validation_failures", -1), ("generated_artifacts", 1),
    )
    previous_values = dict(previous.get("validation_metrics") or {})
    latest_values = dict(latest.get("validation_metrics") or {})
    previous_values.update({"tests_passed": previous.get("tests_passed"), "tests_failed": previous.get("tests_failed")})
    latest_values.update({"tests_passed": latest.get("tests_passed"), "tests_failed": latest.get("tests_failed")})
    for name, direction in metrics:
        old, new = previous_values.get(name), latest_values.get(name)
        if not isinstance(old, (int, float)) or not isinstance(new, (int, float)):
            continue
        delta = new - old
        classification = "unchanged" if delta == 0 else ("improvement" if delta * direction > 0 else "regression")
        changes.append({"metric": name, "previous": old, "latest": new, "delta": delta, "classification": classification})
    old_duration, new_duration = previous.get("duration_seconds"), latest.get("duration_seconds")
    if isinstance(old_duration, (int, float)) and isinstance(new_duration, (int, float)):
        delta = new_duration - old_duration
        changes.append({"metric": "duration_seconds", "previous": old_duration, "latest": new_duration,
                        "delta": delta, "classification": "unchanged" if abs(delta) < 1e-9 else ("faster" if delta < 0 else "slower")})
    return {"comparable": True, "reason": "Same agent and scope", "changes": changes}


def progress_by_agent(records: list[dict]) -> dict[str, dict]:
    result = {}
    for agent_id in AGENTS:
        rows = [r for r in records if r["agent_id"] == agent_id and r["status"] != "RUNNING"]
        if not rows:
            result[agent_id] = {"latest": None, "comparison": None, "recorded_executions": 0}
            continue
        latest = rows[-1]
        comparable = [r for r in rows[:-1] if r["scope_key"] == latest["scope_key"]]
        result[agent_id] = {"latest": latest,
                            "comparison": comparable_change(comparable[-1], latest) if comparable else None,
                            "recorded_executions": len(rows)}
    return result
