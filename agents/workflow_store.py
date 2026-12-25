#!/usr/bin/env python3
"""Transactional persistence for dependency-aware deterministic workflows."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable

try:
    from .message_schema import AgentMessage, now_iso
except ImportError:  # Direct script/module execution from agents/.
    from message_schema import AgentMessage, now_iso


WORKFLOW_STATUSES = frozenset({"PENDING", "RUNNING", "PASS", "FAIL", "PARTIAL", "CANCELLED"})
TASK_STATUSES = frozenset({"PENDING", "READY", "RUNNING", "PASS", "FAIL", "SKIPPED", "RETRY_WAIT"})
TASK_TRANSITIONS = {
    "PENDING": {"READY", "SKIPPED"},
    "READY": {"RUNNING", "SKIPPED"},
    "RUNNING": {"PASS", "FAIL", "RETRY_WAIT"},
    "RETRY_WAIT": {"READY", "FAIL", "SKIPPED"},
    "PASS": set(), "FAIL": set(), "SKIPPED": set(),
}


def canonical_json(value: Any) -> str:
    return json.dumps(value if value is not None else {}, sort_keys=True,
                      separators=(",", ":"), default=str)


class WorkflowStore:
    def __init__(self, root: Path, db_path: Path | None = None, migration_path: Path | None = None):
        self.root = Path(root).resolve()
        self.db_path = Path(db_path) if db_path else self.root / "reports/agent_progress/agent_progress.sqlite3"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.migration_path = migration_path or Path(__file__).with_name("migrations") / "002_workflows.sql"
        self._local = threading.local()
        self.initialize()

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.db_path, timeout=30, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA busy_timeout=30000")
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=FULL")
        try:
            yield db
        finally:
            db.close()

    @contextmanager
    def transaction(self):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                yield db
            except Exception:
                db.execute("ROLLBACK")
                raise
            else:
                db.execute("COMMIT")

    def initialize(self) -> None:
        script = self.migration_path.read_text(encoding="utf-8")
        with self.connect() as db:
            db.executescript(script)

    def integrity_check(self) -> str:
        with self.connect() as db:
            return str(db.execute("PRAGMA integrity_check").fetchone()[0])

    def create_workflow(self, workflow_id: str, workflow_type: str,
                        configuration: dict | None = None) -> bool:
        stamp = now_iso()
        with self.transaction() as db:
            cursor = db.execute(
                "INSERT OR IGNORE INTO workflows(workflow_id,workflow_type,status,configuration,created_at,updated_at) VALUES(?,?,?,?,?,?)",
                (workflow_id, workflow_type, "PENDING", canonical_json(configuration), stamp, stamp),
            )
        return cursor.rowcount == 1

    def add_task(self, workflow_id: str, task_id: str, task_key: str, agent_id: str,
                 task_type: str, input_configuration: dict | None = None,
                 max_attempts: int = 1) -> bool:
        if max_attempts < 1:
            raise ValueError("max_attempts must be positive")
        stamp = now_iso()
        with self.transaction() as db:
            cursor = db.execute(
                """INSERT OR IGNORE INTO workflow_tasks(
                    task_id,workflow_id,task_key,agent_id,task_type,status,max_attempts,
                    input_configuration,created_at,updated_at)
                    VALUES(?,?,?,?,?,'PENDING',?,?,?,?)""",
                (task_id, workflow_id, task_key, agent_id, task_type, max_attempts,
                 canonical_json(input_configuration), stamp, stamp),
            )
        return cursor.rowcount == 1

    def add_dependency(self, task_id: str, depends_on_task_id: str,
                       required: bool = True, required_status: str = "PASS") -> bool:
        with self.transaction() as db:
            child = db.execute("SELECT workflow_id FROM workflow_tasks WHERE task_id=?", (task_id,)).fetchone()
            parent = db.execute("SELECT workflow_id FROM workflow_tasks WHERE task_id=?", (depends_on_task_id,)).fetchone()
            if child is None or parent is None:
                raise KeyError("Both dependency tasks must exist")
            if child["workflow_id"] != parent["workflow_id"]:
                raise ValueError("Dependencies must belong to the same workflow")
            cursor = db.execute(
                "INSERT OR IGNORE INTO task_dependencies(task_id,depends_on_task_id,required,required_status) VALUES(?,?,?,?)",
                (task_id, depends_on_task_id, int(required), required_status),
            )
        return cursor.rowcount == 1

    def record_message(self, message: AgentMessage) -> bool:
        value = message.to_dict()
        fingerprint = hashlib.sha256(message.to_json().encode("utf-8")).hexdigest()
        with self.transaction() as db:
            cursor = db.execute(
                """INSERT OR IGNORE INTO agent_messages(
                    message_id,workflow_id,execution_id,correlation_id,sender_agent_id,
                    receiver_agent_id,message_type,timestamp,task_id,dependency_information,
                    payload,artifact_references,status,error_information,record_fingerprint)
                    VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (value["message_id"], value["workflow_id"], value["execution_id"], value["correlation_id"],
                 value["sender_agent_id"], value["receiver_agent_id"], value["message_type"],
                 value["timestamp"], value["task_id"], canonical_json(value["dependencies"]),
                 canonical_json(value["payload"]), canonical_json(value["artifacts"]),
                 value["status"], canonical_json(value["error"]) if value["error"] is not None else None,
                 fingerprint),
            )
        return cursor.rowcount == 1

    def workflow(self, workflow_id: str) -> dict | None:
        with self.connect() as db:
            row = db.execute("SELECT * FROM workflows WHERE workflow_id=?", (workflow_id,)).fetchone()
        return dict(row) if row else None

    def tasks(self, workflow_id: str) -> list[dict]:
        with self.connect() as db:
            rows = db.execute(
                "SELECT * FROM workflow_tasks WHERE workflow_id=? ORDER BY created_at,task_id", (workflow_id,)
            ).fetchall()
        output = []
        for row in rows:
            item = dict(row)
            for field in ("input_configuration", "output_summary", "error_information"):
                item[field] = json.loads(item[field])
            output.append(item)
        return output

    def task(self, task_id: str) -> dict | None:
        with self.connect() as db:
            row = db.execute("SELECT * FROM workflow_tasks WHERE task_id=?", (task_id,)).fetchone()
        if row is None:
            return None
        item = dict(row)
        for field in ("input_configuration", "output_summary", "error_information"):
            item[field] = json.loads(item[field])
        return item

    def dependencies(self, task_id: str) -> list[dict]:
        with self.connect() as db:
            rows = db.execute(
                """SELECT d.*,p.status AS dependency_status,p.agent_id AS dependency_agent_id
                   FROM task_dependencies d JOIN workflow_tasks p ON p.task_id=d.depends_on_task_id
                   WHERE d.task_id=? ORDER BY d.depends_on_task_id""", (task_id,)
            ).fetchall()
        return [dict(row) for row in rows]

    def messages(self, workflow_id: str) -> list[dict]:
        with self.connect() as db:
            rows = db.execute(
                "SELECT * FROM agent_messages WHERE workflow_id=? ORDER BY timestamp,message_id", (workflow_id,)
            ).fetchall()
        output = []
        for row in rows:
            item = dict(row)
            for field in ("dependency_information", "payload", "artifact_references", "error_information"):
                item[field] = json.loads(item[field]) if item[field] is not None else None
            output.append(item)
        return output

    def set_workflow_status(self, workflow_id: str, status: str, *, decision: str | None = None,
                            reason: str | None = None) -> None:
        if status not in WORKFLOW_STATUSES:
            raise ValueError(f"Invalid workflow status: {status}")
        stamp = now_iso()
        started = stamp if status == "RUNNING" else None
        completed = stamp if status in {"PASS", "FAIL", "PARTIAL", "CANCELLED"} else None
        with self.transaction() as db:
            cursor = db.execute(
                """UPDATE workflows SET status=?,updated_at=?,started_at=COALESCE(started_at,?),
                   completed_at=COALESCE(?,completed_at),decision=COALESCE(?,decision),
                   decision_reason=COALESCE(?,decision_reason) WHERE workflow_id=?""",
                (status, stamp, started, completed, decision, reason, workflow_id),
            )
            if cursor.rowcount != 1:
                raise KeyError(f"Unknown workflow: {workflow_id}")

    def transition_task(self, task_id: str, status: str, *, output: dict | None = None,
                        execution_id: str | None = None, error: dict | None = None,
                        increment_attempt: bool = False) -> None:
        if status not in TASK_STATUSES:
            raise ValueError(f"Invalid task status: {status}")
        stamp = now_iso()
        with self.transaction() as db:
            current = db.execute("SELECT status FROM workflow_tasks WHERE task_id=?", (task_id,)).fetchone()
            if current is None:
                raise KeyError(f"Unknown task: {task_id}")
            if status not in TASK_TRANSITIONS[current["status"]]:
                raise ValueError(f"Invalid task transition {current['status']} -> {status}")
            started = stamp if status == "RUNNING" else None
            completed = stamp if status in {"PASS", "FAIL", "SKIPPED"} else None
            db.execute(
                """UPDATE workflow_tasks SET status=?,updated_at=?,
                   attempt_count=attempt_count+?,output_summary=?,latest_execution_id=COALESCE(?,latest_execution_id),
                   error_information=?,started_at=COALESCE(started_at,?),completed_at=? WHERE task_id=?""",
                (status, stamp, int(increment_attempt), canonical_json(output), execution_id,
                 canonical_json(error), started, completed, task_id),
            )

    def set_task_input_configuration(self, task_id: str, configuration: dict) -> None:
        """Persist the resolved evidence inputs before an agent is dispatched."""
        with self.transaction() as db:
            cursor = db.execute(
                "UPDATE workflow_tasks SET input_configuration=?,updated_at=? WHERE task_id=?",
                (canonical_json(configuration), now_iso(), task_id),
            )
            if cursor.rowcount != 1:
                raise KeyError(f"Unknown task: {task_id}")

    def dependency_state(self, task_id: str) -> str:
        deps = self.dependencies(task_id)
        required = [item for item in deps if item["required"]]
        if any(item["dependency_status"] in {"FAIL", "SKIPPED"} for item in required):
            return "BLOCKED"
        if all(item["dependency_status"] == item["required_status"] for item in required):
            return "SATISFIED"
        return "WAITING"

    def recover_interrupted(self, workflow_id: str) -> list[dict]:
        recovered = []
        for task in self.tasks(workflow_id):
            if task["status"] != "RUNNING":
                continue
            if task["attempt_count"] < task["max_attempts"]:
                self.transition_task(task["task_id"], "RETRY_WAIT",
                                     error={"reason": "Recovered interrupted RUNNING task"})
                outcome = "RETRY_WAIT"
            else:
                self.transition_task(task["task_id"], "FAIL",
                                     error={"reason": "Interrupted task exhausted retry limit"})
                outcome = "FAIL"
            recovered.append({"task_id": task["task_id"], "status": outcome})
        return recovered

