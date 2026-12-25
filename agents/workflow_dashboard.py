#!/usr/bin/env python3
"""Read-only dashboard queries and allowlisted workflow launching helpers."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    from .progress_tracker import AGENTS
    from .workflow_definitions import DEMONSTRATION_WORKFLOW, FULL_VALIDATION_WORKFLOW
    from .workflow_engine import WorkflowEngine
    from .workflow_store import WorkflowStore
except ImportError:
    from progress_tracker import AGENTS
    from workflow_definitions import DEMONSTRATION_WORKFLOW, FULL_VALIDATION_WORKFLOW
    from workflow_engine import WorkflowEngine
    from workflow_store import WorkflowStore


STATUS_COLORS = {
    "PASS": "#35C98A", "FAIL": "#FF6678", "RUNNING": "#FFBE55",
    "PENDING": "#667085", "READY": "#4F8CFF", "RETRY_WAIT": "#4F8CFF",
    "SKIPPED": "#414957", "PARTIAL": "#FFBE55", "CANCELLED": "#667085",
}
LAUNCH_TYPES = {"demo": DEMONSTRATION_WORKFLOW, "full": FULL_VALIDATION_WORKFLOW}


def status_color(status: str) -> str:
    return STATUS_COLORS.get(status, "#667085")


def _decode(value: Any, default: Any) -> Any:
    if value in (None, ""):
        return default
    if isinstance(value, (dict, list)):
        return value
    try:
        return json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return default


def _duration(started: str | None, completed: str | None) -> float | None:
    if not started or not completed:
        return None
    try:
        return max(0.0, (datetime.fromisoformat(completed) - datetime.fromisoformat(started)).total_seconds())
    except (TypeError, ValueError):
        return None


def workflow_snapshot(db_path: Path) -> dict:
    """Return normalized workflow/dashboard data; tolerate an empty database."""
    path = Path(db_path)
    if not path.exists():
        return {"summary": _empty_summary(), "workflows": [], "executions": []}
    with sqlite3.connect(path) as db:
        db.row_factory = sqlite3.Row
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        needed = {"workflows", "workflow_tasks", "task_dependencies", "agent_messages"}
        if not needed.issubset(tables):
            return {"summary": _empty_summary(), "workflows": [], "executions": []}
        workflow_rows = db.execute("SELECT * FROM workflows ORDER BY created_at DESC,workflow_id DESC").fetchall()
        executions = db.execute("SELECT * FROM executions ORDER BY event_timestamp,execution_id").fetchall() if "executions" in tables else []
        workflows = []
        for raw in workflow_rows:
            item = dict(raw)
            tasks = [dict(row) for row in db.execute(
                "SELECT * FROM workflow_tasks WHERE workflow_id=? ORDER BY created_at,task_id", (item["workflow_id"],)
            )]
            for task in tasks:
                for field, default in (("input_configuration", {}), ("output_summary", {}), ("error_information", {})):
                    task[field] = _decode(task.get(field), default)
                task["duration_seconds"] = _duration(task.get("started_at"), task.get("completed_at"))
                task["dependencies"] = [dict(row) for row in db.execute(
                    """SELECT d.*,p.task_key AS dependency_task_key,p.agent_id AS dependency_agent_id,
                              p.status AS dependency_status
                       FROM task_dependencies d JOIN workflow_tasks p ON p.task_id=d.depends_on_task_id
                       WHERE d.task_id=? ORDER BY p.task_key""", (task["task_id"],)
                )]
            messages = [dict(row) for row in db.execute(
                "SELECT * FROM agent_messages WHERE workflow_id=? ORDER BY timestamp,message_id", (item["workflow_id"],)
            )]
            for message in messages:
                for field, default in (("dependency_information", []), ("payload", {}),
                                       ("artifact_references", []), ("error_information", None)):
                    message[field] = _decode(message.get(field), default)
            item["configuration"] = _decode(item.get("configuration"), {})
            item["duration_seconds"] = _duration(item.get("started_at"), item.get("completed_at"))
            item["tasks"] = tasks
            item["messages"] = messages
            item["handoff_count"] = sum(m["message_type"] == "TASK_HANDOFF" for m in messages)
            item["retry_count"] = sum(m["message_type"] == "RETRY_REQUEST" for m in messages)
            item["evidence_count"] = sum(len(m["artifact_references"]) for m in messages if m["message_type"] == "EVIDENCE_READY")
            workflows.append(item)
        summary = {
            "total_workflows": len(workflows),
            "successful_workflows": sum(w["status"] == "PASS" for w in workflows),
            "failed_workflows": sum(w["status"] == "FAIL" for w in workflows),
            "active_workflows": sum(w["status"] in {"PENDING", "RUNNING"} for w in workflows),
            "total_messages": sum(len(w["messages"]) for w in workflows),
            "automatic_handoffs": sum(w["handoff_count"] for w in workflows),
            "agent_executions": len(executions),
            "workflow_executions": sum((row["source"] == "workflow-engine") for row in executions),
            "historical_executions": sum(bool(row["historical"]) for row in executions),
            "retry_attempts": sum(w["retry_count"] for w in workflows),
        }
    return {"summary": summary, "workflows": workflows, "executions": [dict(row) for row in executions]}


def _empty_summary() -> dict:
    return {key: 0 for key in ("total_workflows", "successful_workflows", "failed_workflows",
        "active_workflows", "total_messages", "automatic_handoffs", "agent_executions",
        "workflow_executions", "historical_executions", "retry_attempts")}


def select_workflows(workflows: list[dict], mode: str) -> list[dict]:
    if mode == "Successful workflows":
        return [w for w in workflows if w["status"] == "PASS"]
    if mode == "Failed workflows":
        return [w for w in workflows if w["status"] == "FAIL"]
    if mode == "Latest workflow":
        return workflows[:1]
    return workflows


def filter_messages(messages: list[dict], agent: str = "All", message_type: str = "All") -> list[dict]:
    selected = []
    for message in messages:
        if agent != "All" and agent not in {message["sender_agent_id"], message["receiver_agent_id"]}:
            continue
        if message_type != "All" and message["message_type"] != message_type:
            continue
        selected.append(message)
    return sorted(selected, key=lambda item: (item["timestamp"], item["message_id"]))


def graph_data(workflow: dict) -> dict:
    nodes = [{"task_id": task["task_id"], "task_key": task["task_key"], "agent_id": task["agent_id"],
              "agent_name": AGENTS.get(task["agent_id"], task["agent_id"]), "status": task["status"],
              "duration_seconds": task["duration_seconds"], "attempt_count": task["attempt_count"],
              "color": status_color(task["status"])} for task in workflow.get("tasks", [])]
    handoffs = {(m.get("task_id"), m.get("receiver_agent_id")) for m in workflow.get("messages", [])
                if m.get("message_type") == "TASK_HANDOFF"}
    edges = []
    for task in workflow.get("tasks", []):
        for dep in task.get("dependencies", []):
            edges.append({"source": dep["depends_on_task_id"], "target": task["task_id"],
                          "required": bool(dep["required"]),
                          "handoff_recorded": (task["task_id"], task["agent_id"]) in handoffs})
    return {"nodes": nodes, "edges": edges}


def active_workflow_exists(snapshot: dict) -> bool:
    return any(w["status"] in {"PENDING", "RUNNING"} for w in snapshot.get("workflows", []))


def launch_workflow(root: Path, workflow_type: str) -> dict:
    """Launch one fixed workflow type. No caller-supplied command is executed."""
    if workflow_type not in LAUNCH_TYPES:
        raise ValueError("Workflow type is not allowlisted")
    root = Path(root).resolve()
    store = WorkflowStore(root)
    snapshot = workflow_snapshot(store.db_path)
    if active_workflow_exists(snapshot):
        raise RuntimeError("A workflow is already active")
    engine = WorkflowEngine(root, store=store)
    definition = LAUNCH_TYPES[workflow_type]
    workflow_id = engine.create(definition, configuration={"source": "streamlit-dashboard", "definition": definition.name})
    result = engine.run(workflow_id)
    return {"workflow_id": workflow_id, **result}
