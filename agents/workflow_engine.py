#!/usr/bin/env python3
"""Dependency-aware orchestration for the project's deterministic task agents."""
from __future__ import annotations

import argparse
import json
import uuid
import hashlib
from pathlib import Path

try:
    from .agent_adapter import AgentAdapter
    from .message_schema import AgentMessage
    from .workflow_definitions import DEMONSTRATION_WORKFLOW, FULL_VALIDATION_WORKFLOW, WorkflowDefinition
    from .workflow_store import WorkflowStore
except ImportError:  # Direct execution: python3 agents/workflow_engine.py ...
    from agent_adapter import AgentAdapter
    from message_schema import AgentMessage
    from workflow_definitions import DEMONSTRATION_WORKFLOW, FULL_VALIDATION_WORKFLOW, WorkflowDefinition
    from workflow_store import WorkflowStore


TERMINAL_TASKS = {"PASS", "FAIL", "SKIPPED"}


class WorkflowEngine:
    def __init__(self, root: Path, store: WorkflowStore | None = None,
                 adapter: AgentAdapter | None = None):
        self.root = Path(root).resolve()
        self.store = store or WorkflowStore(self.root)
        self.adapter = adapter or AgentAdapter(self.root)

    def _message(self, workflow_id: str, message_type: str, *, receiver: str,
                 task_id: str | None = None, sender: str = "coordinator",
                 execution_id: str | None = None, dependencies: list | None = None,
                 payload: dict | None = None, artifacts: list | tuple | None = None,
                 error: dict | None = None) -> AgentMessage:
        message = AgentMessage.create(
            workflow_id=workflow_id, correlation_id=workflow_id,
            sender_agent_id=sender, receiver_agent_id=receiver,
            message_type=message_type, task_id=task_id,
            execution_id=execution_id, dependencies=dependencies,
            payload=payload, artifacts=artifacts, status="DELIVERED", error=error,
        )
        if not self.store.record_message(message):
            raise RuntimeError(f"Duplicate message rejected: {message.message_id}")
        return message

    def create(self, definition: WorkflowDefinition, workflow_id: str | None = None,
               configuration: dict | None = None) -> str:
        workflow_id = workflow_id or f"workflow-{uuid.uuid4()}"
        if not self.store.create_workflow(workflow_id, definition.name, configuration or {}):
            raise ValueError(f"Workflow already exists: {workflow_id}")
        ids = {spec.task_key: f"{workflow_id}:{spec.task_key}" for spec in definition.tasks}
        for spec in definition.tasks:
            created = self.store.add_task(
                workflow_id, ids[spec.task_key], spec.task_key, spec.agent_id,
                spec.task_type, dict(spec.input_configuration), spec.max_attempts,
            )
            if not created:
                raise RuntimeError(f"Duplicate task rejected: {spec.task_key}")
        for spec in definition.tasks:
            for dependency in spec.dependencies:
                if dependency.task_key not in ids:
                    raise ValueError(f"Unknown dependency {dependency.task_key} for {spec.task_key}")
                self.store.add_dependency(
                    ids[spec.task_key], ids[dependency.task_key],
                    dependency.required, dependency.required_status,
                )
        for spec in definition.tasks:
            deps = self.store.dependencies(ids[spec.task_key])
            self._message(
                workflow_id, "TASK_REQUEST", receiver=spec.agent_id, task_id=ids[spec.task_key],
                dependencies=deps, payload={"task_key": spec.task_key, "task_type": spec.task_type,
                                            "max_attempts": spec.max_attempts},
            )
        return workflow_id

    def _block_failed_dependents(self, workflow_id: str) -> int:
        blocked = 0
        for task in self.store.tasks(workflow_id):
            if task["status"] not in {"PENDING", "RETRY_WAIT"}:
                continue
            if self.store.dependency_state(task["task_id"]) != "BLOCKED":
                continue
            deps = self.store.dependencies(task["task_id"])
            reason = {"reason": "Required dependency failed or was skipped", "dependencies": deps}
            self.store.transition_task(task["task_id"], "SKIPPED", error=reason)
            self._message(
                workflow_id, "TASK_BLOCKED", receiver=task["agent_id"], task_id=task["task_id"],
                dependencies=deps, payload={"status": "SKIPPED"}, error=reason,
            )
            blocked += 1
        return blocked

    def _ready_tasks(self, workflow_id: str) -> list[dict]:
        ready = []
        for task in self.store.tasks(workflow_id):
            if task["status"] not in {"PENDING", "RETRY_WAIT"}:
                continue
            if self.store.dependency_state(task["task_id"]) == "SATISFIED":
                self.store.transition_task(task["task_id"], "READY")
                current = self.store.task(task["task_id"])
                deps = self.store.dependencies(task["task_id"])
                evidence = []
                for dependency in deps:
                    upstream = self.store.task(dependency["depends_on_task_id"])
                    artifacts = []
                    for path in (upstream.get("output_summary") or {}).get("output_paths", []):
                        full = self.root / path
                        if full.is_file():
                            artifacts.append({"path": path, "sha256": hashlib.sha256(full.read_bytes()).hexdigest()})
                    evidence.append({
                        "task_id": upstream["task_id"], "task_key": upstream["task_key"],
                        "agent_id": upstream["agent_id"], "status": upstream["status"],
                        "required": bool(dependency["required"]), "artifacts": artifacts,
                    })
                configuration = dict(current["input_configuration"] or {})
                configuration["upstream_evidence"] = evidence
                self.store.set_task_input_configuration(task["task_id"], configuration)
                current = self.store.task(task["task_id"])
                self._message(
                    workflow_id, "TASK_HANDOFF", receiver=task["agent_id"], task_id=task["task_id"],
                    dependencies=deps, payload={"attempt": current["attempt_count"] + 1,
                                                "task_type": task["task_type"],
                                                "upstream_artifact_count": sum(len(x["artifacts"]) for x in evidence)},
                    artifacts=[artifact for item in evidence for artifact in item["artifacts"]],
                )
                ready.append(current)
        return ready

    def _run_task(self, workflow_id: str, task: dict) -> None:
        self.store.transition_task(task["task_id"], "RUNNING", increment_attempt=True)
        running = self.store.task(task["task_id"])
        self._message(
            workflow_id, "TASK_ACCEPTED", receiver="coordinator", sender=task["agent_id"],
            task_id=task["task_id"], payload={"attempt": running["attempt_count"]},
        )
        result = self.adapter.run(
            task["agent_id"], workflow_id, task["task_id"], task["task_type"],
            task["input_configuration"],
        )
        if result.status == "PASS":
            summary = {"returncode": result.returncode, "output_paths": list(result.output_paths)}
            self.store.transition_task(task["task_id"], "PASS", output=summary,
                                       execution_id=result.execution_id)
            if result.output_paths:
                self._message(
                    workflow_id, "EVIDENCE_READY", receiver="coordinator", sender=task["agent_id"],
                    task_id=task["task_id"], execution_id=result.execution_id,
                    payload={"artifact_count": len(result.output_paths)},
                    artifacts=[{"path": path} for path in result.output_paths],
                )
            self._message(
                workflow_id, "TASK_COMPLETED", receiver="coordinator", sender=task["agent_id"],
                task_id=task["task_id"], execution_id=result.execution_id,
                payload={"status": "PASS", **summary}, artifacts=[{"path": p} for p in result.output_paths],
            )
            return
        error = {"reason": result.error or f"Process exit code {result.returncode}",
                 "returncode": result.returncode}
        if running["attempt_count"] < running["max_attempts"]:
            self.store.transition_task(task["task_id"], "RETRY_WAIT",
                                       execution_id=result.execution_id, error=error)
            self._message(
                workflow_id, "RETRY_REQUEST", receiver=task["agent_id"], task_id=task["task_id"],
                execution_id=result.execution_id, payload={"next_attempt": running["attempt_count"] + 1,
                                                           "max_attempts": running["max_attempts"]},
                error=error,
            )
        else:
            self.store.transition_task(task["task_id"], "FAIL",
                                       execution_id=result.execution_id, error=error)
            self._message(
                workflow_id, "TASK_COMPLETED", receiver="coordinator", sender=task["agent_id"],
                task_id=task["task_id"], execution_id=result.execution_id,
                payload={"status": "FAIL"}, error=error,
            )

    def run(self, workflow_id: str) -> dict:
        workflow = self.store.workflow(workflow_id)
        if workflow is None:
            raise KeyError(f"Unknown workflow: {workflow_id}")
        if workflow["status"] in {"PASS", "FAIL", "PARTIAL", "CANCELLED"}:
            return self.summary(workflow_id)
        self.store.set_workflow_status(workflow_id, "RUNNING")
        recovered = self.store.recover_interrupted(workflow_id)
        for item in recovered:
            task = self.store.task(item["task_id"])
            if item["status"] == "RETRY_WAIT":
                self._message(
                    workflow_id, "RETRY_REQUEST", receiver=task["agent_id"], task_id=task["task_id"],
                    payload={"reason": "workflow recovery", "next_attempt": task["attempt_count"] + 1},
                )
        while True:
            changed = self._block_failed_dependents(workflow_id)
            ready = self._ready_tasks(workflow_id)
            for task in ready:
                self._run_task(workflow_id, task)
                changed += 1
            tasks = self.store.tasks(workflow_id)
            if all(task["status"] in TERMINAL_TASKS for task in tasks):
                break
            if changed == 0:
                waiting = [t["task_id"] for t in tasks if t["status"] not in TERMINAL_TASKS]
                raise RuntimeError(f"Workflow cannot make progress; waiting tasks: {waiting}")
        statuses = [task["status"] for task in self.store.tasks(workflow_id)]
        if "FAIL" in statuses:
            final = "FAIL"
        elif "SKIPPED" in statuses:
            final = "PARTIAL"
        else:
            final = "PASS"
        reason = f"Task states: {dict((status, statuses.count(status)) for status in sorted(set(statuses)))}"
        self.store.set_workflow_status(workflow_id, final, decision=final, reason=reason)
        self._message(
            workflow_id, "WORKFLOW_DECISION", receiver="coordinator",
            payload={"status": final, "task_statuses": statuses, "reason": reason},
        )
        return self.summary(workflow_id)

    def summary(self, workflow_id: str) -> dict:
        workflow = self.store.workflow(workflow_id)
        tasks = self.store.tasks(workflow_id)
        messages = self.store.messages(workflow_id)
        return {
            "workflow_id": workflow_id, "workflow_type": workflow["workflow_type"],
            "status": workflow["status"], "tasks": tasks,
            "message_count": len(messages), "messages": messages,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("demo", "full", "resume", "status", "migrate"))
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--workflow-id")
    args = parser.parse_args()
    root = args.root.resolve()
    store = WorkflowStore(root)
    if args.command == "migrate":
        print(json.dumps({"migration": "002_workflows.sql", "integrity": store.integrity_check()}, indent=2))
        return 0
    engine = WorkflowEngine(root, store=store)
    if args.command in {"demo", "full"}:
        definition = DEMONSTRATION_WORKFLOW if args.command == "demo" else FULL_VALIDATION_WORKFLOW
        workflow_id = engine.create(definition, args.workflow_id,
                                    {"source": "command-line", "definition": definition.name})
        result = engine.run(workflow_id)
    else:
        if not args.workflow_id:
            parser.error(f"{args.command} requires --workflow-id")
        result = engine.run(args.workflow_id) if args.command == "resume" else engine.summary(args.workflow_id)
    print(json.dumps(result, indent=2, default=str))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

