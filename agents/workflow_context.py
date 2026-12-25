#!/usr/bin/env python3
"""Validated evidence handoff consumed by deterministic workflow agents."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def consume_workflow_context(root: Path) -> dict:
    """Validate upstream artifacts and persist a receipt for workflow executions.

    Direct agent invocations have no context and remain supported. Workflow runs
    fail closed when a required artifact is missing, outside the project, or has
    a checksum mismatch.
    """
    root = Path(root).resolve()
    context_name = os.environ.get("AGENT_WORKFLOW_CONTEXT")
    if not context_name:
        return {"mode": "standalone", "consumed_artifacts": 0, "dependencies": []}
    context_path = Path(context_name).resolve()
    if not _inside(context_path, root) or not context_path.is_file():
        raise ValueError("Workflow context is missing or outside the project root")
    context = json.loads(context_path.read_text(encoding="utf-8"))
    consumed = []
    for dependency in context.get("dependencies", []):
        artifacts = dependency.get("artifacts", [])
        if dependency.get("required") and not artifacts:
            raise ValueError(f"Required dependency has no evidence: {dependency.get('task_key')}")
        for artifact in artifacts:
            path = (root / artifact["path"]).resolve()
            if not _inside(path, root):
                raise ValueError(f"Evidence path escapes project root: {artifact['path']}")
            if not path.is_file():
                raise FileNotFoundError(f"Upstream evidence is missing: {artifact['path']}")
            actual = sha256(path)
            if actual != artifact.get("sha256"):
                raise ValueError(f"Upstream evidence checksum mismatch: {artifact['path']}")
            consumed.append({"path": artifact["path"], "sha256": actual,
                             "source_task": dependency.get("task_key")})
    receipt = {
        "mode": "workflow",
        "schema_version": 1,
        "workflow_id": context["workflow_id"],
        "task_id": context["task_id"],
        "agent_id": context["agent_id"],
        "context_path": str(context_path.relative_to(root)),
        "dependencies": context.get("dependencies", []),
        "consumed_artifacts": consumed,
        "consumed_artifact_count": len(consumed),
    }
    receipt_path = root / "reports/phase3/workflows" / context["workflow_id"] / "receipts" / f"{context['task_key']}.json"
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    receipt["receipt_path"] = str(receipt_path.relative_to(root))
    return receipt
