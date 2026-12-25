#!/usr/bin/env python3
"""Invoke existing deterministic agents and return validated execution evidence."""
from __future__ import annotations

import json
import os
import re
import hashlib
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

try:
    from .progress_tracker import ProgressTracker, TASKS, critical_checksums
except ImportError:
    from progress_tracker import ProgressTracker, TASKS, critical_checksums


AGENT_SCRIPTS = {
    "codegen": "agents/code_generation/run.py",
    "implementation": "agents/implementation/run.py",
    "debugging": "agents/debugging/run.py",
    "testing": "agents/testing/run.py",
    "frontend": "agents/frontend_development/run.py",
    "backend": "agents/backend_development/run.py",
    "data": "agents/data_diagnostics/run.py",
    "test": "agents/test_evaluation/run.py",
}

AGENT_OUTPUTS = {
    "codegen": ["reports/agent_validation/agent_1_code_generation.md", "reports/agent_validation/codegen_execution.json"],
    "implementation": ["reports/agent_validation/agent_2_implementation.md", "reports/agent_validation/implementation_execution.json"],
    "debugging": ["reports/agent_validation/agent_3_debugging.md", "reports/agent_validation/debugging_execution.json"],
    "testing": ["reports/agent_validation/agent_4_testing.md", "reports/agent_validation/agent_4_testing.log", "reports/agent_validation/testing_execution.json"],
    "frontend": ["reports/agent_validation/agent_5_frontend.md", "reports/agent_validation/frontend_component_inventory.json", "reports/agent_validation/frontend_execution.json"],
    "backend": ["reports/agent_validation/agent_6_backend.md", "reports/agent_validation/backend_validation.json", "reports/agent_validation/backend_execution.json"],
    "data": ["reports/data_diagnostics/integrity.json", "reports/data_diagnostics/diagnostic_summary.md", "reports/data_diagnostics/eviction_examples.md"],
    "test": ["reports/test_evaluation/integrity.json", "reports/test_evaluation/tests.log", "reports/test_evaluation/performance_comparison.csv", "reports/test_evaluation/summary.md"],
}


@dataclass(frozen=True)
class AdapterResult:
    agent_id: str
    execution_id: str
    returncode: int
    status: str
    output_paths: tuple[str, ...]
    stdout: str
    stderr: str
    error: str | None = None


class AgentAdapter:
    def __init__(self, root: Path, runner: Callable | None = None,
                 tracker: ProgressTracker | None = None):
        self.root = Path(root).resolve()
        self.runner = runner or subprocess.run
        self.tracker = tracker or ProgressTracker(self.root)

    def run(self, agent_id: str, workflow_id: str, task_id: str,
            task_type: str, input_configuration: dict | None = None) -> AdapterResult:
        if agent_id not in AGENT_SCRIPTS:
            raise ValueError(f"Unsupported agent: {agent_id}")
        command = [sys.executable, str(self.root / AGENT_SCRIPTS[agent_id]), "--root", str(self.root)]
        configuration = {
            "workflow_id": workflow_id, "task_id": task_id, "task_type": task_type,
            "command": command, **(input_configuration or {}),
        }
        execution_id, inserted = self.tracker.start_execution(
            agent_id, TASKS[agent_id], configuration, scope_key=f"workflow:{workflow_id}",
            source="workflow-engine", checksums={"before": critical_checksums(self.root)},
        )
        if not inserted:
            raise RuntimeError(f"Duplicate execution ID: {execution_id}")
        env = os.environ.copy()
        env["AGENT_TRACKING_MANAGED"] = "1"
        task_key = task_id.split(":", 1)[-1]
        workflow_dir = self.root / "reports/phase3/workflows" / workflow_id
        context_path = workflow_dir / "contexts" / f"{task_key}.json"
        context_path.parent.mkdir(parents=True, exist_ok=True)
        context = {
            "schema_version": 1, "workflow_id": workflow_id, "task_id": task_id,
            "task_key": task_key, "agent_id": agent_id, "task_type": task_type,
            "dependencies": configuration.get("upstream_evidence", []),
        }
        context_path.write_text(json.dumps(context, indent=2, sort_keys=True) + "\n")
        env["AGENT_WORKFLOW_CONTEXT"] = str(context_path)
        stdout = stderr = ""
        returncode = 1
        launch_error = None
        try:
            completed = self.runner(command, cwd=self.root, env=env, text=True,
                                    capture_output=True, timeout=900)
            returncode = int(completed.returncode)
            stdout = completed.stdout or ""
            stderr = completed.stderr or ""
        except Exception as exc:
            launch_error = f"{type(exc).__name__}: {exc}"
        source_outputs = [path for path in AGENT_OUTPUTS[agent_id] if (self.root / path).is_file()]
        receipt = workflow_dir / "receipts" / f"{task_key}.json"
        if receipt.is_file():
            source_outputs.append(str(receipt.relative_to(self.root)))
        snapshot_dir = workflow_dir / "artifacts" / task_key
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        outputs = []
        for rel in source_outputs:
            source = self.root / rel
            target = snapshot_dir / source.name
            shutil.copy2(source, target)
            outputs.append(str(target.relative_to(self.root)))
        outputs = tuple(outputs)
        errors = []
        if launch_error:
            errors.append(launch_error)
        elif returncode:
            detail = (stderr.strip() or stdout.strip())[-2000:]
            errors.append(f"Agent process exited with code {returncode}" +
                          (f": {detail}" if detail else ""))
        status = "PASS" if returncode == 0 and not errors else "FAIL"
        tests_passed = None
        combined = stdout + "\n" + stderr
        match = re.search(r"Ran (\d+) tests", combined)
        if match:
            tests_passed = int(match.group(1)) if status == "PASS" else 0
        self.tracker.finalize_execution(
            execution_id, status, actions=[" ".join(command)], outputs=list(outputs),
            tests_passed=tests_passed, tests_failed=0 if tests_passed is not None and status == "PASS" else None,
            validation_metrics={"returncode": returncode, "generated_artifacts": len(outputs),
                                "errors_count": len(errors)}, errors=errors,
            warnings=[], evidence_links=list(outputs),
            checksums={"after": critical_checksums(self.root)},
        )
        return AdapterResult(agent_id, execution_id, returncode, status, outputs,
                             stdout, stderr, launch_error or (errors[0] if errors else None))

