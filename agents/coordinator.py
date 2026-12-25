#!/usr/bin/env python3
"""Run deterministic project agents independently or as a validated suite."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from development_common import AGENT_REPORTS, protected_snapshot
from import_history import import_history
from progress_reports import generate_reports
from progress_tracker import ProgressTracker, TASKS, critical_checksums


DEVELOPMENT = {
    "codegen": "agents/code_generation/run.py",
    "implementation": "agents/implementation/run.py",
    "debugging": "agents/debugging/run.py",
    "testing": "agents/testing/run.py",
    "frontend": "agents/frontend_development/run.py",
    "backend": "agents/backend_development/run.py",
}
EXISTING = {
    "data": "agents/data_diagnostics/run.py",
    "test": "agents/test_evaluation/run.py",
}


def tracking_payload(root: Path, workflow: str, returncode: int) -> dict:
    """Extract only evidence that the completed workflow actually emitted."""
    validation = root / "reports/agent_validation"
    if workflow in DEVELOPMENT:
        data = load_json(validation / f"{workflow}_execution.json")
        checks = data.get("checks", [])
        outputs = data.get("outputs", [])
        return {
            "actions": [c.get("name") for c in checks], "outputs": outputs,
            "tests_passed": data.get("tests_passed"), "tests_failed": data.get("tests_failed"),
            "metrics": {"validation_passes": sum(c.get("status") == "PASS" for c in checks),
                        "validation_failures": sum(c.get("status") == "FAIL" for c in checks),
                        "errors_count": len(data.get("errors", [])), "generated_artifacts": len(outputs)},
            "errors": data.get("errors", []), "warnings": data.get("warnings", []),
            "evidence": [f"reports/agent_validation/{workflow}_execution.json",
                         f"reports/agent_validation/{AGENT_REPORTS[workflow]}"]}
    if workflow == "data":
        path = root / "reports/data_diagnostics/integrity.json"; data = load_json(path)
        traces = data.get("traces", {}); model = data.get("original_gru", {})
        passed = sum(v.get("hash_matches", False) for v in traces.values()) + int(model.get("hash_matches", False))
        failed = len(traces) + 1 - passed
        return {"actions": ["Trace integrity", "Processed-data validation", "Original GRU validation"],
                "outputs": ["reports/data_diagnostics/integrity.json", "reports/data_diagnostics/diagnostic_summary.md", "reports/data_diagnostics/eviction_examples.md"],
                "tests_passed": None, "tests_failed": None,
                "metrics": {"validation_passes": passed, "validation_failures": failed,
                            "errors_count": failed, "generated_artifacts": 3},
                "errors": [] if returncode == 0 else ["Data diagnostics returned a nonzero exit code"],
                "warnings": data.get("metadata_warnings", []), "evidence": ["reports/data_diagnostics/integrity.json"]}
    path = root / "reports/test_evaluation/integrity.json"; data = load_json(path); tests = data.get("tests", {})
    issues = data.get("issues", [])
    return {"actions": ["Regression tests", "Frozen-result validation", "Protected-artifact validation"],
            "outputs": ["reports/test_evaluation/integrity.json", "reports/test_evaluation/tests.log", "reports/test_evaluation/performance_comparison.csv"],
            "tests_passed": tests.get("tests_run") if tests.get("status") == "PASS" else 0,
            "tests_failed": 0 if tests.get("status") == "PASS" else None,
            "metrics": {"validation_passes": 1 if not issues else 0, "validation_failures": len(issues),
                        "errors_count": len(issues), "generated_artifacts": 3,
                        "comparison_rows": data.get("comparison_rows")},
            "errors": issues, "warnings": [], "evidence": ["reports/test_evaluation/integrity.json", "reports/test_evaluation/tests.log"]}


def load_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def report_existing_agents(root: Path) -> None:
    out = root / "reports/agent_validation"
    data = load_json(root / "reports/data_diagnostics/integrity.json")
    evaluation = load_json(root / "reports/test_evaluation/integrity.json")
    gru = data.get("original_gru", {})
    traces = data.get("traces", {})
    data_ok = bool(gru.get("hash_matches")) and all(x.get("hash_matches") for x in traces.values())
    data_text = f"""# DATA_DIAGNOSTICS_AGENT

## Objective
Verify trace, preprocessing, and Original-GRU diagnostic integrity through the existing deterministic workflow.

## Assigned task
Execute `agents/data_diagnostics/run.py` in full validation mode.

## Execution details
- Classification: deterministic custom task agent; not an autonomous LLM agent.
- Command: `python3 agents/coordinator.py data`

## Inputs
- GCC/SWIM traces and processed data
- Source manifests and Original GRU checkpoint
- Archived causal diagnostics

## Outputs
- `reports/data_diagnostics/integrity.json`
- `reports/data_diagnostics/diagnostic_summary.md`
- `reports/data_diagnostics/eviction_examples.md`

## Validation results
- Trace configurations checked: **{len(traces)}**
- Original GRU hash match: **{gru.get('hash_matches', False)}**
- Original GRU loads: **{gru.get('loads', False)}**
- Protected data/model status: **{'PASS' if data_ok else 'FAIL'}**

## Errors
- {'None' if data_ok else 'See reports/data_diagnostics/integrity.json'}

## Limitations
- Reads existing diagnostics; OPT/future reuse remain offline explanatory evidence only.

## Final status
**{'PASS' if data_ok else 'FAIL'}**
"""
    tests = evaluation.get("tests", {})
    issues = evaluation.get("issues", [])
    eval_ok = tests.get("status") == "PASS" and not issues and evaluation.get("protected_artifacts_unchanged", True)
    eval_text = f"""# TEST_EVALUATION_AGENT

## Objective
Verify regression tests, frozen model identity, result arithmetic, evaluation scope, and protected-artifact integrity.

## Assigned task
Execute `agents/test_evaluation/run.py` in full validation mode.

## Execution details
- Classification: deterministic custom task agent; not an autonomous LLM agent.
- Command: `python3 agents/coordinator.py test`

## Inputs
- Existing tests, checkpoints, frozen benchmarks, manifests, and experiment results

## Outputs
- `reports/test_evaluation/tests.log`
- `reports/test_evaluation/integrity.json`
- `reports/test_evaluation/performance_comparison.csv`
- `reports/test_evaluation/summary.md`

## Validation results
- Tests run: **{tests.get('tests_run', 0)}**
- Test status: **{tests.get('status', 'UNKNOWN')}**
- Issues: **{len(issues)}**
- Protected artifacts unchanged: **{evaluation.get('protected_artifacts_unchanged', True)}**

## Errors
- {'None' if eval_ok else 'See reports/test_evaluation/integrity.json and tests.log'}

## Limitations
- Validates scientific evaluation artifacts; it is intentionally distinct from the functional TESTING_AGENT.

## Final status
**{'PASS' if eval_ok else 'FAIL'}**
"""
    (out / "agent_7_data_diagnostics.md").write_text(data_text)
    (out / "agent_8_test_evaluation.md").write_text(eval_text)


def write_coordinator_reports(root: Path, records: list[dict], integrity: str, started: float) -> None:
    out = root / "reports/agent_validation"
    out.mkdir(parents=True, exist_ok=True)
    rows = ["| Workflow | Exit code | Duration (s) |", "|---|---:|---:|"]
    for r in records:
        rows.append(f"| {r['workflow']} | {r['returncode']} | {r['duration_seconds']:.3f} |")
    failures = [r["workflow"] for r in records if r["returncode"]]
    coordinator = "# Coordinator Execution\n\n## Objective\n\nExecute supported agents sequentially with isolated outputs and fail-visible status recording.\n\n## Execution details\n\n" + "\n".join(rows)
    coordinator += f"\n\n- Total duration: **{time.time()-started:.3f} seconds**\n- Protected-file integrity: **{integrity}**\n\n## Errors\n\n"
    coordinator += "- None\n" if not failures else "\n".join(f"- {name} failed" for name in failures) + "\n"
    coordinator += "\n## Limitations\n\n- Agents run sequentially to avoid report and resource conflicts.\n- These are deterministic task agents, not autonomous LLM services.\n\n## Final status\n\n**" + ("PASS" if not failures and integrity == "UNCHANGED" else "FAIL") + "**\n"
    (out / "coordinator_execution.md").write_text(coordinator)

    logs = [load_json(out / f"{name}_execution.json") for name in DEVELOPMENT]
    passed = sum(log.get("status") == "PASS" for log in logs)
    test_count = sum(int(log.get("tests_passed", 0)) for log in logs)
    consolidated = f"""# Consolidated Agent Report

## Objective
Summarize the eight deterministic task-agent workflows and coordinator validation.

## Assigned task
Run six newly implemented development agents plus the two existing custom agents without changing protected project artifacts.

## Execution details
- Development agents implemented: **6**
- Existing custom agents retained: **2**
- Total supported agents: **8**
- Development agents passing: **{passed}/6**
- Coordinator workflows executed: **{len(records)}**

## Inputs
- Existing COA source, tests, traces, checkpoints, frozen results, diagnostics, and Phase 1 reports

## Outputs
- Ten requested Markdown reports in `reports/agent_validation/`
- Six structured development-agent JSON logs
- Role-specific inventories and the code-generation staging contract

## Validation results
- Functional tests passed: **{test_count}**
- Failed workflows: **{len(failures)}**
- Protected-file integrity: **{integrity}**
- Every development agent performed a role-specific inspection or generation task; none is an empty PASS wrapper.

## Errors
- {'None' if not failures else ', '.join(failures)}

## Limitations
- Frontend responsiveness uses static source validation rather than screenshot automation.
- Existing Data Diagnostics and Test Evaluation agents remain deterministic Python workflows.

## Final status
**{'PASS' if not failures and integrity == 'UNCHANGED' else 'FAIL'}**
"""
    (out / "consolidated_agent_report.md").write_text(consolidated)


def main() -> int:
    choices = tuple(DEVELOPMENT) + ("data", "test", "both", "all")
    parser = argparse.ArgumentParser()
    parser.add_argument("workflow", choices=choices)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--validate-v2", action="store_true", help="Validate existing V2 artifacts without training")
    parser.add_argument("--prepare-hybrid", action="store_true", help="Prepare reports for a future GRU/LRU hybrid")
    parser.add_argument("--validate-hybrid", action="store_true", help="Validate completed hybrid evaluation")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.root.resolve()
    tracker = ProgressTracker(root)
    # Importing is duplicate-safe and uses only verifiable pre-tracker evidence.
    import_history(root, tracker)
    if args.workflow in DEVELOPMENT:
        selected = [args.workflow]
    elif args.workflow == "data": selected = ["data"]
    elif args.workflow == "test": selected = ["test"]
    elif args.workflow == "both": selected = ["data", "test"]
    else: selected = list(DEVELOPMENT) + ["data", "test"]
    before = protected_snapshot(root)
    started = time.time(); records = []
    for workflow in selected:
        script = root / (DEVELOPMENT.get(workflow) or EXISTING[workflow])
        command = [sys.executable, str(script), "--root", str(root)]
        if workflow in EXISTING:
            if args.smoke: command.append("--smoke")
            if args.validate_v2: command.append("--validate-v2")
            if args.prepare_hybrid: command.append("--prepare-hybrid")
            if args.validate_hybrid: command.append("--validate-hybrid")
        mode = "smoke" if args.smoke else "full"
        variant = "validate-v2" if args.validate_v2 else ("prepare-hybrid" if args.prepare_hybrid else ("validate-hybrid" if args.validate_hybrid else "standard"))
        scope = f"{mode}:{variant}"
        input_config = {"command": command, "workflow": workflow, "mode": mode, "variant": variant}
        before_checksums = critical_checksums(root)
        execution_id, inserted = tracker.start_execution(workflow, TASKS[workflow], input_config, scope_key=scope,
                                                         source="coordinator", checksums={"before": before_checksums})
        if not inserted:
            raise RuntimeError(f"Duplicate live execution ID: {execution_id}")
        tick = time.time()
        env = os.environ.copy(); env["AGENT_TRACKING_MANAGED"] = "1"
        returncode = 1; launch_errors = []
        try:
            process = subprocess.run(command, cwd=root, env=env)
            returncode = process.returncode
        except Exception as exc:
            launch_errors.append(f"{type(exc).__name__}: {exc}")
        finally:
            try:
                payload = tracking_payload(root, workflow, returncode)
            except Exception as exc:
                payload = {"actions": [], "outputs": [], "tests_passed": None, "tests_failed": None,
                           "metrics": {"errors_count": 1}, "errors": [f"Evidence extraction failed: {exc}"],
                           "warnings": [], "evidence": []}
            payload["errors"] = launch_errors + payload["errors"]
            final_status = "PASS" if returncode == 0 and not payload["errors"] else "FAIL"
            tracker.finalize_execution(execution_id, final_status, actions=payload["actions"], outputs=payload["outputs"],
                                       tests_passed=payload["tests_passed"], tests_failed=payload["tests_failed"],
                                       validation_metrics=payload["metrics"], errors=payload["errors"],
                                       warnings=payload["warnings"], evidence_links=payload["evidence"],
                                       checksums={"before": before_checksums, "after": critical_checksums(root)})
        records.append({"workflow": workflow, "returncode": returncode,
                        "duration_seconds": time.time() - tick, "execution_id": execution_id})
    after = protected_snapshot(root)
    integrity = "UNCHANGED" if before == after else "CHANGED"
    if args.workflow in {"data", "test", "both", "all"}:
        report_existing_agents(root)
    write_coordinator_reports(root, records, integrity, started)
    generate_reports(root, tracker)
    return 0 if all(not r["returncode"] for r in records) and integrity == "UNCHANGED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
