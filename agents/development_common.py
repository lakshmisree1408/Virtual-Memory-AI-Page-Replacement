#!/usr/bin/env python3
"""Shared, read-only inspection framework for deterministic development agents."""
from __future__ import annotations

import ast
import hashlib
import json
import os
import py_compile
import re
import subprocess
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable


AGENT_REPORTS = {
    "codegen": "agent_1_code_generation.md",
    "implementation": "agent_2_implementation.md",
    "debugging": "agent_3_debugging.md",
    "testing": "agent_4_testing.md",
    "frontend": "agent_5_frontend.md",
    "backend": "agent_6_backend.md",
}

PROTECTED_EXACT = (
    "dataset/gcc.trace", "dataset/swim.trace",
    "models/gru_reuse.pt", "models/gru_reuse_v2.pt",
)
PROTECTED_TREES = ("baseline_snapshot", "results", "results_v2", "results_hybrid")


@dataclass
class AgentResult:
    name: str
    objective: str
    status: str
    started_utc: str
    duration_seconds: float
    inputs: list[str]
    outputs: list[str]
    checks: list[dict]
    warnings: list[str]
    errors: list[str]
    limitations: list[str]
    protected_integrity: str
    tests_passed: int = 0
    tests_failed: int = 0


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def protected_snapshot(root: Path) -> dict[str, dict]:
    files: set[Path] = set()
    for rel in PROTECTED_EXACT:
        path = root / rel
        if path.exists():
            files.add(path)
    for rel in PROTECTED_TREES:
        tree = root / rel
        if tree.exists():
            files.update(p for p in tree.rglob("*") if p.is_file())
    snapshot: dict[str, dict] = {}
    for path in sorted(files):
        stat = path.stat()
        key = str(path.relative_to(root))
        item = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        if key in PROTECTED_EXACT or stat.st_size <= 20 * 1024 * 1024:
            item["sha256"] = sha256(path)
        snapshot[key] = item
    return snapshot


def read_ast(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def public_definitions(path: Path) -> dict[str, str]:
    tree = read_ast(path)
    found = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and not node.name.startswith("_"):
            found[node.name] = type(node).__name__
    return found


def check(name: str, passed: bool, detail: str) -> dict:
    return {"name": name, "status": "PASS" if passed else "FAIL", "detail": detail}


def run_process(command: list[str], root: Path, timeout: int = 180) -> dict:
    env = os.environ.copy()
    env["PYTHONPYCACHEPREFIX"] = "/tmp/virtual_page_replacement_agent_pycache"
    process = subprocess.run(command, cwd=root, env=env, text=True, capture_output=True, timeout=timeout)
    return {"command": command, "returncode": process.returncode,
            "stdout": process.stdout, "stderr": process.stderr}


def inspect_codegen(root: Path, out_dir: Path) -> tuple[list[dict], list[str], list[str], list[str], int, int]:
    policy_path = root / "src/policies.py"
    definitions = public_definitions(policy_path)
    required = {"simulate", "compare", "future_positions"}
    staging = root / "agents/code_generation/staging"
    staging.mkdir(parents=True, exist_ok=True)
    generated = staging / "generated_policy_contract.py"
    generated.write_text(
        '"""Generated staging contract; it does not replace project policies."""\n'
        'from __future__ import annotations\n'
        'from dataclasses import dataclass\n'
        'from typing import Protocol, Sequence\n\n'
        '@dataclass(frozen=True)\n'
        'class PolicyMetrics:\n'
        '    algorithm: str\n    frames: int\n    total_memory_accesses: int\n'
        '    page_hits: int\n    page_faults: int\n    hit_rate: float\n    page_fault_rate: float\n\n'
        'class ReplacementPolicy(Protocol):\n'
        '    def request(self, page: int, operation: str = "R") -> dict: ...\n'
        '    def metrics(self) -> dict: ...\n\n'
        'def validate_metrics(value: PolicyMetrics) -> None:\n'
        '    if value.frames <= 0: raise ValueError("frames must be positive")\n'
        '    if value.page_hits + value.page_faults != value.total_memory_accesses:\n'
        '        raise ValueError("hits + faults must equal total accesses")\n'
    )
    py_compile.compile(str(generated), cfile="/tmp/generated_policy_contract.pyc", doraise=True)
    generated_defs = public_definitions(generated)
    checks = [
        check("Existing policy API discovered", required <= set(definitions), f"Found {sorted(definitions)}"),
        check("Staged code syntax", True, "Generated policy contract compiled successfully"),
        check("Staged code structure", {"PolicyMetrics", "ReplacementPolicy", "validate_metrics"} <= set(generated_defs),
              f"Generated definitions: {sorted(generated_defs)}"),
        check("No implementation overwrite", generated != policy_path, str(generated.relative_to(root))),
    ]
    return checks, [], [], [str(generated.relative_to(root))], 0, 0


def inspect_implementation(root: Path, out_dir: Path):
    modules = {
        "preprocessing": root / "src/preprocessing.py", "policies": root / "src/policies.py",
        "walkthrough": root / "src/walkthrough.py", "gru_model": root / "src/phase2/model.py",
        "gru_policy": root / "src/phase2/policy.py", "frontend": root / "app/streamlit_app.py",
    }
    checks, warnings = [], []
    for name, path in modules.items():
        checks.append(check(f"Module exists: {name}", path.is_file(), str(path.relative_to(root))))
        if path.is_file():
            read_ast(path)
    app = modules["frontend"].read_text(encoding="utf-8")
    walk = public_definitions(modules["walkthrough"])
    model = public_definitions(modules["gru_model"])
    gru = public_definitions(modules["gru_policy"])
    checks += [
        check("Walkthrough interface", "WalkthroughSimulator" in walk and "PlaybackController" in walk,
              f"Definitions: {sorted(walk)}"),
        check("GRU checkpoint loader", "load_model" in model, f"Definitions: {sorted(model)}"),
        check("GRU online policy", "GRUAI" in gru and "simulate_online" in gru, f"Definitions: {sorted(gru)}"),
        check("Frontend imports backend", "src.walkthrough" in app and "src.phase2.model" in app,
              "Streamlit source references walkthrough and model modules"),
        check("Verified results connected", "ai_comparison.csv" in app,
              "Frontend references the frozen Phase-2 comparison CSV"),
    ]
    if "streamlit_app.pre_redesign.py" in {p.name for p in (root / "app").glob("*")}:
        warnings.append("A pre-redesign backup exists; only app/streamlit_app.py is the active interface.")
    return checks, warnings, [], [], 0, 0


def inspect_debugging(root: Path, out_dir: Path):
    python_files = sorted(list((root / "src").rglob("*.py")) + list((root / "app").rglob("*.py")))
    compile_errors, checks = [], []
    for path in python_files:
        try:
            cache_name = hashlib.sha256(str(path).encode()).hexdigest() + ".pyc"
            py_compile.compile(str(path), cfile=str(Path("/tmp") / cache_name), doraise=True)
        except py_compile.PyCompileError as exc:
            compile_errors.append(f"{path.relative_to(root)}: {exc.msg}")
    checks.append(check("Python syntax diagnostics", not compile_errors,
                        f"Compiled {len(python_files)} files; errors={len(compile_errors)}"))
    latest_logs = sorted((root / "reports/test_evaluation").rglob("tests.log"), key=lambda p: p.stat().st_mtime, reverse=True)
    failures = []
    if latest_logs:
        text = latest_logs[0].read_text(errors="replace")
        failures = [line for line in text.splitlines() if re.search(r"\b(FAIL|ERROR):", line)]
        checks.append(check("Latest archived test log", not failures,
                            f"Inspected {latest_logs[0].relative_to(root)}; failure markers={len(failures)}"))
    else:
        checks.append(check("Latest archived test log", False, "No tests.log found"))
    suspicious = []
    for path in python_files:
        source = path.read_text(errors="replace")
        if "except Exception: pass" in source or "except: pass" in source:
            suspicious.append(str(path.relative_to(root)))
    checks.append(check("Silent broad-exception scan", not suspicious,
                        "No silent broad exceptions" if not suspicious else ", ".join(suspicious)))
    warnings = ["Recommendations are diagnostic only; no fixes were applied."]
    if failures: warnings.append("Analyze the recorded failing test markers before making code changes.")
    return checks, warnings, compile_errors, [], 0, len(compile_errors)


def inspect_testing(root: Path, out_dir: Path):
    command = [sys.executable, "-m", "unittest", "discover", "-s", "src", "-p", "test*.py", "-v"]
    result = run_process(command, root, timeout=300)
    log_path = out_dir / "agent_4_testing.log"
    log_path.write_text(result["stdout"] + result["stderr"])
    match = re.search(r"Ran (\d+) tests", result["stdout"] + result["stderr"])
    tests = int(match.group(1)) if match else 0
    failures = len(re.findall(r"^(?:FAIL|ERROR):", result["stdout"] + result["stderr"], re.MULTILINE))
    checks = [
        check("Functional regression suite", result["returncode"] == 0,
              f"Ran {tests} tests; return code {result['returncode']}"),
        check("Baseline policy tests included", "test_baselines" in (result["stdout"] + result["stderr"]),
              "FIFO/LRU/LFU/OPT test module executed"),
        check("Walkthrough control tests included", "test_walkthrough" in (result["stdout"] + result["stderr"]),
              "STEP/reset/playback and GRU walkthrough tests executed"),
    ]
    errors = [] if result["returncode"] == 0 else ["Functional regression suite failed; see agent_4_testing.log"]
    return checks, [], errors, [str(log_path.relative_to(root))], tests - failures, failures


def inspect_frontend(root: Path, out_dir: Path):
    path = root / "app/streamlit_app.py"
    source = path.read_text(encoding="utf-8")
    navigation = ["Overview", "Live Simulator", "Algorithm Comparison", "AI Model Lab",
                  "Research Experiments", "Performance Analytics", "Methodology", "About Project"]
    controls = ["STEP", "RUN", "PAUSE", "RESET", "NEXT EVICTION"]
    checks = [
        check("Streamlit syntax", isinstance(read_ast(path), ast.Module), "AST parse succeeded"),
        check("Navigation structure", all(label in source for label in navigation), f"Expected sections: {len(navigation)}"),
        check("Simulator controls", all(label in source.upper() for label in controls), f"Expected controls: {controls}"),
        check("Dataset selectors", all(label in source for label in ("GCC", "SWIM")), "Both workloads referenced"),
        check("Algorithm selectors", all(label in source for label in ("FIFO", "LRU", "LFU", "OPT", "GRU-AI")),
              "All verified policies referenced"),
        check("Responsive CSS", "@media" in source and "grid-template-columns" in source and "flex-wrap" in source,
              "Media-query, adaptive grid, and wrapped-control handling found"),
        check("Actual GRU integration", "load_model" in source and "GRU-AI" in source,
              "Checkpoint loader and GRU selection path referenced"),
    ]
    widget_counts = {name: len(re.findall(rf"st\.{name}\s*\(", source))
                     for name in ("button", "selectbox", "radio", "columns", "dataframe", "plotly_chart")}
    inventory = out_dir / "frontend_component_inventory.json"
    inventory.write_text(json.dumps({"navigation": navigation, "controls": controls,
                                     "widget_counts": widget_counts}, indent=2) + "\n")
    warnings = ["Responsive checks are static source checks; browser screenshot testing is not performed by this agent."]
    return checks, warnings, [], [str(inventory.relative_to(root))], 0, 0


def inspect_backend(root: Path, out_dir: Path):
    sys.path.insert(0, str(root))
    from src.policies import simulate
    from src.walkthrough import WalkthroughSimulator
    from src.phase2.model import load_model
    sequence = [7, 0, 1, 2, 0, 3, 0, 4]
    expected = {"FIFO": (1, 7), "LRU": (2, 6), "LFU": (2, 6), "OPT": (2, 6)}
    checks = []
    for algorithm, pair in expected.items():
        metrics = simulate(sequence, 3, algorithm)
        actual = (metrics["page_hits"], metrics["page_faults"])
        checks.append(check(f"{algorithm} deterministic behavior", actual == pair,
                            f"hits/faults={actual}, expected={pair}"))
    engine = WalkthroughSimulator(sequence, ["R"] * len(sequence), frames=3, algorithm="FIFO")
    events = [engine.step() for _ in sequence]
    checks += [
        check("State transition count", len(events) == len(sequence) and engine.index == len(sequence),
              f"events={len(events)}, position={engine.index}"),
        check("State arithmetic", engine.hits + engine.faults == engine.index,
              f"hits={engine.hits}, faults={engine.faults}, position={engine.index}"),
    ]
    model = load_model(root / "models/gru_reuse.pt")
    params = sum(p.numel() for p in model.parameters())
    policy_source = (root / "src/phase2/policy.py").read_text()
    checks += [
        check("Original GRU checkpoint loads", params == 105841, f"parameters={params}"),
        check("Causal GRU policy boundary", "targets" not in policy_source and "future_positions" not in policy_source,
              "Online policy source has no target or oracle helper reference"),
        check("Replacement interface", hasattr(engine, "step") and hasattr(engine, "reset"),
              "Walkthrough exposes step and reset"),
    ]
    inventory = out_dir / "backend_validation.json"
    inventory.write_text(json.dumps({"sequence": sequence, "expected": expected,
                                     "gru_parameters": params, "checks": checks}, indent=2) + "\n")
    return checks, [], [], [str(inventory.relative_to(root))], 0, 0


INSPECTORS: dict[str, Callable] = {
    "codegen": inspect_codegen, "implementation": inspect_implementation,
    "debugging": inspect_debugging, "testing": inspect_testing,
    "frontend": inspect_frontend, "backend": inspect_backend,
}

IDENTITIES = {
    "codegen": ("CODE_GENERATION_AGENT", "Generate and validate code only in an isolated staging directory."),
    "implementation": ("IMPLEMENTATION_AGENT", "Audit component integration and frontend/backend interfaces without changing them."),
    "debugging": ("DEBUGGING_AGENT", "Diagnose syntax, archived failures, and suspicious error-handling patterns without applying fixes."),
    "testing": ("TESTING_AGENT", "Run functional and simulator-control tests using the existing unittest infrastructure."),
    "frontend": ("FRONTEND_DEVELOPMENT_AGENT", "Audit Streamlit navigation, components, responsiveness, and GRU presentation without editing the UI."),
    "backend": ("BACKEND_DEVELOPMENT_AGENT", "Audit policy interfaces, GRU loading, causal boundaries, and simulation state transitions."),
}


def write_report(path: Path, result: AgentResult) -> None:
    def items(values: list[str], empty: str = "None") -> str:
        return "\n".join(f"- {value}" for value in values) if values else f"- {empty}"
    checks = "\n".join(f"- **{c['status']} — {c['name']}:** {c['detail']}" for c in result.checks)
    text = f"""# {result.name}

## Objective

{result.objective}

## Assigned task

Perform the role-specific deterministic inspection defined by this agent's dedicated `instructions.md` while preserving protected project artifacts.

## Execution details

- Status: **{result.status}**
- Started (UTC): `{result.started_utc}`
- Duration: `{result.duration_seconds:.3f} seconds`
- Deterministic Python workflow; not an autonomous LLM agent.

## Inputs

{items(result.inputs)}

## Outputs

{items(result.outputs)}

## Validation results

{checks}

- Tests passed: **{result.tests_passed}**
- Tests failed: **{result.tests_failed}**
- Protected-file integrity: **{result.protected_integrity}**

## Errors

{items(result.errors)}

## Warnings

{items(result.warnings)}

## Limitations

{items(result.limitations)}

## Final status

**{result.status}**
"""
    path.write_text(text)


def execute(kind: str, root: Path) -> int:
    root = root.resolve()
    if kind not in INSPECTORS:
        raise ValueError(f"Unsupported agent kind: {kind}")
    name, objective = IDENTITIES[kind]
    direct_tracker = direct_execution_id = None
    if os.environ.get("AGENT_TRACKING_MANAGED") != "1":
        from progress_tracker import ProgressTracker, critical_checksums
        direct_tracker = ProgressTracker(root)
        direct_execution_id, _ = direct_tracker.start_execution(
            kind, objective, {"entry_point": "direct", "kind": kind}, scope_key="full:standard",
            source="direct-agent", checksums={"before": critical_checksums(root)})
    out_dir = root / "reports/agent_validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started))
    before = protected_snapshot(root)
    checks: list[dict] = []; warnings: list[str] = []; errors: list[str] = []; extra_outputs: list[str] = []
    tests_passed = tests_failed = 0
    try:
        from workflow_context import consume_workflow_context
        workflow_context = consume_workflow_context(root)
        checks.append(check("Workflow evidence consumed", True,
                            f"mode={workflow_context['mode']}; artifacts={workflow_context.get('consumed_artifact_count', 0)}"))
        if workflow_context.get("receipt_path"):
            extra_outputs.append(workflow_context["receipt_path"])
        checks, warnings, errors, extra_outputs, tests_passed, tests_failed = INSPECTORS[kind](root, out_dir)
        checks.insert(0, check("Workflow evidence consumed", True,
                               f"mode={workflow_context['mode']}; artifacts={workflow_context.get('consumed_artifact_count', 0)}"))
        if workflow_context.get("receipt_path"):
            extra_outputs.append(workflow_context["receipt_path"])
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
    after = protected_snapshot(root)
    integrity = "UNCHANGED" if before == after else "CHANGED"
    checks.append(check("Protected artifacts unchanged", before == after,
                        f"before={len(before)} files, after={len(after)} files"))
    failed_checks = [c for c in checks if c["status"] == "FAIL"]
    status = "PASS" if not errors and not failed_checks and integrity == "UNCHANGED" else "FAIL"
    report_rel = Path("reports/agent_validation") / AGENT_REPORTS[kind]
    log_rel = Path("reports/agent_validation") / f"{kind}_execution.json"
    result = AgentResult(
        name=name, objective=objective, status=status, started_utc=started_utc,
        duration_seconds=time.time() - started,
        inputs=["Existing source modules", "Existing test infrastructure", "Protected artifact metadata"],
        outputs=[str(report_rel), str(log_rel), *extra_outputs], checks=checks,
        warnings=warnings, errors=errors,
        limitations=["Read-only inspection outside the code-generation staging directory.",
                     "Static checks complement but do not replace human review."],
        protected_integrity=integrity, tests_passed=tests_passed, tests_failed=tests_failed)
    write_report(root / report_rel, result)
    (root / log_rel).write_text(json.dumps(asdict(result), indent=2) + "\n")
    if direct_tracker and direct_execution_id:
        from progress_tracker import critical_checksums
        direct_tracker.finalize_execution(
            direct_execution_id, status, actions=[c["name"] for c in checks],
            outputs=result.outputs, tests_passed=tests_passed, tests_failed=tests_failed,
            validation_metrics={"validation_passes": sum(c["status"] == "PASS" for c in checks),
                                "validation_failures": sum(c["status"] == "FAIL" for c in checks),
                                "errors_count": len(errors), "generated_artifacts": len(result.outputs)},
            errors=errors, warnings=warnings, evidence_links=[str(report_rel), str(log_rel)],
            checksums={"after": critical_checksums(root)})
    print(f"{name}: {status}; report={report_rel}")
    return 0 if status == "PASS" else 1
