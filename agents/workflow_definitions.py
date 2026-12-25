#!/usr/bin/env python3
"""Declarative dependency graphs for deterministic project-agent workflows."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping


@dataclass(frozen=True)
class DependencySpec:
    task_key: str
    required: bool = True
    required_status: str = "PASS"


@dataclass(frozen=True)
class TaskSpec:
    task_key: str
    agent_id: str
    task_type: str
    dependencies: tuple[DependencySpec, ...] = field(default_factory=tuple)
    max_attempts: int = 1
    input_configuration: Mapping = field(default_factory=dict)


@dataclass(frozen=True)
class WorkflowDefinition:
    name: str
    tasks: tuple[TaskSpec, ...]
    description: str


# Faculty demonstration requested for Day 2. It executes real existing agents and
# records every automatic handoff. It does not train or alter scientific inputs.
DEMONSTRATION_WORKFLOW = WorkflowDefinition(
    name="day2_validation_demo",
    description="Automatic validation chain using existing deterministic agents.",
    tasks=(
        TaskSpec("data_integrity", "data", "DATA_DIAGNOSTICS", max_attempts=2),
        TaskSpec("integration_audit", "implementation", "INTEGRATION_AUDIT",
                 (DependencySpec("data_integrity"),)),
        TaskSpec("backend_audit", "backend", "BACKEND_AUDIT",
                 (DependencySpec("integration_audit"),)),
        TaskSpec("functional_tests", "testing", "FUNCTIONAL_TESTS",
                 (DependencySpec("backend_audit"),), max_attempts=2),
        TaskSpec("scientific_evaluation", "test", "TEST_EVALUATION",
                 (DependencySpec("functional_tests"), DependencySpec("data_integrity"))),
    ),
)


# A non-linear graph demonstrating that independent branches remain schedulable.
# It is a definition only; Day 2 does not automatically run this complete graph.
FULL_VALIDATION_WORKFLOW = WorkflowDefinition(
    name="full_dependency_validation",
    description="Non-linear eight-agent validation graph with required and optional evidence.",
    tasks=(
        TaskSpec("data_integrity", "data", "DATA_DIAGNOSTICS", max_attempts=2),
        TaskSpec("staged_contract", "codegen", "STAGED_CODE_GENERATION"),
        TaskSpec("integration_audit", "implementation", "INTEGRATION_AUDIT",
                 (DependencySpec("staged_contract"), DependencySpec("data_integrity", required=False))),
        TaskSpec("frontend_audit", "frontend", "FRONTEND_AUDIT",
                 (DependencySpec("integration_audit"),)),
        TaskSpec("backend_audit", "backend", "BACKEND_AUDIT",
                 (DependencySpec("integration_audit"), DependencySpec("data_integrity"))),
        TaskSpec("diagnostics", "debugging", "DEBUGGING_AUDIT",
                 (DependencySpec("integration_audit"), DependencySpec("frontend_audit", required=False))),
        TaskSpec("functional_tests", "testing", "FUNCTIONAL_TESTS",
                 (DependencySpec("backend_audit"), DependencySpec("diagnostics", required=False)), max_attempts=2),
        TaskSpec("scientific_evaluation", "test", "TEST_EVALUATION",
                 (DependencySpec("functional_tests"), DependencySpec("data_integrity"))),
    ),
)


WORKFLOWS = {
    DEMONSTRATION_WORKFLOW.name: DEMONSTRATION_WORKFLOW,
    FULL_VALIDATION_WORKFLOW.name: FULL_VALIDATION_WORKFLOW,
}

