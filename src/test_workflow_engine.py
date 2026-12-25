import tempfile
import unittest
from collections import defaultdict
from pathlib import Path

from agents.agent_adapter import AdapterResult
from agents.workflow_definitions import DependencySpec, TaskSpec, WorkflowDefinition
from agents.workflow_engine import WorkflowEngine
from agents.workflow_store import WorkflowStore


class FakeAdapter:
    def __init__(self, outcomes=None):
        self.outcomes = {key: list(value) for key, value in (outcomes or {}).items()}
        self.calls = defaultdict(int)

    def run(self, agent_id, workflow_id, task_id, task_type, input_configuration=None):
        self.calls[agent_id] += 1
        sequence = self.outcomes.get(agent_id, ["PASS"])
        status = sequence.pop(0) if sequence else "PASS"
        self.outcomes[agent_id] = sequence
        return AdapterResult(
            agent_id=agent_id, execution_id=f"exec-{agent_id}-{self.calls[agent_id]}",
            returncode=0 if status == "PASS" else 1, status=status,
            output_paths=(f"evidence/{agent_id}.json",) if status == "PASS" else (),
            stdout="", stderr="", error=None if status == "PASS" else "mock failure",
        )


def definition(*tasks):
    return WorkflowDefinition("unit_test", tuple(tasks), "Unit-test dependency graph")


class WorkflowEngineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.store = WorkflowStore(self.root, db_path=self.root / "workflow.sqlite3")

    def tearDown(self):
        self.temp.cleanup()

    def engine(self, adapter):
        return WorkflowEngine(self.root, store=self.store, adapter=adapter)

    def test_automatic_handoffs_and_dependency_order(self):
        adapter = FakeAdapter()
        engine = self.engine(adapter)
        graph = definition(
            TaskSpec("data", "data", "CHECK"),
            TaskSpec("backend", "backend", "AUDIT", (DependencySpec("data"),)),
            TaskSpec("testing", "testing", "TEST", (DependencySpec("backend"),)),
        )
        workflow_id = engine.create(graph, "workflow-handoff")
        result = engine.run(workflow_id)
        self.assertEqual(result["status"], "PASS")
        self.assertEqual([t["status"] for t in result["tasks"]], ["PASS", "PASS", "PASS"])
        types = [m["message_type"] for m in result["messages"]]
        self.assertEqual(types.count("TASK_HANDOFF"), 3)
        self.assertEqual(types.count("TASK_COMPLETED"), 3)
        self.assertIn("WORKFLOW_DECISION", types)

    def test_failed_required_dependency_blocks_descendants(self):
        adapter = FakeAdapter({"data": ["FAIL"]})
        engine = self.engine(adapter)
        graph = definition(
            TaskSpec("data", "data", "CHECK"),
            TaskSpec("backend", "backend", "AUDIT", (DependencySpec("data"),)),
            TaskSpec("testing", "testing", "TEST", (DependencySpec("backend"),)),
        )
        result = engine.run(engine.create(graph, "workflow-block"))
        states = {task["task_key"]: task["status"] for task in result["tasks"]}
        self.assertEqual(states, {"data": "FAIL", "backend": "SKIPPED", "testing": "SKIPPED"})
        self.assertEqual(adapter.calls["backend"], 0)
        self.assertEqual(adapter.calls["testing"], 0)
        self.assertEqual([m["message_type"] for m in result["messages"]].count("TASK_BLOCKED"), 2)

    def test_optional_dependency_failure_does_not_block_branch(self):
        adapter = FakeAdapter({"frontend": ["FAIL"]})
        engine = self.engine(adapter)
        graph = definition(
            TaskSpec("frontend", "frontend", "AUDIT"),
            TaskSpec("backend", "backend", "AUDIT"),
            TaskSpec("testing", "testing", "TEST",
                     (DependencySpec("backend"), DependencySpec("frontend", required=False))),
        )
        result = engine.run(engine.create(graph, "workflow-optional"))
        states = {task["task_key"]: task["status"] for task in result["tasks"]}
        self.assertEqual(states["frontend"], "FAIL")
        self.assertEqual(states["backend"], "PASS")
        self.assertEqual(states["testing"], "PASS")
        self.assertEqual(adapter.calls["testing"], 1)

    def test_controlled_retry_succeeds_within_limit(self):
        adapter = FakeAdapter({"data": ["FAIL", "PASS"]})
        engine = self.engine(adapter)
        graph = definition(TaskSpec("data", "data", "CHECK", max_attempts=2))
        result = engine.run(engine.create(graph, "workflow-retry"))
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["tasks"][0]["attempt_count"], 2)
        self.assertEqual(adapter.calls["data"], 2)
        self.assertIn("RETRY_REQUEST", [m["message_type"] for m in result["messages"]])

    def test_retry_limit_is_enforced(self):
        adapter = FakeAdapter({"data": ["FAIL", "FAIL", "PASS"]})
        engine = self.engine(adapter)
        graph = definition(TaskSpec("data", "data", "CHECK", max_attempts=2))
        result = engine.run(engine.create(graph, "workflow-retry-limit"))
        self.assertEqual(result["status"], "FAIL")
        self.assertEqual(result["tasks"][0]["attempt_count"], 2)
        self.assertEqual(adapter.calls["data"], 2)

    def test_recovery_of_interrupted_task(self):
        adapter = FakeAdapter({"data": ["PASS"]})
        engine = self.engine(adapter)
        graph = definition(TaskSpec("data", "data", "CHECK", max_attempts=2))
        workflow_id = engine.create(graph, "workflow-recover")
        task_id = self.store.tasks(workflow_id)[0]["task_id"]
        self.store.set_workflow_status(workflow_id, "RUNNING")
        self.store.transition_task(task_id, "READY")
        self.store.transition_task(task_id, "RUNNING", increment_attempt=True)
        reopened_store = WorkflowStore(self.root, db_path=self.root / "workflow.sqlite3")
        resumed = WorkflowEngine(self.root, store=reopened_store, adapter=adapter).run(workflow_id)
        self.assertEqual(resumed["status"], "PASS")
        self.assertEqual(resumed["tasks"][0]["attempt_count"], 2)
        self.assertIn("RETRY_REQUEST", [m["message_type"] for m in resumed["messages"]])


if __name__ == "__main__":
    unittest.main()

