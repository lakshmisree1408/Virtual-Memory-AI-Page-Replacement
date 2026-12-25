import json
import sqlite3
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

from agents.message_schema import AgentMessage
from agents.progress_tracker import ProgressTracker
from agents.workflow_store import WorkflowStore


class WorkflowStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.db = self.root / "progress.sqlite3"
        self.store = WorkflowStore(self.root, db_path=self.db)

    def tearDown(self):
        self.temp.cleanup()

    def test_message_validation_and_immutability(self):
        message = AgentMessage.create(
            workflow_id="workflow-1", correlation_id="workflow-1",
            sender_agent_id="coordinator", receiver_agent_id="data",
            message_type="TASK_REQUEST", task_id="task-1",
            payload={"nested": {"value": 1}}, dependencies=[{"required": True}],
        )
        with self.assertRaises(FrozenInstanceError):
            message.status = "FAILED"
        with self.assertRaises(TypeError):
            message.payload["nested"] = {}
        roundtrip = AgentMessage.from_dict(json.loads(message.to_json()))
        self.assertEqual(roundtrip.to_dict(), message.to_dict())
        with self.assertRaises(ValueError):
            AgentMessage.create(
                workflow_id="workflow-1", correlation_id="workflow-1",
                sender_agent_id="coordinator", receiver_agent_id="data",
                message_type="NOT_REAL",
            )

    def test_workflow_task_message_duplicates_and_persistence(self):
        self.assertTrue(self.store.create_workflow("workflow-1", "test"))
        self.assertFalse(self.store.create_workflow("workflow-1", "test"))
        self.assertTrue(self.store.add_task("workflow-1", "task-1", "first", "data", "CHECK"))
        self.assertFalse(self.store.add_task("workflow-1", "task-copy", "first", "data", "CHECK"))
        message = AgentMessage.create(
            message_id="msg-fixed", workflow_id="workflow-1", correlation_id="workflow-1",
            sender_agent_id="coordinator", receiver_agent_id="data",
            message_type="TASK_REQUEST", task_id="task-1",
        )
        self.assertTrue(self.store.record_message(message))
        self.assertFalse(self.store.record_message(message))
        reopened = WorkflowStore(self.root, db_path=self.db)
        self.assertEqual(reopened.integrity_check(), "ok")
        self.assertEqual(len(reopened.tasks("workflow-1")), 1)
        self.assertEqual(len(reopened.messages("workflow-1")), 1)

    def test_dependency_resolution_and_cross_workflow_rejection(self):
        self.store.create_workflow("workflow-1", "test")
        self.store.add_task("workflow-1", "parent", "parent", "data", "CHECK")
        self.store.add_task("workflow-1", "child", "child", "testing", "TEST")
        self.assertTrue(self.store.add_dependency("child", "parent", required=True))
        self.assertFalse(self.store.add_dependency("child", "parent", required=True))
        self.assertEqual(self.store.dependency_state("child"), "WAITING")
        self.store.transition_task("parent", "READY")
        self.store.transition_task("parent", "RUNNING", increment_attempt=True)
        self.store.transition_task("parent", "PASS")
        self.assertEqual(self.store.dependency_state("child"), "SATISFIED")
        self.store.create_workflow("workflow-2", "test")
        self.store.add_task("workflow-2", "other", "other", "data", "CHECK")
        with self.assertRaises(ValueError):
            self.store.add_dependency("child", "other")

    def test_migration_preserves_existing_execution_history(self):
        history_db = self.root / "history.sqlite3"
        tracker = ProgressTracker(self.root, db_path=history_db)
        execution_id, inserted = tracker.start_execution(
            "testing", "Existing execution", {"before": True}, execution_id="existing-1"
        )
        self.assertTrue(inserted)
        tracker.finalize_execution(execution_id, "PASS", tests_passed=1, tests_failed=0)
        before = sqlite3.connect(history_db).execute("SELECT COUNT(*) FROM executions").fetchone()[0]
        migrated = WorkflowStore(self.root, db_path=history_db)
        after = sqlite3.connect(history_db).execute("SELECT COUNT(*) FROM executions").fetchone()[0]
        self.assertEqual(before, 1)
        self.assertEqual(after, before)
        with migrated.connect() as db:
            tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        self.assertTrue({"workflows", "workflow_tasks", "task_dependencies", "agent_messages"} <= tables)


if __name__ == "__main__":
    unittest.main()

