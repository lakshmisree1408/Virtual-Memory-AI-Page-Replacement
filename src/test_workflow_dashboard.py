from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agents.message_schema import AgentMessage
from agents.workflow_dashboard import (
    active_workflow_exists, filter_messages, graph_data, launch_workflow,
    select_workflows, status_color, workflow_snapshot,
)
from agents.workflow_store import WorkflowStore


class WorkflowDashboardTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "agents/migrations").mkdir(parents=True)
        source = Path(__file__).resolve().parents[1] / "agents/migrations/002_workflows.sql"
        (self.root / "agents/migrations/002_workflows.sql").write_text(source.read_text())
        self.db = self.root / "history.sqlite3"
        self.store = WorkflowStore(self.root, db_path=self.db,
                                   migration_path=self.root / "agents/migrations/002_workflows.sql")

    def tearDown(self):
        self.temp.cleanup()

    def _workflow(self, workflow_id="wf-1", final="PASS"):
        self.store.create_workflow(workflow_id, "test", {})
        self.store.add_task(workflow_id, f"{workflow_id}:a", "a", "data", "CHECK")
        self.store.add_task(workflow_id, f"{workflow_id}:b", "b", "test", "VERIFY")
        self.store.add_dependency(f"{workflow_id}:b", f"{workflow_id}:a")
        self.store.set_workflow_status(workflow_id, "RUNNING")
        self.store.transition_task(f"{workflow_id}:a", "READY")
        self.store.transition_task(f"{workflow_id}:a", "RUNNING", increment_attempt=True)
        self.store.transition_task(f"{workflow_id}:a", "PASS", output={"output_paths": ["evidence.json"]})
        if final == "PASS":
            self.store.transition_task(f"{workflow_id}:b", "READY")
            self.store.transition_task(f"{workflow_id}:b", "RUNNING", increment_attempt=True)
            self.store.transition_task(f"{workflow_id}:b", "PASS")
        else:
            self.store.transition_task(f"{workflow_id}:b", "READY")
            self.store.transition_task(f"{workflow_id}:b", "RUNNING", increment_attempt=True)
            self.store.transition_task(f"{workflow_id}:b", "FAIL", error={"reason": "verified failure"})
        self.store.set_workflow_status(workflow_id, final, decision=final, reason="test decision")
        self.store.record_message(AgentMessage.create(
            workflow_id=workflow_id, correlation_id=workflow_id, sender_agent_id="coordinator",
            receiver_agent_id="test", message_type="TASK_HANDOFF", task_id=f"{workflow_id}:b",
            payload={"attempt": 1}, status="DELIVERED"))

    def test_empty_database_handling(self):
        blank = self.root / "blank.sqlite3"
        blank.touch()
        snapshot = workflow_snapshot(blank)
        self.assertEqual(snapshot["summary"]["total_workflows"], 0)
        self.assertEqual(snapshot["workflows"], [])

    def test_workflow_queries_and_selection(self):
        self._workflow("pass", "PASS"); self._workflow("fail", "FAIL")
        snapshot = workflow_snapshot(self.db)
        self.assertEqual(snapshot["summary"]["total_workflows"], 2)
        self.assertEqual(len(select_workflows(snapshot["workflows"], "Successful workflows")), 1)
        self.assertEqual(len(select_workflows(snapshot["workflows"], "Failed workflows")), 1)

    def test_message_ordering_uses_id_tiebreaker(self):
        items = [{"timestamp": "2026-01-01T00:00:00+00:00", "message_id": "b", "sender_agent_id": "a", "receiver_agent_id": "b", "message_type": "TASK_REQUEST"},
                 {"timestamp": "2026-01-01T00:00:00+00:00", "message_id": "a", "sender_agent_id": "a", "receiver_agent_id": "b", "message_type": "TASK_REQUEST"}]
        self.assertEqual([m["message_id"] for m in filter_messages(items)], ["a", "b"])

    def test_message_filters(self):
        items = [{"timestamp": "1", "message_id": "a", "sender_agent_id": "data", "receiver_agent_id": "test", "message_type": "TASK_HANDOFF"}]
        self.assertEqual(len(filter_messages(items, "data", "TASK_HANDOFF")), 1)
        self.assertEqual(filter_messages(items, "frontend", "All"), [])

    def test_dependency_graph_and_recorded_handoff(self):
        self._workflow()
        workflow = workflow_snapshot(self.db)["workflows"][0]
        graph = graph_data(workflow)
        self.assertEqual(len(graph["nodes"]), 2)
        self.assertTrue(graph["edges"][0]["handoff_recorded"])

    def test_status_colors_cover_failure_retry_and_skipped(self):
        self.assertNotEqual(status_color("FAIL"), status_color("PASS"))
        self.assertEqual(status_color("RETRY_WAIT"), "#4F8CFF")
        self.assertEqual(status_color("SKIPPED"), "#414957")

    def test_missing_evidence_is_normalized(self):
        self._workflow()
        task = workflow_snapshot(self.db)["workflows"][0]["tasks"][1]
        self.assertEqual(task["output_summary"], {})

    def test_failed_workflow_data_retains_error(self):
        self._workflow(final="FAIL")
        workflow = workflow_snapshot(self.db)["workflows"][0]
        failed = [t for t in workflow["tasks"] if t["status"] == "FAIL"][0]
        self.assertEqual(failed["error_information"]["reason"], "verified failure")

    def test_retry_count(self):
        self._workflow()
        message = AgentMessage.create(workflow_id="wf-1", correlation_id="wf-1", sender_agent_id="coordinator",
            receiver_agent_id="data", message_type="RETRY_REQUEST", task_id="wf-1:a", status="DELIVERED")
        self.store.record_message(message)
        self.assertEqual(workflow_snapshot(self.db)["workflows"][0]["retry_count"], 1)

    def test_active_workflow_prevents_duplicate_launch(self):
        self.store.create_workflow("active", "test", {})
        self.store.set_workflow_status("active", "RUNNING")
        self.assertTrue(active_workflow_exists(workflow_snapshot(self.db)))

    def test_launcher_rejects_untrusted_type(self):
        with self.assertRaises(ValueError):
            launch_workflow(self.root, "full; rm -rf anything")

    def test_navigation_preserved(self):
        app = (Path(__file__).resolve().parents[1] / "app/streamlit_app.py").read_text()
        for name in ("Overview", "Live Simulator", "Algorithm Comparison", "AI Model Lab",
                     "Research Experiments", "Performance Analytics", "Methodology",
                     "Agent Monitoring & Progress", "About Project"):
            self.assertIn(f'"{name}"', app)


if __name__ == "__main__":
    unittest.main()
