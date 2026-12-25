import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from agents.import_history import import_history
from agents.progress_reports import generate_reports
from agents.progress_tracker import ProgressTracker, comparable_change


class AgentProgressTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.tracker = ProgressTracker(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def test_successful_execution_logging(self):
        execution_id, inserted = self.tracker.start_execution("testing", input_configuration={"suite": "small"}, scope_key="suite-a", checksums={})
        self.assertTrue(inserted)
        self.assertTrue(self.tracker.finalize_execution(execution_id, "PASS", tests_passed=4, tests_failed=0,
            validation_metrics={"validation_passes": 2}, outputs=["report.md"], checksums={}))
        record = self.tracker.records()[0]
        self.assertEqual(record["status"], "PASS"); self.assertEqual(record["tests_passed"], 4)
        self.assertIsNotNone(record["end_time"]); self.assertGreaterEqual(record["duration_seconds"], 0)

    def test_failed_execution_logging(self):
        execution_id, _ = self.tracker.start_execution("debugging", scope_key="syntax", checksums={})
        self.tracker.finalize_execution(execution_id, "FAIL", errors=["SyntaxError"], checksums={})
        record = self.tracker.records()[0]
        self.assertEqual(record["status"], "FAIL"); self.assertEqual(record["errors"], ["SyntaxError"])

    def test_persistent_history_after_reopen(self):
        execution_id, _ = self.tracker.start_execution("frontend", checksums={})
        self.tracker.finalize_execution(execution_id, "PARTIAL", warnings=["Visual check unavailable"], checksums={})
        reopened = ProgressTracker(self.root)
        self.assertEqual(len(reopened.records()), 1)
        self.assertEqual(reopened.records()[0]["status"], "PARTIAL")

    def test_duplicate_execution_prevention(self):
        _, first = self.tracker.start_execution("backend", execution_id="fixed-id", checksums={})
        _, second = self.tracker.start_execution("backend", execution_id="fixed-id", checksums={})
        self.assertTrue(first); self.assertFalse(second); self.assertEqual(len(self.tracker.records()), 1)

    def test_concurrent_writes(self):
        def record(index):
            eid, inserted = self.tracker.start_execution("implementation", execution_id=f"concurrent-{index}", checksums={})
            if inserted: self.tracker.finalize_execution(eid, "PASS", validation_metrics={"validation_passes": 1}, checksums={})
            return inserted
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(record, range(24)))
        self.assertTrue(all(results)); self.assertEqual(len(self.tracker.records()), 24)

    def test_missing_metrics_are_not_invented(self):
        previous = {"agent_id": "testing", "scope_key": "a", "validation_metrics": {}, "tests_passed": None,
                    "tests_failed": None, "duration_seconds": None}
        latest = dict(previous)
        result = comparable_change(previous, latest)
        self.assertTrue(result["comparable"]); self.assertEqual(result["changes"], [])

    def test_incompatible_scopes_not_compared(self):
        first = {"agent_id": "testing", "scope_key": "suite-a"}
        second = {"agent_id": "testing", "scope_key": "suite-b"}
        self.assertFalse(comparable_change(first, second)["comparable"])

    def test_improvement_and_regression_calculation(self):
        previous = {"agent_id": "testing", "scope_key": "a", "validation_metrics": {"errors_count": 2},
                    "tests_passed": 10, "tests_failed": 2, "duration_seconds": 4.0}
        latest = {"agent_id": "testing", "scope_key": "a", "validation_metrics": {"errors_count": 0},
                  "tests_passed": 12, "tests_failed": 3, "duration_seconds": 3.0}
        changes = {c["metric"]: c for c in comparable_change(previous, latest)["changes"]}
        self.assertEqual(changes["tests_passed"]["classification"], "improvement")
        self.assertEqual(changes["tests_failed"]["classification"], "regression")
        self.assertEqual(changes["errors_count"]["classification"], "improvement")
        self.assertEqual(changes["duration_seconds"]["classification"], "faster")

    def test_historical_import_and_duplicate_import(self):
        report_dir = self.root / "reports/agent_validation"; report_dir.mkdir(parents=True)
        evidence = {"name": "TESTING_AGENT", "objective": "verified", "status": "PASS", "started_utc": "2026-01-01T00:00:00Z",
                    "duration_seconds": 1.0, "outputs": ["x"], "checks": [{"name": "a", "status": "PASS"}],
                    "warnings": [], "errors": [], "tests_passed": 3, "tests_failed": 0}
        (report_dir / "testing_execution.json").write_text(json.dumps(evidence))
        first = import_history(self.root, self.tracker); second = import_history(self.root, self.tracker)
        self.assertEqual(first["imported"], 1); self.assertEqual(second["imported"], 0)
        self.assertEqual(second["status"], "ALREADY_COMPLETED"); self.assertEqual(self.tracker.records()[0]["historical"], 1)

    def test_report_generation(self):
        execution_id, _ = self.tracker.start_execution("codegen", scope_key="contract", checksums={})
        self.tracker.finalize_execution(execution_id, "PASS", outputs=["generated.py"], evidence_links=["evidence.json"], checksums={})
        manifest = generate_reports(self.root, self.tracker)
        self.assertEqual(manifest["records"], 1); self.assertEqual(manifest["individual_reports"], 8)
        self.assertTrue((self.root / "reports/agent_progress/consolidated_agent_progress.md").exists())
        self.assertTrue((self.root / "reports/agent_progress/execution_history.csv").exists())

    def test_dashboard_integration_source(self):
        project_root = Path(__file__).resolve().parents[1]
        source = (project_root / "app/streamlit_app.py").read_text()
        self.assertIn("Agent Monitoring & Progress", source)
        self.assertIn("render_agent_monitoring", source)
        self.assertIn('errors="coerce", format="mixed", utc=True', source)


if __name__ == "__main__":
    unittest.main()
