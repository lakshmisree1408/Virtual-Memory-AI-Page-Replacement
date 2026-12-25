import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agents.workflow_context import consume_workflow_context


class WorkflowContextTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "evidence").mkdir()
        self.artifact = self.root / "evidence/upstream.json"
        self.artifact.write_text('{"status":"PASS"}\n')

    def tearDown(self):
        self.temp.cleanup()

    def context(self, digest=None, path="evidence/upstream.json"):
        value = {
            "schema_version": 1, "workflow_id": "wf-1", "task_id": "wf-1:child",
            "task_key": "child", "agent_id": "testing", "task_type": "test",
            "dependencies": [{"task_key": "parent", "required": True,
                              "artifacts": [{"path": path, "sha256": digest or hashlib.sha256(self.artifact.read_bytes()).hexdigest()}]}],
        }
        target = self.root / "context.json"
        target.write_text(json.dumps(value))
        return target

    def test_valid_evidence_creates_consumption_receipt(self):
        with patch.dict(os.environ, {"AGENT_WORKFLOW_CONTEXT": str(self.context())}):
            result = consume_workflow_context(self.root)
        self.assertEqual(result["consumed_artifact_count"], 1)
        self.assertTrue((self.root / result["receipt_path"]).is_file())

    def test_tampered_required_evidence_fails_closed(self):
        context = self.context()
        self.artifact.write_text("tampered")
        with patch.dict(os.environ, {"AGENT_WORKFLOW_CONTEXT": str(context)}):
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                consume_workflow_context(self.root)

    def test_missing_required_artifact_fails_closed(self):
        with patch.dict(os.environ, {"AGENT_WORKFLOW_CONTEXT": str(self.context(path="evidence/missing.json"))}):
            with self.assertRaises(FileNotFoundError):
                consume_workflow_context(self.root)

    def test_standalone_agent_remains_supported(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(consume_workflow_context(self.root)["mode"], "standalone")


if __name__ == "__main__":
    unittest.main()
