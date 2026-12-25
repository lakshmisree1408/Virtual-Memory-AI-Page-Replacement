PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS workflows (
    workflow_id TEXT PRIMARY KEY,
    workflow_type TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('PENDING','RUNNING','PASS','FAIL','PARTIAL','CANCELLED')),
    configuration TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    started_at TEXT,
    completed_at TEXT,
    decision TEXT,
    decision_reason TEXT
);

CREATE TABLE IF NOT EXISTS workflow_tasks (
    task_id TEXT PRIMARY KEY,
    workflow_id TEXT NOT NULL REFERENCES workflows(workflow_id) ON DELETE CASCADE,
    task_key TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    task_type TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('PENDING','READY','RUNNING','PASS','FAIL','SKIPPED','RETRY_WAIT')),
    attempt_count INTEGER NOT NULL DEFAULT 0 CHECK(attempt_count >= 0),
    max_attempts INTEGER NOT NULL DEFAULT 1 CHECK(max_attempts >= 1),
    input_configuration TEXT NOT NULL DEFAULT '{}',
    output_summary TEXT NOT NULL DEFAULT '{}',
    latest_execution_id TEXT,
    error_information TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    started_at TEXT,
    completed_at TEXT,
    UNIQUE(workflow_id, task_key)
);

CREATE TABLE IF NOT EXISTS task_dependencies (
    task_id TEXT NOT NULL REFERENCES workflow_tasks(task_id) ON DELETE CASCADE,
    depends_on_task_id TEXT NOT NULL REFERENCES workflow_tasks(task_id) ON DELETE CASCADE,
    required INTEGER NOT NULL DEFAULT 1 CHECK(required IN (0,1)),
    required_status TEXT NOT NULL DEFAULT 'PASS',
    PRIMARY KEY(task_id, depends_on_task_id),
    CHECK(task_id <> depends_on_task_id)
);

CREATE TABLE IF NOT EXISTS agent_messages (
    message_id TEXT PRIMARY KEY,
    workflow_id TEXT NOT NULL REFERENCES workflows(workflow_id) ON DELETE CASCADE,
    execution_id TEXT,
    correlation_id TEXT NOT NULL,
    sender_agent_id TEXT NOT NULL,
    receiver_agent_id TEXT NOT NULL,
    message_type TEXT NOT NULL CHECK(message_type IN (
        'TASK_REQUEST','TASK_ACCEPTED','EVIDENCE_READY','TASK_HANDOFF',
        'TASK_BLOCKED','RETRY_REQUEST','TASK_COMPLETED','WORKFLOW_DECISION'
    )),
    timestamp TEXT NOT NULL,
    task_id TEXT REFERENCES workflow_tasks(task_id) ON DELETE SET NULL,
    dependency_information TEXT NOT NULL DEFAULT '[]',
    payload TEXT NOT NULL DEFAULT '{}',
    artifact_references TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL CHECK(status IN ('CREATED','DELIVERED','ACKNOWLEDGED','FAILED')),
    error_information TEXT,
    record_fingerprint TEXT UNIQUE
);

CREATE INDEX IF NOT EXISTS idx_workflow_tasks_state
    ON workflow_tasks(workflow_id, status, created_at);
CREATE INDEX IF NOT EXISTS idx_task_dependencies_parent
    ON task_dependencies(depends_on_task_id, task_id);
CREATE INDEX IF NOT EXISTS idx_agent_messages_workflow_time
    ON agent_messages(workflow_id, timestamp, message_id);
CREATE INDEX IF NOT EXISTS idx_agent_messages_receiver
    ON agent_messages(receiver_agent_id, status, timestamp);

