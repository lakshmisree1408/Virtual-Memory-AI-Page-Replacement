#!/usr/bin/env python3
"""Immutable, validated JSON-compatible messages for deterministic agents."""
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Any, Mapping


MESSAGE_TYPES = frozenset({
    "TASK_REQUEST", "TASK_ACCEPTED", "EVIDENCE_READY", "TASK_HANDOFF",
    "TASK_BLOCKED", "RETRY_REQUEST", "TASK_COMPLETED", "WORKFLOW_DECISION",
})
MESSAGE_STATUSES = frozenset({"CREATED", "DELIVERED", "ACKNOWLEDGED", "FAILED"})
AGENT_IDS = frozenset({
    "coordinator", "codegen", "implementation", "debugging", "testing",
    "frontend", "backend", "data", "test",
})


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="milliseconds")


def _require_text(name: str, value: Any, *, allow_none: bool = False) -> str | None:
    if value is None and allow_none:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _json_value(value: Any, path: str = "value") -> Any:
    """Validate, copy, and recursively freeze a JSON-compatible value."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        copied = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{path} object keys must be strings")
            copied[key] = _json_value(item, f"{path}.{key}")
        return MappingProxyType(copied)
    if isinstance(value, (list, tuple)):
        return tuple(_json_value(item, f"{path}[]") for item in value)
    raise ValueError(f"{path} is not JSON-compatible: {type(value).__name__}")


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    return value


@dataclass(frozen=True)
class AgentMessage:
    message_id: str
    workflow_id: str
    execution_id: str | None
    correlation_id: str
    sender_agent_id: str
    receiver_agent_id: str
    message_type: str
    timestamp: str
    task_id: str | None
    dependencies: tuple = field(default_factory=tuple)
    payload: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    artifacts: tuple = field(default_factory=tuple)
    status: str = "CREATED"
    error: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        for name in ("message_id", "workflow_id", "correlation_id", "timestamp"):
            _require_text(name, getattr(self, name))
        _require_text("execution_id", self.execution_id, allow_none=True)
        _require_text("task_id", self.task_id, allow_none=True)
        if self.sender_agent_id not in AGENT_IDS:
            raise ValueError(f"Unknown sender_agent_id: {self.sender_agent_id}")
        if self.receiver_agent_id not in AGENT_IDS:
            raise ValueError(f"Unknown receiver_agent_id: {self.receiver_agent_id}")
        if self.message_type not in MESSAGE_TYPES:
            raise ValueError(f"Unsupported message_type: {self.message_type}")
        if self.status not in MESSAGE_STATUSES:
            raise ValueError(f"Unsupported message status: {self.status}")
        try:
            datetime.fromisoformat(self.timestamp)
        except ValueError as exc:
            raise ValueError("timestamp must be ISO-8601") from exc
        object.__setattr__(self, "dependencies", _json_value(self.dependencies, "dependencies"))
        object.__setattr__(self, "payload", _json_value(self.payload, "payload"))
        object.__setattr__(self, "artifacts", _json_value(self.artifacts, "artifacts"))
        object.__setattr__(self, "error", None if self.error is None else _json_value(self.error, "error"))

    @classmethod
    def create(cls, *, workflow_id: str, correlation_id: str, sender_agent_id: str,
               receiver_agent_id: str, message_type: str, task_id: str | None = None,
               execution_id: str | None = None, dependencies: list | tuple | None = None,
               payload: Mapping[str, Any] | None = None, artifacts: list | tuple | None = None,
               status: str = "CREATED", error: Mapping[str, Any] | None = None,
               message_id: str | None = None, timestamp: str | None = None) -> "AgentMessage":
        return cls(
            message_id=message_id or f"msg-{uuid.uuid4()}", workflow_id=workflow_id,
            execution_id=execution_id, correlation_id=correlation_id,
            sender_agent_id=sender_agent_id, receiver_agent_id=receiver_agent_id,
            message_type=message_type, timestamp=timestamp or now_iso(), task_id=task_id,
            dependencies=tuple(dependencies or ()), payload=payload or {},
            artifacts=tuple(artifacts or ()), status=status, error=error,
        )

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "AgentMessage":
        required = {
            "message_id", "workflow_id", "execution_id", "correlation_id",
            "sender_agent_id", "receiver_agent_id", "message_type", "timestamp",
            "task_id", "dependencies", "payload", "artifacts", "status", "error",
        }
        missing = required - set(value)
        if missing:
            raise ValueError(f"Missing message fields: {sorted(missing)}")
        return cls(**{name: value[name] for name in required})

    def to_dict(self) -> dict[str, Any]:
        return {
            "message_id": self.message_id, "workflow_id": self.workflow_id,
            "execution_id": self.execution_id, "correlation_id": self.correlation_id,
            "sender_agent_id": self.sender_agent_id, "receiver_agent_id": self.receiver_agent_id,
            "message_type": self.message_type, "timestamp": self.timestamp,
            "task_id": self.task_id, "dependencies": _plain(self.dependencies),
            "payload": _plain(self.payload), "artifacts": _plain(self.artifacts),
            "status": self.status, "error": _plain(self.error),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

