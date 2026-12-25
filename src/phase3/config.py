"""Immutable Phase 3 feature schemas. This module performs no training."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

from src.phase2.features import EVENT_FEATURES, QUERY_FEATURES, SEQUENCE_LENGTH, WINDOW, HORIZON, BUCKETS

SCHEMA_VERSION = "phase3.features.v1"
MEAN_REUSE = "mean_historical_completed_reuse_interval"
WORKING_SET = "working_set_membership_window_64"


@dataclass(frozen=True)
class FeatureConfiguration:
    identifier: str
    description: str
    event_features: tuple[str, ...]
    query_features: tuple[str, ...]
    schema_version: str = SCHEMA_VERSION
    sequence_length: int = SEQUENCE_LENGTH
    working_set_window: int = WINDOW
    prediction_horizon: int = HORIZON
    page_embedding_buckets: int = BUCKETS
    scaling: str = "clip[0,100000] then log1p(value)/log1p(100000); binary features unscaled"

    @property
    def event_dimension(self) -> int:
        return len(self.event_features)

    @property
    def query_dimension(self) -> int:
        return len(self.query_features)

    def to_dict(self) -> dict:
        value = asdict(self)
        value.update(event_dimension=self.event_dimension, query_dimension=self.query_dimension)
        return value


def _configuration(identifier: str, description: str, *, mean: bool, working_set: bool) -> FeatureConfiguration:
    # Working-set membership is candidate-only. For the current event it would
    # always be one after observation and therefore provide no information.
    events = EVENT_FEATURES + ((MEAN_REUSE,) if mean else ())
    queries = QUERY_FEATURES + ((MEAN_REUSE,) if mean else ()) + ((WORKING_SET,) if working_set else ())
    return FeatureConfiguration(identifier, description, events, queries)


CONFIGURATIONS = {
    "E0": _configuration("E0", "Original accepted GRU feature schema", mean=False, working_set=False),
    "E1": _configuration("E1", "Original features plus mean completed historical reuse interval", mean=True, working_set=False),
    "E2": _configuration("E2", "Original features plus candidate working-set membership", mean=False, working_set=True),
    "E3": _configuration("E3", "Original features plus both Phase 3 candidates", mean=True, working_set=True),
}


def get_configuration(identifier: str) -> FeatureConfiguration:
    try:
        return CONFIGURATIONS[identifier.upper()]
    except KeyError as exc:
        raise ValueError(f"Unknown feature configuration: {identifier}") from exc


def write_metadata(path: Path) -> None:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "phase": "Stage 3 preparation only; no model trained or evaluated",
        "configurations": {key: value.to_dict() for key, value in CONFIGURATIONS.items()},
    }
    Path(path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
