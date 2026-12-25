from __future__ import annotations
from dataclasses import dataclass, asdict
import hashlib, json
from src.phase3.config import get_configuration

REMOVED = ("seen", "working_set_membership_window_64")

@dataclass(frozen=True)
class LeanConfiguration:
    identifier: str = "F1_LEAN_HISTORY"
    event_features: tuple[str, ...] = get_configuration("E3").event_features
    query_features: tuple[str, ...] = tuple(x for x in get_configuration("E3").query_features if x not in REMOVED)
    removed_features: tuple[str, ...] = REMOVED
    sequence_length: int = 16
    hidden_size: int = 32
    layers: int = 1
    embedding_dimension: int = 12
    page_embedding_buckets: int = 8192
    prediction_horizon: int = 100000

    @property
    def event_dimension(self): return len(self.event_features)
    @property
    def query_dimension(self): return len(self.query_features)
    def to_dict(self):
        d=asdict(self); d.update(event_dimension=self.event_dimension, query_dimension=self.query_dimension); return d
    def sha256(self): return hashlib.sha256(json.dumps(self.to_dict(),sort_keys=True,separators=(",",":")).encode()).hexdigest()

F1_CONFIG = LeanConfiguration()

def validate_schema():
    e3=get_configuration("E3")
    expected=tuple(x for x in e3.query_features if x not in REMOVED)
    if F1_CONFIG.event_features != e3.event_features or F1_CONFIG.query_features != expected:
        raise ValueError("F1 proposal does not match current E3 ordering")
    if (F1_CONFIG.event_dimension,F1_CONFIG.query_dimension)!=(7,7): raise ValueError("Unexpected F1 dimensions")
    return True
