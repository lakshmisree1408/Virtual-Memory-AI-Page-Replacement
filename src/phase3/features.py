"""Causal Phase 3 feature extraction layered over the frozen Phase 2 schema."""
from __future__ import annotations

from collections import Counter
import numpy as np

from src.phase2.features import History, scaled
from .config import MEAN_REUSE, WORKING_SET, FeatureConfiguration, get_configuration


class Phase3History(History):
    """History with explicitly configured, online-safe feature extensions.

    `observe` first performs the accepted Phase 2 update. A gap ending at the
    current access is then a completed historical interval and may be added to
    the running mean. No next access or suffix is inspected.
    """

    def __init__(self, configuration: str | FeatureConfiguration = "E0"):
        super().__init__()
        self.configuration = (get_configuration(configuration)
                              if isinstance(configuration, str) else configuration)
        self.completed_reuse_sum = Counter()
        self.completed_reuse_count = Counter()

    def mean_completed_reuse_interval(self, page: int) -> float:
        count = self.completed_reuse_count[int(page)]
        return self.completed_reuse_sum[int(page)] / count if count else 0.0

    def observe(self, page, operation):
        raw = super().observe(page, operation)
        page = int(page)
        recency, _, _, _, _, seen = raw
        if seen:
            self.completed_reuse_sum[page] += recency
            self.completed_reuse_count[page] += 1
        if MEAN_REUSE in self.configuration.event_features:
            token, base = self.sequence.pop()
            extended = tuple(base) + (scaled(self.mean_completed_reuse_interval(page)),)
            self.sequence.append((token, extended))
        return raw + ((self.mean_completed_reuse_interval(page),)
                      if MEAN_REUSE in self.configuration.event_features else ())

    def sequence_inputs(self):
        ids = np.zeros(self.configuration.sequence_length, dtype=np.int64)
        events = np.zeros((self.configuration.sequence_length,
                           self.configuration.event_dimension), dtype=np.float32)
        sequence = list(self.sequence)
        offset = self.configuration.sequence_length - len(sequence)
        for i, (page, features) in enumerate(sequence, offset):
            ids[i] = page
            events[i] = features
        return ids, events

    def candidate_inputs(self, pages, resident_flags):
        ids, base = super().candidate_inputs(pages, resident_flags)
        extras = []
        for page in pages:
            values = []
            if MEAN_REUSE in self.configuration.query_features:
                values.append(scaled(self.mean_completed_reuse_interval(int(page))))
            if WORKING_SET in self.configuration.query_features:
                # Exact indicator derived from the same current 64-access
                # history used by Phase 2 recent_window_frequency.
                values.append(float(self.window_count[int(page)] > 0))
            extras.append(values)
        if extras and extras[0]:
            base = np.concatenate((base, np.asarray(extras, dtype=np.float32)), axis=1)
        if base.shape[1] != self.configuration.query_dimension:
            raise ValueError("Candidate feature dimension does not match configuration")
        return ids, base


def assert_phase2_compatibility() -> None:
    """Prove E0 retains the accepted dimensions and deterministic ordering."""
    from src.phase2.features import EVENT_FEATURES, QUERY_FEATURES
    e0 = get_configuration("E0")
    if e0.event_features != EVENT_FEATURES or e0.query_features != QUERY_FEATURES:
        raise AssertionError("E0 no longer matches the accepted Phase 2 schema")
