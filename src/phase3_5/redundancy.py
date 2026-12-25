"""Exact and empirical redundancy checks for Phase 3 features."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.phase3.features import Phase3History


RECENT = "candidate_recent_window_frequency"
WORKING = "candidate_working_set_membership_window_64"


def working_set_equivalent(frame: pd.DataFrame) -> bool:
    return bool(np.array_equal((frame[RECENT].to_numpy() > 0).astype(float),
                               frame[WORKING].to_numpy()))


def boundary_examples() -> list[dict]:
    history = Phase3History("E3")
    rows = []
    history.observe(7, "R")
    rows.append(_row(history, 7, "first_access"))
    history.observe(7, "W")
    rows.append(_row(history, 7, "repeated_access"))
    for page in range(100, 163):
        history.observe(page, "R")
    rows.append(_row(history, 7, "window_boundary_before_expiry"))
    history.observe(999, "R")
    rows.append(_row(history, 7, "page_leaves_window"))
    alternating = Phase3History("E3")
    for page in [1, 2] * 40:
        alternating.observe(page, "R")
    rows.append(_row(alternating, 1, "alternating_pattern"))
    return rows


def _row(history: Phase3History, page: int, case: str) -> dict:
    _, values = history.candidate_inputs([page], [False])
    recent = float(values[0, 2]); working = float(values[0, 8])
    return {"case": case, "recent_window_frequency_scaled": recent,
            "working_set_membership": working,
            "equivalent": bool((recent > 0) == bool(working))}


def redundancy_table(frames: dict[str, pd.DataFrame], strong_pairs: dict[str, list[dict]],
                     constants: dict[str, list[str]]) -> pd.DataFrame:
    rows = []
    for workload, frame in frames.items():
        rows.append({"workload": workload, "relationship_type": "exact_deterministic_transform",
                     "feature_a": WORKING, "feature_b": RECENT,
                     "relationship": "working_set_membership == 1(recent_window_frequency > 0)",
                     "verified": working_set_equivalent(frame), "evidence_count": len(frame)})
        for name in constants[workload]:
            rows.append({"workload": workload, "relationship_type": "constant_in_sample",
                         "feature_a": name, "feature_b": "", "relationship": "single observed value",
                         "verified": True, "evidence_count": len(frame)})
        for pair in strong_pairs[workload]:
            rows.append({"workload": workload, "relationship_type": "high_pearson_correlation",
                         "feature_a": pair["feature_a"], "feature_b": pair["feature_b"],
                         "relationship": f"Pearson={pair['coefficient']:.6f}; threshold={pair['threshold']}",
                         "verified": True, "evidence_count": len(frame)})
    for row in boundary_examples():
        rows.append({"workload": "SYNTHETIC_BOUNDARY", "relationship_type": "boundary_test",
                     "feature_a": WORKING, "feature_b": RECENT,
                     "relationship": f"{row['case']}: recent={row['recent_window_frequency_scaled']:.6f}; working={row['working_set_membership']:.0f}",
                     "verified": row["equivalent"], "evidence_count": 1})
    return pd.DataFrame(rows)
