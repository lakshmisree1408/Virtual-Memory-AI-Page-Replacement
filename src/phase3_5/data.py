"""Load aligned causal features and labels from the frozen training arrays only."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from src.phase3.config import get_configuration


EVENT_NAMES = tuple(f"event_{name}" for name in get_configuration("E3").event_features)
CANDIDATE_NAMES = tuple(f"candidate_{name}" for name in get_configuration("E3").query_features)
FEATURE_NAMES = EVENT_NAMES + CANDIDATE_NAMES
BINARY_FEATURES = {
    "event_is_write", "event_seen_before", "candidate_last_operation_is_write",
    "candidate_seen", "candidate_is_resident",
    "candidate_working_set_membership_window_64",
}
WORKLOAD_IDS = {"GCC": 0, "SWIM": 1}
TRAIN_LAST_SOURCE_STEP = 700_000


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    if Path(path).name != "master_train.npz":
        raise ValueError("Phase 3.5A accepts only master_train.npz")
    with np.load(path, allow_pickle=False) as values:
        return {name: values[name] for name in values.files}


def load_training_sample(root: Path, workload: str, sample_size: int = 20_000,
                         seed: int = 42) -> tuple[pd.DataFrame, dict]:
    """Return an uncensored, reproducible workload sample from source steps <=700000."""
    root = Path(root)
    name = workload.upper()
    if name not in WORKLOAD_IDS:
        raise ValueError("workload must be GCC or SWIM")
    if not isinstance(sample_size, int) or isinstance(sample_size, bool) or sample_size < 1:
        raise ValueError("sample_size must be a positive integer")
    source = root / "dataset/phase4/master_train.npz"
    arrays = _load_npz(source)
    required = {"sequence_features", "candidate_features", "target_log", "target_bound",
                "censored", "workload", "source_step", "query_step", "candidate_page"}
    missing = required.difference(arrays)
    if missing:
        raise ValueError(f"training arrays missing: {sorted(missing)}")
    if arrays["sequence_features"].shape[-1] != len(EVENT_NAMES):
        raise ValueError("event feature schema mismatch")
    if arrays["candidate_features"].shape[-1] != len(CANDIDATE_NAMES):
        raise ValueError("candidate feature schema mismatch")
    eligible = np.flatnonzero(
        (arrays["workload"] == WORKLOAD_IDS[name])
        & (~arrays["censored"].astype(bool))
        & (arrays["source_step"] <= TRAIN_LAST_SOURCE_STEP)
    )
    count = min(sample_size, len(eligible))
    rng = np.random.default_rng(seed + WORKLOAD_IDS[name] * 10_000)
    chosen = np.sort(rng.choice(eligible, size=count, replace=False))
    event = arrays["sequence_features"][chosen, -1, :].astype(np.float64)
    candidate = arrays["candidate_features"][chosen].astype(np.float64)
    matrix = np.concatenate((event, candidate), axis=1)
    frame = pd.DataFrame(matrix, columns=FEATURE_NAMES)
    frame["target_log"] = arrays["target_log"][chosen].astype(np.float64)
    frame["target_distance"] = arrays["target_bound"][chosen].astype(np.float64)
    frame["source_step"] = arrays["source_step"][chosen].astype(np.int64)
    frame["query_step"] = arrays["query_step"][chosen].astype(np.int64)
    frame["candidate_page"] = arrays["candidate_page"][chosen].astype(np.int64)
    if not np.allclose(frame.target_log.to_numpy(), np.log1p(frame.target_distance.to_numpy()),
                       rtol=1e-6, atol=1e-6):
        raise ValueError("training target alignment failed")
    values = frame[list(FEATURE_NAMES)].to_numpy()
    if not np.isfinite(values).all():
        raise ValueError("non-finite feature values found")
    metadata = {
        "workload": name,
        "input": "dataset/phase4/master_train.npz",
        "input_sha256": sha256(source),
        "split": "train",
        "eligible_uncensored_examples": int(len(eligible)),
        "sample_count": int(count),
        "sample_size_requested": int(sample_size),
        "random_seed": int(seed + WORKLOAD_IDS[name] * 10_000),
        "sampling": "uniform without replacement from uncensored training query examples; sorted after selection",
        "source_step_min": int(frame.source_step.min()),
        "source_step_max": int(frame.source_step.max()),
        "target": "target_log = log1p(exact next-use distance); supervised label only",
        "feature_schema": "phase3.features.v1 / E3",
        "event_shape": [int(count), len(EVENT_NAMES)],
        "candidate_shape": [int(count), len(CANDIDATE_NAMES)],
        "page_identity": "hashed candidate/event tokens are categorical embedding inputs and excluded from scalar ranking",
    }
    if metadata["source_step_max"] > TRAIN_LAST_SOURCE_STEP:
        raise AssertionError("non-training source step entered analysis")
    return frame, metadata
