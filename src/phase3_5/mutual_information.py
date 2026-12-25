"""Dependency-free empirical mutual-information estimator for continuous labels."""
from __future__ import annotations

import math
import numpy as np
import pandas as pd

from .data import BINARY_FEATURES, FEATURE_NAMES


def quantile_codes(values, bins: int = 12) -> np.ndarray:
    series = pd.Series(np.asarray(values, dtype=float))
    if series.nunique(dropna=True) <= 1:
        return np.zeros(len(series), dtype=np.int64)
    ranked = series.rank(method="average", pct=True).to_numpy()
    return np.minimum((ranked * bins).astype(np.int64), bins - 1)


def empirical_mutual_information(feature_codes, target_codes) -> float:
    x = np.asarray(feature_codes, dtype=np.int64)
    y = np.asarray(target_codes, dtype=np.int64)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("feature and target codes must be aligned one-dimensional arrays")
    if len(x) == 0:
        raise ValueError("mutual information requires observations")
    x_values, x_inverse = np.unique(x, return_inverse=True)
    y_values, y_inverse = np.unique(y, return_inverse=True)
    if len(x_values) <= 1 or len(y_values) <= 1:
        return 0.0
    joint = np.zeros((len(x_values), len(y_values)), dtype=np.int64)
    np.add.at(joint, (x_inverse, y_inverse), 1)
    probability = joint / joint.sum()
    px = probability.sum(axis=1, keepdims=True)
    py = probability.sum(axis=0, keepdims=True)
    expected = px @ py
    mask = probability > 0
    return float(np.sum(probability[mask] * np.log(probability[mask] / expected[mask])))


def mutual_information_table(frame: pd.DataFrame, bins: int = 12) -> pd.DataFrame:
    """Quantile-histogram MI in nats; target remains the continuous regression label."""
    if bins < 2:
        raise ValueError("bins must be at least two")
    target_codes = quantile_codes(frame.target_log.to_numpy(), bins)
    rows = []
    for name in FEATURE_NAMES:
        values = frame[name].to_numpy()
        discrete = name in BINARY_FEATURES
        codes = pd.factorize(values, sort=True)[0] if discrete else quantile_codes(values, bins)
        score = empirical_mutual_information(codes, target_codes)
        rows.append({"feature": name, "mutual_information_nats": score,
                     "feature_treatment": "discrete" if discrete else f"continuous_quantile_{bins}",
                     "target_estimator": f"continuous_target_quantile_histogram_{bins}",
                     "sample_count": len(frame)})
    output = pd.DataFrame(rows).sort_values(
        ["mutual_information_nats", "feature"], ascending=[False, True]).reset_index(drop=True)
    output["mi_rank"] = np.arange(1, len(output) + 1)
    return output
