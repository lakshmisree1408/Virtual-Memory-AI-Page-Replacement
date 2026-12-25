"""Pearson/Spearman analysis with explicit constant and non-finite handling."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import FEATURE_NAMES


def prepare(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    values = frame.loc[:, FEATURE_NAMES].replace([np.inf, -np.inf], np.nan).copy()
    constants = [name for name in FEATURE_NAMES if values[name].nunique(dropna=True) <= 1]
    for name in FEATURE_NAMES:
        if values[name].isna().any():
            fill = values[name].median()
            values[name] = values[name].fillna(0.0 if pd.isna(fill) else fill)
    return values, constants


def correlation_matrices(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    values, constants = prepare(frame)
    pearson = values.corr(method="pearson").fillna(0.0)
    # Spearman is Pearson over average ranks. Computing ranks explicitly avoids
    # pandas' optional SciPy dependency and remains deterministic for ties.
    spearman = values.rank(method="average").corr(method="pearson").fillna(0.0)
    for name in FEATURE_NAMES:
        if name not in constants:
            pearson.loc[name, name] = 1.0
            spearman.loc[name, name] = 1.0
    return pearson, spearman, constants


def strong_pairs(matrix: pd.DataFrame, threshold: float = 0.85) -> list[dict]:
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1]")
    rows = []
    names = list(matrix.columns)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            coefficient = float(matrix.loc[left, right])
            if abs(coefficient) >= threshold:
                rows.append({"feature_a": left, "feature_b": right,
                             "coefficient": coefficient, "absolute_coefficient": abs(coefficient),
                             "threshold": threshold})
    return sorted(rows, key=lambda row: (-row["absolute_coefficient"], row["feature_a"], row["feature_b"]))


def target_correlations(frame: pd.DataFrame) -> pd.DataFrame:
    values, constants = prepare(frame)
    target = frame.target_log.astype(float)
    rows = []
    for name in FEATURE_NAMES:
        if name in constants:
            pearson = spearman = 0.0
        else:
            pearson = float(values[name].corr(target, method="pearson"))
            spearman = float(values[name].rank(method="average").corr(
                target.rank(method="average"), method="pearson"))
        rows.append({"feature": name, "pearson_with_target_log": pearson,
                     "spearman_with_target_log": spearman, "constant": name in constants})
    return pd.DataFrame(rows)
