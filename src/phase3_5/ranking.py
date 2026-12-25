"""Transparent multi-criterion feature ranking without an arbitrary composite score."""
from __future__ import annotations

import pandas as pd

from .data import BINARY_FEATURES, FEATURE_NAMES
from .redundancy import WORKING


def build_ranking(mi_tables: dict[str, pd.DataFrame], target_corr: dict[str, pd.DataFrame],
                  constants: dict[str, list[str]]) -> pd.DataFrame:
    rows = []
    for name in FEATURE_NAMES:
        gcc_mi = float(mi_tables["GCC"].set_index("feature").loc[name, "mutual_information_nats"])
        swim_mi = float(mi_tables["SWIM"].set_index("feature").loc[name, "mutual_information_nats"])
        gcc_corr = target_corr["GCC"].set_index("feature").loc[name]
        swim_corr = target_corr["SWIM"].set_index("feature").loc[name]
        exact = name == WORKING
        constant_workloads = ",".join(w for w in ("GCC", "SWIM") if name in constants[w])
        if exact:
            recommendation = "Redundant control: retain in frozen E3, exclude from lean future subset"
        elif constant_workloads:
            recommendation = "Investigate/remove from future scalar subset; constant in sampled query context"
        elif "mean_historical_completed_reuse_interval" in name:
            recommendation = "Retain for future validation; causal, non-equivalent, and E1/E3 ablation was favorable"
        else:
            recommendation = "Retain baseline compatibility; judge interactions with validation ablation, not MI alone"
        rows.append({
            "feature": name,
            "feature_type": "binary" if name in BINARY_FEATURES else "continuous_scaled",
            "gcc_mi_nats": gcc_mi,
            "swim_mi_nats": swim_mi,
            "mean_mi_nats_descriptive_only": (gcc_mi + swim_mi) / 2,
            "gcc_abs_pearson_target": abs(float(gcc_corr.pearson_with_target_log)),
            "swim_abs_pearson_target": abs(float(swim_corr.pearson_with_target_log)),
            "gcc_abs_spearman_target": abs(float(gcc_corr.spearman_with_target_log)),
            "swim_abs_spearman_target": abs(float(swim_corr.spearman_with_target_log)),
            "causal_online_available": True,
            "exactly_redundant": exact,
            "constant_workloads": constant_workloads,
            "computational_cost": "O(1); existing state" if not "mean_historical" in name else "O(1); two counters per page",
            "ablation_context": "E1/E3 favorable on validation" if "mean_historical" in name else ("E2 near-neutral; E3 retained" if exact else "baseline feature"),
            "recommendation": recommendation,
        })
    output = pd.DataFrame(rows).sort_values(
        ["mean_mi_nats_descriptive_only", "feature"], ascending=[False, True]).reset_index(drop=True)
    output["descriptive_mi_rank"] = range(1, len(output) + 1)
    return output


def proposed_subsets() -> list[dict]:
    return [{
        "identifier": "F1_LEAN_HISTORY_PROPOSAL",
        "status": "proposal_only_no_training",
        "included": [name for name in FEATURE_NAMES if name not in {
            "candidate_working_set_membership_window_64", "candidate_seen"}],
        "excluded": ["candidate_working_set_membership_window_64", "candidate_seen"],
        "reason": "Remove one exact transform and one constant-in-training-query scalar while preserving mean reuse and all nonconstant baseline signals.",
        "expected_computational_effect": "Two fewer candidate scalars; marginal tensor/feature-construction reduction.",
        "potential_information_loss": "candidate_seen is constant in sampled training queries but may encode a defensive invariant in other integrations; removal requires compatibility review.",
        "compatibility": "Requires a new input dimension/checkpoint; cannot load E0-E3 weights.",
        "required_validation": "Train from scratch on train split, select only on validation, and keep held-out test sealed.",
        "novelty_note": "Not presented as a proven improvement or a renamed E1 configuration.",
    }]
