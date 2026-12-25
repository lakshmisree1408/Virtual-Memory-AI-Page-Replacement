"""CLI for reproducible Phase 3.5A training-only feature-selection analysis."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .correlation import correlation_matrices, strong_pairs, target_correlations
from .data import FEATURE_NAMES, load_training_sample, sha256
from .mutual_information import mutual_information_table
from .ranking import build_ranking, proposed_subsets
from .redundancy import redundancy_table


def _write_csv(frame: pd.DataFrame, path: Path, *, index: bool = False) -> None:
    frame.to_csv(path, index=index, float_format="%.12g", lineterminator="\n")


def _heatmap(matrix: pd.DataFrame, title: str, path: Path) -> None:
    size = len(matrix)
    fig, ax = plt.subplots(figsize=(13, 11))
    image = ax.imshow(matrix.to_numpy(), vmin=-1, vmax=1, cmap="coolwarm", aspect="auto")
    ax.set_xticks(range(size), labels=matrix.columns, rotation=75, ha="right", fontsize=7)
    ax.set_yticks(range(size), labels=matrix.index, fontsize=7)
    ax.set_title(title)
    fig.colorbar(image, ax=ax, label="Pearson correlation")
    fig.tight_layout()
    fig.savefig(path, dpi=170, metadata={"Software": "Phase3.5A"})
    plt.close(fig)


def _mi_plot(table: pd.DataFrame, title: str, path: Path) -> None:
    ordered = table.sort_values("mutual_information_nats")
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(ordered.feature, ordered.mutual_information_nats, color="#4F8CFF")
    ax.set_xlabel("Empirical mutual information (nats)")
    ax.set_title(title)
    ax.grid(axis="x", alpha=.25)
    fig.tight_layout()
    fig.savefig(path, dpi=170, metadata={"Software": "Phase3.5A"})
    plt.close(fig)


def _redundancy_plot(table: pd.DataFrame, path: Path) -> None:
    measured = table[(table.workload.isin(["GCC", "SWIM"])) &
                     (table.relationship_type == "exact_deterministic_transform")]
    fig, ax = plt.subplots(figsize=(7, 4))
    values = measured.verified.astype(int).tolist()
    ax.bar(measured.workload, values, color=["#35C98A" if value else "#FF6678" for value in values])
    ax.set_ylim(0, 1.15); ax.set_yticks([0, 1], ["Not verified", "Exact equivalence"])
    ax.set_title("Working-set membership vs recent-window frequency > 0")
    ax.grid(axis="y", alpha=.25)
    fig.tight_layout()
    fig.savefig(path, dpi=170, metadata={"Software": "Phase3.5A"})
    plt.close(fig)


def run(root: Path, output: Path, workloads=("GCC", "SWIM"), sample_size: int = 20_000,
        seed: int = 42, strong_threshold: float = .85, mi_bins: int = 12) -> dict:
    root = Path(root).resolve(); output = Path(output).resolve(); output.mkdir(parents=True, exist_ok=True)
    requested = tuple(name.upper() for name in workloads)
    if set(requested) != {"GCC", "SWIM"}:
        raise ValueError("the combined scientific run requires GCC and SWIM")
    frames = {}; metadata = {}; pearson = {}; spearman = {}; constants = {}
    pairs = {}; mi = {}; target_corr = {}
    for workload in requested:
        frame, info = load_training_sample(root, workload, sample_size, seed)
        frames[workload] = frame; metadata[workload] = info
        p, s, constant = correlation_matrices(frame)
        pearson[workload] = p; spearman[workload] = s; constants[workload] = constant
        pairs[workload] = strong_pairs(p, strong_threshold)
        mi[workload] = mutual_information_table(frame, mi_bins)
        target_corr[workload] = target_correlations(frame)
        lower = workload.lower()
        _write_csv(p, output / f"{lower}_correlation.csv", index=True)
        _write_csv(s, output / f"{lower}_spearman_correlation.csv", index=True)
        _write_csv(mi[workload], output / f"{lower}_mutual_information.csv")
        _write_csv(target_corr[workload], output / f"{lower}_target_correlation.csv")
        _heatmap(p, f"{workload} training-only Pearson feature correlation", output / f"{lower}_correlation_heatmap.png")
        _mi_plot(mi[workload], f"{workload} training-only mutual information", output / f"{lower}_mutual_information_ranking.png")
    redundancy = redundancy_table(frames, pairs, constants)
    ranking = build_ranking(mi, target_corr, constants)
    _write_csv(redundancy, output / "feature_redundancy.csv")
    _write_csv(ranking, output / "feature_ranking.csv")
    _redundancy_plot(redundancy, output / "feature_redundancy_comparison.png")
    (output / "proposed_feature_subsets.json").write_text(
        json.dumps(proposed_subsets(), indent=2, sort_keys=True) + "\n")
    artifacts = sorted(path for path in output.iterdir() if path.name != "analysis_manifest.json")
    manifest = {
        "schema": "phase3_5.feature_selection.v1",
        "analysis_type": "training-only univariate feature relevance and redundancy analysis",
        "root": str(root),
        "workloads": list(requested),
        "sample_size_requested_per_workload": sample_size,
        "random_seed": seed,
        "strong_correlation_threshold": strong_threshold,
        "mutual_information_estimator": {
            "name": "empirical quantile-histogram mutual information",
            "units": "nats",
            "bins": mi_bins,
            "continuous_target": "target_log",
            "note": "Regression label is quantile-binned only inside the nonparametric histogram estimator; this is not a classification task or a page-fault improvement metric.",
        },
        "feature_names": list(FEATURE_NAMES),
        "page_identity_handling": "categorical hashed embedding token documented but excluded from scalar correlation/MI ranking",
        "samples": metadata,
        "validation_or_test_data_read": False,
        "model_training_performed": False,
        "heldout_results_used_for_selection": False,
        "constant_features": constants,
        "proposed_subsets": proposed_subsets(),
        "software": {"numpy": np.__version__, "pandas": pd.__version__, "matplotlib": matplotlib.__version__},
        "artifacts": [{"path": path.name, "sha256": sha256(path)} for path in artifacts],
    }
    (output / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--workload", choices=("all", "gcc", "swim"), default="all")
    parser.add_argument("--sample-size", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    workloads = ("GCC", "SWIM") if args.workload == "all" else (args.workload.upper(),)
    if len(workloads) != 2:
        raise SystemExit("Single-workload CLI runs are intentionally disabled for the final combined report; use --workload all")
    output = args.output or args.root / "results/phase3_5"
    manifest = run(args.root, output, workloads, args.sample_size, args.seed)
    print(json.dumps({"output": str(output), "samples": manifest["samples"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
