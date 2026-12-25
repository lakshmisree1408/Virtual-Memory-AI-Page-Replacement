"""Validation-first evaluation with a sealed conditional test gate."""
from __future__ import annotations
import csv, hashlib, json
from pathlib import Path

from src.phase2.data import load_processed, boundaries
from src.phase2.model import load_model
from src.phase2.policy import simulate_online as simulate_e0
from src.policies import compare
from .configurations import CANDIDATES, FRAMES
from .model import load_candidate
from .policy import simulate_online


def selection_decision(rows):
    """Pre-registered validation-only rule."""
    e0 = {(r["dataset"], r["frames"]): r["page_faults"] for r in rows if r["configuration"] == "E0"}
    decisions = []
    for candidate in CANDIDATES:
        values = [r for r in rows if r["configuration"] == candidate]
        aggregate = sum(r["page_faults"] for r in values); baseline = sum(e0[(r["dataset"], r["frames"])] for r in values)
        wins = sum(r["page_faults"] < e0[(r["dataset"], r["frames"])] for r in values)
        max_regression = max((r["page_faults"] - e0[(r["dataset"], r["frames"])]) / e0[(r["dataset"], r["frames"])] for r in values)
        eligible = aggregate < baseline and wins >= 6 and max_regression <= .01
        decisions.append({"configuration": candidate, "aggregate_faults": aggregate,
                          "e0_aggregate_faults": baseline, "change_vs_e0": aggregate - baseline,
                          "wins": wins, "max_regression_fraction": max_regression, "eligible": eligible})
    eligible = [item for item in decisions if item["eligible"]]
    selected = min(eligible, key=lambda item: item["aggregate_faults"])["configuration"] if eligible else None
    return selected, decisions


def evaluate_validation(root: Path):
    root = Path(root); rows = []; baselines = []
    models = {identifier: load_candidate(root / f"models/phase4/gru_{identifier.lower()}.pt", identifier)[0] for identifier in CANDIDATES}
    original = load_model(root / "models/gru_reuse.pt")
    for dataset in ("gcc", "swim"):
        pages, operations = load_processed(root / f"dataset/processed/{dataset}_pages.csv")
        start, end = boundaries(len(pages))[1]; pages = pages[start:end]; operations = operations[start:end]
        baseline_rows = compare(pages.tolist(), FRAMES)
        for row in baseline_rows: baselines.append({"dataset": dataset.upper(), "split": "validation", **row})
        for frames in FRAMES:
            metrics = simulate_e0(iter(pages), iter(operations), frames, original)
            rows.append({"dataset": dataset.upper(), "split": "validation", "frames": frames, "configuration": "E0", **metrics})
            for identifier, model in models.items():
                metrics = simulate_online(iter(pages), iter(operations), frames, model, identifier)
                rows.append({"dataset": dataset.upper(), "split": "validation", "frames": frames, "configuration": identifier, **metrics})
    selected, decisions = selection_decision(rows)
    return rows, baselines, selected, decisions


def evaluate_selected_test(root: Path, selected: str):
    root = Path(root); model, _ = load_candidate(root / f"models/phase4/gru_{selected.lower()}.pt", selected)
    original = load_model(root / "models/gru_reuse.pt"); rows = []
    for dataset in ("gcc", "swim"):
        pages, operations = load_processed(root / f"dataset/processed/{dataset}_pages.csv")
        start, end = boundaries(len(pages))[2]; pages = pages[start:end]; operations = operations[start:end]
        baseline = compare(pages.tolist(), FRAMES)
        for row in baseline: rows.append({"dataset": dataset.upper(), "split": "test", **row})
        for frames in FRAMES:
            for identifier, values in (("Original GRU", simulate_e0(iter(pages), iter(operations), frames, original)),
                                       (selected, simulate_online(iter(pages), iter(operations), frames, model, selected))):
                rows.append({"dataset": dataset.upper(), "split": "test", "frames": frames,
                             "algorithm": identifier, **values})
    return rows


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
