"""Build train/validation-only arrays with causal Stage 3 histories."""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import random
from pathlib import Path

import numpy as np

from src.phase2.data import load_processed, boundaries
from src.phase2.targets import candidate_target, next_indices
from src.phase3.features import Phase3History
from .configurations import get_configuration

INPUTS = ("sequence_ids", "sequence_features", "candidate_ids", "candidate_features")


def examples(pages, operations, configuration="E3", sample_times=12000, seed=42):
    """Create sampled inputs and separate labels within one chronological split."""
    config = get_configuration(configuration)
    rng = random.Random(seed); n = len(pages)
    selected = set(rng.sample(range(n - 1), min(sample_times, n - 1)))
    future = next_indices(pages)  # labels only; never passed into Phase3History
    history = Phase3History(config)
    shadows = {f: OrderedDict() for f in (4, 8, 16, 32, 64)}
    output = {k: [] for k in (*INPUTS, "target_log", "censored", "target_bound",
                               "query_step", "candidate_page", "query_kind")}
    for i, (page, operation) in enumerate(zip(pages, operations)):
        page = int(page); history.observe(page, str(operation))
        if i in selected:
            capacity = rng.choice(list(shadows)); resident = shadows[capacity]
            candidates = list(dict.fromkeys([page] + rng.sample(list(resident), min(2, len(resident)))))
            ids, sequence = history.sequence_inputs()
            candidate_ids, candidate_features = history.candidate_inputs(candidates, [p in resident for p in candidates])
            for j, candidate in enumerate(candidates):
                target = candidate_target(history.last[candidate], i, future, n)
                if target is None: continue
                y, censored, bound = target
                values = (ids.copy(), sequence.copy(), candidate_ids[j], candidate_features[j].copy(),
                          y, censored, bound, i, candidate, int(candidate == page))
                for key, value in zip(output, values): output[key].append(value)
        for capacity, resident in shadows.items():
            if page in resident: resident.move_to_end(page)
            else:
                if len(resident) == capacity: resident.popitem(last=False)
                resident[page] = None
    dtypes = {"sequence_features": np.float32, "candidate_features": np.float32,
              "target_log": np.float32, "censored": np.bool_}
    return {key: np.asarray(value, dtype=dtypes.get(key, np.int64)) for key, value in output.items()}


def build(root: Path, train_times=12000, validation_times=3000, seed=42) -> dict:
    """Build only training and validation E3 master arrays; never reads test slices."""
    root = Path(root); out = root / "dataset/phase4"; out.mkdir(parents=True, exist_ok=True)
    combined = {"train": [], "validation": []}
    manifest = {"schema": "phase4.dataset.v1", "master_configuration": "E3", "seed": seed,
                "test_partition_read": False, "splits": {}, "source_hashes": {}}
    for workload, name in enumerate(("gcc", "swim")):
        source = root / f"dataset/processed/{name}_pages.csv"
        pages, operations = load_processed(source)
        manifest["source_hashes"][name.upper()] = hashlib.sha256(source.read_bytes()).hexdigest()
        manifest["splits"][name.upper()] = {}
        for part, (start, end), count in zip(("train", "validation"), boundaries(len(pages))[:2],
                                              (train_times, validation_times)):
            values = examples(pages[start:end], operations[start:end], "E3", count,
                              seed + workload * 100 + (0 if part == "train" else 1))
            values["workload"] = np.full(len(values["target_log"]), workload, dtype=np.int64)
            values["source_step"] = values["query_step"] + start + 1
            combined[part].append(values)
            manifest["splits"][name.upper()][part] = {
                "first_source_step": start + 1, "last_source_step": end,
                "accesses": end - start, "examples": len(values["target_log"]),
                "censored": int(values["censored"].sum())}
    for part, sets in combined.items():
        arrays = {key: np.concatenate([item[key] for item in sets]) for key in sets[0]}
        np.savez_compressed(out / f"master_{part}.npz", **arrays)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def load_master(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def select_configuration(master: dict, identifier: str) -> dict:
    identifier = identifier.upper(); get_configuration(identifier)
    output = {key: value for key, value in master.items() if key not in {"sequence_features", "candidate_features"}}
    event = master["sequence_features"]; candidate = master["candidate_features"]
    if identifier == "E0": output["sequence_features"] = event[..., :6]; output["candidate_features"] = candidate[..., :7]
    elif identifier == "E1": output["sequence_features"] = event[..., :7]; output["candidate_features"] = candidate[..., :8]
    elif identifier == "E2":
        output["sequence_features"] = event[..., :6]
        output["candidate_features"] = np.concatenate((candidate[..., :7], candidate[..., 8:9]), axis=-1)
    else: output["sequence_features"] = event; output["candidate_features"] = candidate
    config = get_configuration(identifier)
    if output["sequence_features"].shape[-1] != config.event_dimension or output["candidate_features"].shape[-1] != config.query_dimension:
        raise ValueError("Selected array dimensions do not match configuration")
    return output
