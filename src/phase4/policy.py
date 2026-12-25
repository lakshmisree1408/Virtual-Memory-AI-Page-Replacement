"""Causal online policy for Stage 4 candidates; no target or oracle imports."""
from collections import OrderedDict
from time import perf_counter_ns
import math
import numpy as np
import torch
from src.phase2.features import HORIZON
from src.phase3.features import Phase3History


class Phase4GRUAI:
    def __init__(self, model, configuration, frames):
        if not isinstance(frames, int) or frames < 1: raise ValueError("frames must be positive")
        self.model = model.eval(); self.configuration = configuration; self.frames = frames
        self.history = Phase3History(configuration); self.resident = OrderedDict()
        self.accesses = self.faults = 0; self.scoring_ns = []; self.last_scores = {}

    @torch.inference_mode()
    def score_residents(self):
        start = perf_counter_ns(); pages = list(self.resident)
        ids, events = self.history.sequence_inputs(); candidate_ids, candidates = self.history.candidate_inputs(pages, [True] * len(pages))
        state = self.model.encode(torch.from_numpy(ids).unsqueeze(0), torch.from_numpy(events).unsqueeze(0)).expand(len(pages), -1)
        scores = self.model.score(state, torch.from_numpy(candidate_ids), torch.from_numpy(candidates)).clamp(0, math.log1p(HORIZON)).expm1().tolist()
        self.scoring_ns.append(perf_counter_ns() - start); self.last_scores = dict(zip(pages, scores))
        return pages[max(range(len(pages)), key=lambda index: scores[index])]

    def request(self, page, operation):
        page = int(page); self.history.observe(page, operation); self.accesses += 1; self.last_scores = {}
        if page in self.resident: return True, None
        self.faults += 1; victim = None
        if len(self.resident) == self.frames: victim = self.score_residents(); del self.resident[victim]
        self.resident[page] = None; return False, victim

    def metrics(self):
        hits = self.accesses - self.faults; timing = np.asarray(self.scoring_ns, dtype=float) / 1000
        return {"page_hits": hits, "page_faults": self.faults,
                "hit_rate": hits / self.accesses if self.accesses else 0,
                "page_fault_rate": self.faults / self.accesses if self.accesses else 0,
                "total_memory_accesses": self.accesses, "eviction_calls": len(timing),
                "inference_mean_us": float(timing.mean()) if len(timing) else 0,
                "inference_p95_us": float(np.percentile(timing, 95)) if len(timing) else 0}


def simulate_online(pages, operations, frames, model, configuration):
    from itertools import zip_longest
    policy = Phase4GRUAI(model, configuration, frames)
    for page, operation in zip_longest(pages, operations):
        if page is None or operation is None: raise ValueError("Mismatched streams")
        policy.request(page, str(operation))
    return policy.metrics()
