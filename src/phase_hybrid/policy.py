"""Causal confidence-gated Original-GRU/LRU policy.

The policy receives one current request at a time. Labels and oracle state are absent.
"""
from collections import OrderedDict
from time import perf_counter_ns
import math
import numpy as np
import torch
from src.phase2.features import History, HORIZON


def choose_victim(pages, scores, recencies, margin_threshold, recency_threshold):
    if not pages or len(pages) != len(scores) or len(pages) != len(recencies):
        raise ValueError("candidate arrays must have equal non-zero length")
    order=sorted(range(len(scores)),key=lambda i:(scores[i],-i),reverse=True)
    gru_index=order[0];second=scores[order[1]] if len(order)>1 else scores[gru_index]
    margin=(scores[gru_index]-second)/max(abs(scores[gru_index]),1e-12)
    lru_index=max(range(len(recencies)),key=lambda i:(recencies[i],-i))
    rank=1+sum(value < recencies[gru_index] for value in recencies)
    recency_percentile=rank/len(recencies)
    agree=gru_index==lru_index
    use_gru=agree or (margin >= margin_threshold and recency_percentile >= recency_threshold)
    chosen=gru_index if use_gru else lru_index
    return pages[chosen],{"gru_victim":pages[gru_index],"lru_victim":pages[lru_index],
        "normalized_margin":margin,"gru_recency_percentile":recency_percentile,
        "policies_agree":agree,"selected_policy":"GRU" if use_gru else "LRU"}


class GRULRUHybrid:
    def __init__(self,model,frames,margin_threshold,recency_threshold):
        if not isinstance(frames,int) or frames<1:raise ValueError("frames must be positive")
        self.model=model.eval();self.frames=frames;self.margin_threshold=float(margin_threshold);self.recency_threshold=float(recency_threshold)
        self.history=History();self.resident=OrderedDict();self.accesses=0;self.faults=0;self.scoring_ns=[]
        self.gru_choices=0;self.lru_choices=0;self.agreements=0;self.last_decision={}

    @torch.inference_mode()
    def select_victim(self):
        begin=perf_counter_ns();pages=list(self.resident);ids,events=self.history.sequence_inputs()
        candidate_ids,candidate_features=self.history.candidate_inputs(pages,[True]*len(pages))
        state=self.model.encode(torch.from_numpy(ids)[None,:],torch.from_numpy(events)[None,:]).expand(len(pages),-1)
        scores=self.model.score(state,torch.from_numpy(candidate_ids),torch.from_numpy(candidate_features)).clamp(0,math.log1p(HORIZON)).expm1().tolist()
        recencies=[self.history.current_step-self.history.last[p] for p in pages]
        victim,decision=choose_victim(pages,scores,recencies,self.margin_threshold,self.recency_threshold)
        decision["scores"]=dict(zip(pages,scores));self.last_decision=decision
        self.agreements+=int(decision["policies_agree"]);self.gru_choices+=decision["selected_policy"]=="GRU";self.lru_choices+=decision["selected_policy"]=="LRU"
        self.scoring_ns.append(perf_counter_ns()-begin);return victim

    def request(self,page,operation):
        page=int(page);self.history.observe(page,str(operation));self.accesses+=1;self.last_decision={}
        if page in self.resident:return True,None
        self.faults+=1;victim=None
        if len(self.resident)==self.frames:
            victim=self.select_victim();del self.resident[victim]
        self.resident[page]=None;return False,victim

    def metrics(self):
        hits=self.accesses-self.faults;lat=np.asarray(self.scoring_ns,dtype=np.float64)/1000;calls=len(lat)
        return {"algorithm":"GRU-LRU Hybrid","frames":self.frames,"total_memory_accesses":self.accesses,
            "page_hits":hits,"page_faults":self.faults,"hit_rate":hits/self.accesses if self.accesses else 0,
            "page_fault_rate":self.faults/self.accesses if self.accesses else 0,"eviction_inference_calls":calls,
            "inference_mean_us":float(lat.mean()) if calls else 0,"inference_p50_us":float(np.percentile(lat,50)) if calls else 0,
            "inference_p95_us":float(np.percentile(lat,95)) if calls else 0,"inference_total_seconds":float(lat.sum()/1e6),
            "gru_choices":self.gru_choices,"lru_fallbacks":self.lru_choices,"policy_agreements":self.agreements,
            "lru_fallback_rate":self.lru_choices/calls if calls else 0,"agreement_rate":self.agreements/calls if calls else 0}


def simulate_hybrid(pages,operations,frames,model,margin_threshold,recency_threshold):
    policy=GRULRUHybrid(model,frames,margin_threshold,recency_threshold)
    from itertools import zip_longest
    for page,operation in zip_longest(pages,operations):
        if page is None or operation is None:raise ValueError("mismatched streams")
        policy.request(page,str(operation))
    return policy.metrics()

