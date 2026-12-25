"""Online-only GRU-AI. No labels, future lookups, trace indexing, or OPT imports."""
from collections import OrderedDict
from time import perf_counter_ns
import math
import numpy as np
import torch
from .features import History,HORIZON,SEQUENCE_LENGTH,EVENT_FEATURES,QUERY_FEATURES


class GRUAI:
    def __init__(self,model,frames):
        if not isinstance(frames,int) or frames<1:raise ValueError('frames must be positive')
        self.model=model.eval();self.frames=frames;self.history=History();self.resident=OrderedDict()
        self.faults=0;self.accesses=0;self.scoring_ns=[];self.forward_ns=[];self.candidate_counts=[]
        self.last_scores={}

    @torch.inference_mode()
    def score_residents(self):
        begin=perf_counter_ns()
        pages=list(self.resident)
        sequence_ids,sequence_features=self.history.sequence_inputs()
        candidate_ids,candidate_features=self.history.candidate_inputs(pages,[True]*len(pages))
        seq_ids=torch.from_numpy(sequence_ids).unsqueeze(0)
        seq_features=torch.from_numpy(sequence_features).unsqueeze(0)
        cand_ids=torch.from_numpy(candidate_ids);cand_features=torch.from_numpy(candidate_features)
        start_forward=perf_counter_ns()
        state=self.model.encode(seq_ids,seq_features).expand(len(pages),-1)
        predicted=self.model.score(state,cand_ids,cand_features).clamp(0,math.log1p(HORIZON)).expm1()
        # CPU synchronization is implicit; this policy intentionally runs on CPU.
        scores=predicted.tolist();stop_forward=perf_counter_ns()
        victim=pages[max(range(len(pages)),key=lambda i:scores[i])]
        stop=perf_counter_ns()
        self.scoring_ns.append(stop-begin);self.forward_ns.append(stop_forward-start_forward)
        self.candidate_counts.append(len(pages));self.last_scores=dict(zip(pages,scores))
        return victim

    def request(self,page,operation):
        page=int(page);self.history.observe(page,operation);self.accesses+=1
        self.last_scores={}
        if page in self.resident:return True,None
        self.faults+=1;victim=None
        if len(self.resident)==self.frames:
            victim=self.score_residents();del self.resident[victim]
        self.resident[page]=None
        return False,victim

    def metrics(self):
        hits=self.accesses-self.faults
        score=np.asarray(self.scoring_ns,dtype=np.float64)/1000
        forward=np.asarray(self.forward_ns,dtype=np.float64)/1000
        return {'algorithm':'GRU-AI','frames':self.frames,'total_memory_accesses':self.accesses,
                'page_hits':hits,'page_faults':self.faults,
                'hit_rate':hits/self.accesses if self.accesses else 0,
                'page_fault_rate':self.faults/self.accesses if self.accesses else 0,
                'eviction_inference_calls':len(score),
                'inference_mean_us':float(score.mean()) if len(score) else 0,
                'inference_p50_us':float(np.percentile(score,50)) if len(score) else 0,
                'inference_p95_us':float(np.percentile(score,95)) if len(score) else 0,
                'inference_total_seconds':float(score.sum()/1e6),
                'forward_mean_us':float(forward.mean()) if len(forward) else 0,
                'mean_scoring_us_per_candidate':float(score.sum()/sum(self.candidate_counts)) if len(score) else 0}


@torch.inference_mode()
def warmup(model):
    for _ in range(10):
        model(torch.zeros((1,SEQUENCE_LENGTH),dtype=torch.long),
              torch.zeros((1,SEQUENCE_LENGTH,len(EVENT_FEATURES))),torch.ones(1,dtype=torch.long),
              torch.zeros((1,len(QUERY_FEATURES))))


def simulate_online(pages,operations,frames,model):
    """Accepts one-pass iterators. Only the current request is delivered to policy."""
    policy=GRUAI(model,frames)
    from itertools import zip_longest
    for page,operation in zip_longest(pages,operations):
        if page is None or operation is None:raise ValueError('Mismatched page/operation streams')
        policy.request(page,str(operation))
    return policy.metrics()
