from collections import OrderedDict
from time import perf_counter_ns
import math,numpy as np,torch
from src.phase2.features import HORIZON
from .features import F1History

class F1Policy:
    def __init__(self,model,frames,warmup_evictions=20):
        self.model=model.eval();self.frames=frames;self.history=F1History();self.resident=OrderedDict();self.accesses=self.faults=0;self.times=[];self.warmup=warmup_evictions;self.calls=0;self.last_scores={}
    @torch.inference_mode()
    def score_residents(self):
        start=perf_counter_ns();pages=list(self.resident);ids,events=self.history.sequence_inputs();cids,cand=self.history.candidate_inputs(pages,[True]*len(pages))
        state=self.model.encode(torch.from_numpy(ids).unsqueeze(0),torch.from_numpy(events).unsqueeze(0)).expand(len(pages),-1);scores=self.model.score(state,torch.from_numpy(cids),torch.from_numpy(cand)).clamp(0,math.log1p(HORIZON)).expm1().tolist();elapsed=perf_counter_ns()-start
        if self.calls>=self.warmup:self.times.append(elapsed)
        self.calls+=1;self.last_scores=dict(zip(pages,scores));return pages[max(range(len(pages)),key=lambda i:scores[i])]
    def request(self,page,operation):
        page=int(page);self.history.observe(page,str(operation));self.accesses+=1
        if page in self.resident:return True,None
        self.faults+=1;victim=None
        if len(self.resident)==self.frames:victim=self.score_residents();del self.resident[victim]
        self.resident[page]=None;return False,victim
    def metrics(self):
        x=np.asarray(self.times,dtype=float)/1000;hits=self.accesses-self.faults
        return {"total_memory_accesses":self.accesses,"page_hits":hits,"page_faults":self.faults,"hit_rate":hits/self.accesses,"page_fault_rate":self.faults/self.accesses,"inference_mean_us":float(x.mean()) if len(x) else 0.,"inference_median_us":float(np.median(x)) if len(x) else 0.,"inference_p95_us":float(np.percentile(x,95)) if len(x) else 0.,"timed_evictions":len(x)}

def simulate(pages,ops,frames,model):
    p=F1Policy(model,frames)
    for page,op in zip(pages,ops):p.request(page,str(op))
    return p.metrics()
