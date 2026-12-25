from __future__ import annotations
import random
from collections import OrderedDict
import numpy as np
from src.phase2.data import load_processed
from src.phase2.targets import candidate_target,next_indices
from .features import F1History

INPUTS=("sequence_ids","sequence_features","candidate_ids","candidate_features")

def examples(pages,operations,sample_times,seed):
    rng=random.Random(seed); n=len(pages); selected=set(rng.sample(range(n-1),min(sample_times,n-1)))
    future=next_indices(pages); history=F1History(); shadows={f:OrderedDict() for f in (4,8,16,32,64)}
    out={k:[] for k in (*INPUTS,"target_log","censored","target_bound","query_step","candidate_page","query_kind")}
    for i,(page,op) in enumerate(zip(pages,operations)):
        page=int(page); history.observe(page,str(op))
        if i in selected:
            resident=shadows[rng.choice(list(shadows))]
            candidates=list(dict.fromkeys([page]+rng.sample(list(resident),min(2,len(resident)))))
            ids,seq=history.sequence_inputs(); cids,features=history.candidate_inputs(candidates,[p in resident for p in candidates])
            for j,candidate in enumerate(candidates):
                target=candidate_target(history.last[candidate],i,future,n)
                if target is None: continue
                y,censored,bound=target
                vals=(ids.copy(),seq.copy(),cids[j],features[j].copy(),y,censored,bound,i,candidate,int(candidate==page))
                for key,val in zip(out,vals): out[key].append(val)
        for cap,resident in shadows.items():
            if page in resident: resident.move_to_end(page)
            else:
                if len(resident)==cap: resident.popitem(last=False)
                resident[page]=None
    dtypes={"sequence_features":np.float32,"candidate_features":np.float32,"target_log":np.float32,"censored":np.bool_}
    return {k:np.asarray(v,dtype=dtypes.get(k,np.int64)) for k,v in out.items()}

def build_nested(root,train_times=12000,development_times=3000,seed=42):
    combined={"train":[],"development":[]}; meta={"heldout_read":False,"ranges":{}}
    for wi,name in enumerate(("gcc","swim")):
        pages,ops=load_processed(root/f"dataset/processed/{name}_pages.csv"); meta["ranges"][name.upper()]={}
        for part,start,end,count,offset in (("train",0,600000,train_times,0),("development",600000,700000,development_times,1)):
            values=examples(pages[start:end],ops[start:end],count,seed+wi*100+offset)
            values["workload"]=np.full(len(values["target_log"]),wi,dtype=np.int64); values["source_step"]=values["query_step"]+start+1
            combined[part].append(values); meta["ranges"][name.upper()][part]=[start+1,end]
    return {part:{k:np.concatenate([x[k] for x in sets]) for k in sets[0]} for part,sets in combined.items()},meta
