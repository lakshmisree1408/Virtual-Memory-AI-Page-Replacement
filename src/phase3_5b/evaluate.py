from __future__ import annotations
import csv,hashlib,json,platform,time
from pathlib import Path
import numpy as np,torch
from src.phase2.data import load_processed
from src.phase2.model import load_model
from src.phase2.policy import GRUAI
from src.phase4.model import load_candidate
from src.phase4.policy import Phase4GRUAI
from .model import load_f1
from .policy import F1Policy

FRAMES=(4,8,16,32,64)

def run_policy(policy,pages,ops):
    started=time.perf_counter()
    for page,op in zip(pages,ops): policy.request(page,str(op))
    elapsed=time.perf_counter()-started
    base=policy.metrics(); raw=getattr(policy,"scoring_ns",None)
    if raw is not None:
        x=np.asarray(raw[20:],dtype=float)/1000
        base.update(inference_mean_us=float(x.mean()) if len(x) else 0.,inference_median_us=float(np.median(x)) if len(x) else 0.,inference_p95_us=float(np.percentile(x,95)) if len(x) else 0.,timed_evictions=len(x))
    base["total_evaluation_seconds"]=elapsed;return base

def evaluate(root:Path):
    root=Path(root);torch.set_num_threads(1)
    models={"Original GRU":load_model(root/"models/gru_reuse.pt"),"E1":load_candidate(root/"models/phase4/gru_e1.pt","E1")[0],"E3":load_candidate(root/"models/phase4/gru_e3.pt","E3")[0],"F1":load_f1(root/"models/phase3_5b/f1_lean_history.pt")[0]}
    rows=[];lat=[]
    for name in ("gcc","swim"):
        pages,ops=load_processed(root/f"dataset/processed/{name}_pages.csv");pages=pages[700000:850000];ops=ops[700000:850000]
        for frames in FRAMES:
            for policy_name,model in models.items():
                policy=GRUAI(model,frames) if policy_name=="Original GRU" else (F1Policy(model,frames) if policy_name=="F1" else Phase4GRUAI(model,policy_name,frames))
                m=run_policy(policy,pages,ops); row={"dataset":name.upper(),"frames":frames,"policy":policy_name,"evaluation_split":"existing_validation_700001_850000_exploratory","random_seed":42,**m};rows.append(row)
                lat.append({k:row[k] for k in ("dataset","frames","policy","evaluation_split","inference_mean_us","inference_median_us","inference_p95_us","timed_evictions","total_evaluation_seconds")})
    e3={(r["dataset"],r["frames"]):r["page_faults"] for r in rows if r["policy"]=="E3"}
    for r in rows:r["relative_fault_difference_vs_e3_percent"]=(r["page_faults"]-e3[(r["dataset"],r["frames"])])/e3[(r["dataset"],r["frames"])]*100
    return rows,lat

def write_csv(path,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w",newline="") as h:w=csv.DictWriter(h,fieldnames=fields);w.writeheader();w.writerows(rows)

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
