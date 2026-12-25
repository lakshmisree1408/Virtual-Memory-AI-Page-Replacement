import argparse,csv,hashlib,json,time
from pathlib import Path
import torch
from src.phase2.data import load_processed,boundaries
from src.phase2.model import load_model
from src.phase2.policy import warmup
from src.phase_hybrid.policy import simulate_hybrid

FRAMES=(4,8,16,32,64)
MARGINS=(0.0,0.05,0.10,0.20,0.40)
RECENCIES=(0.0,0.25,0.50,0.75)
PROTECTED=("models/gru_reuse.pt","models/gru_reuse_v2.pt","dataset/gcc.trace","dataset/swim.trace","results/phase2/ai_comparison.csv")

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write_csv(path,rows):
    with Path(path).open("w",newline="") as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def load_partitions(root,split):
    index={"validation":1,"test":2}[split];out={}
    for name in ("gcc","swim"):
        pages,ops=load_processed(root/f"dataset/processed/{name}_pages.csv");a,b=boundaries(len(pages))[index];out[name.upper()]=(pages[a:b],ops[a:b],a+1,b)
    return out

def main(root):
    root=Path(root).resolve();out=root/"results_hybrid/controlled_confidence_gate_2026-10-12";out.mkdir(parents=True,exist_ok=False)
    protected_before={p:sha(root/p) for p in PROTECTED};model=load_model(root/"models/gru_reuse.pt");warmup(model);torch.set_num_threads(1)
    validation=load_partitions(root,"validation");grid=[];start=time.perf_counter()
    for margin in MARGINS:
        for recency in RECENCIES:
            faults=[];lat=[]
            for dataset,(pages,ops,first,last) in validation.items():
                for frames in FRAMES:
                    m=simulate_hybrid(iter(pages),iter(ops),frames,model,margin,recency);faults.append(m["page_faults"]);lat.append(m["inference_mean_us"])
            total_accesses=sum(len(v[0]) for v in validation.values())*len(FRAMES)
            grid.append({"margin_threshold":margin,"recency_threshold":recency,"total_faults":sum(faults),
                         "summed_fault_rate":sum(f/len(next(iter(validation.values()))[0]) for f in faults),
                         "worst_configuration_faults":max(faults),"mean_inference_us":sum(lat)/len(lat)})
            print(json.dumps(grid[-1]),flush=True)
    grid.sort(key=lambda r:(r["summed_fault_rate"],r["worst_configuration_faults"],r["mean_inference_us"],r["margin_threshold"],r["recency_threshold"]))
    selected=grid[0];write_csv(out/"validation_grid.csv",grid)
    config={"policy":"GRU-LRU Hybrid","design":"normalized GRU margin AND GRU-victim recency percentile; otherwise LRU",
            "predeclared_margin_grid":MARGINS,"predeclared_recency_grid":RECENCIES,"selected_margin_threshold":selected["margin_threshold"],
            "selected_recency_threshold":selected["recency_threshold"],"selection":"minimum summed validation fault rate; ties: worst faults, latency",
            "validation_scope":"source steps 700001-850000, cold state per workload/frame","test_scope":"source steps 850001-1000000, one run after freeze",
            "original_gru_sha256":protected_before["models/gru_reuse.pt"],"causal_inputs_only":True,"opt_used_online":False}
    config_path=out/"frozen_config.json";config_path.write_text(json.dumps(config,indent=2)+"\n");config["frozen_config_sha256"]=sha(config_path)
    # The configuration is now frozen. No test values were loaded before this point.
    test=load_partitions(root,"test");hybrid=[]
    for dataset,(pages,ops,first,last) in test.items():
        for frames in FRAMES:
            print(f"Frozen test: {dataset} {frames}",flush=True)
            m=simulate_hybrid(iter(pages),iter(ops),frames,model,selected["margin_threshold"],selected["recency_threshold"])
            hybrid.append({"dataset":dataset,"first_source_step":first,"last_source_step":last,**m})
    write_csv(out/"hybrid_metrics.csv",hybrid)
    base=list(csv.DictReader((root/"results/phase2/ai_comparison.csv").open()));v2=list(csv.DictReader((root/"results_v2/controlled_evaluation_2026-10-10/v2_metrics_and_improvements.csv").open()))
    comparison=[]
    for h in hybrid:
        dataset=h["dataset"];frames=int(h["frames"]);g=next(r for r in base if r["trace"]==dataset and int(r["frames"])==frames and r["algorithm"]=="GRU-AI")
        l=next(r for r in base if r["trace"]==dataset and int(r["frames"])==frames and r["algorithm"]=="LRU");o=next(r for r in base if r["trace"]==dataset and int(r["frames"])==frames and r["algorithm"]=="OPT");vv=next(r for r in v2 if r["dataset"]==dataset and int(r["frames"])==frames)
        hf=int(h["page_faults"]);gf=int(g["page_faults"]);lf=int(l["page_faults"]);of=int(o["page_faults"])
        comparison.append({"dataset":dataset,"frames":frames,"original_gru_faults":gf,"lru_faults":lf,"gru_v2_faults":int(vv["v2_faults"]),"hybrid_faults":hf,
            "difference_hybrid_minus_original":hf-gf,"improvement_vs_original_percent":100*(gf-hf)/gf,"improvement_vs_lru_percent":100*(lf-hf)/lf,
            "gap_to_opt_faults":hf-of,"winner_original_lru_hybrid":min(((gf,"Original GRU"),(lf,"LRU"),(hf,"Hybrid")))[1],
            "hybrid_hits":int(h["page_hits"]),"hybrid_hit_rate":float(h["hit_rate"]),"hybrid_fault_rate":float(h["page_fault_rate"]),
            "hybrid_inference_mean_us":float(h["inference_mean_us"]),"original_inference_mean_us":float(g["inference_mean_us"]),"lru_fallback_rate":float(h["lru_fallback_rate"])})
    write_csv(out/"comparison.csv",comparison)
    small=[r for r in comparison if r["frames"]<=16];large=[r for r in comparison if r["frames"]>=32]
    acceptance={"aggregate_improved":sum(r["hybrid_faults"] for r in comparison)<sum(r["original_gru_faults"] for r in comparison),
        "large_frame_improvement_percent":100*(sum(r["original_gru_faults"] for r in large)-sum(r["hybrid_faults"] for r in large))/sum(r["original_gru_faults"] for r in large),
        "large_frame_at_least_2_percent":False,"small_frame_max_regression_percent":max(100*(r["hybrid_faults"]-r["original_gru_faults"])/r["original_gru_faults"] for r in small),
        "small_frame_no_more_than_1_percent":False,"gcc_aggregate_improved":False,"swim_aggregate_improved":False,
        "latency_increase_percent":100*(sum(r["hybrid_inference_mean_us"] for r in comparison)/sum(r["original_inference_mean_us"] for r in comparison)-1),"latency_within_20_percent":False}
    acceptance["large_frame_at_least_2_percent"]=acceptance["large_frame_improvement_percent"]>=2
    acceptance["small_frame_no_more_than_1_percent"]=acceptance["small_frame_max_regression_percent"]<=1
    for d in ("GCC","SWIM"):acceptance[d.lower()+"_aggregate_improved"]=sum(r["hybrid_faults"] for r in comparison if r["dataset"]==d)<sum(r["original_gru_faults"] for r in comparison if r["dataset"]==d)
    acceptance["latency_within_20_percent"]=acceptance["latency_increase_percent"]<=20
    protected_after={p:sha(root/p) for p in PROTECTED};acceptance["protected_unchanged"]=protected_before==protected_after
    acceptance["meets_measured_acceptance_criteria"]=all([acceptance["aggregate_improved"],acceptance["large_frame_at_least_2_percent"],acceptance["small_frame_no_more_than_1_percent"],acceptance["gcc_aggregate_improved"],acceptance["swim_aggregate_improved"],acceptance["latency_within_20_percent"],acceptance["protected_unchanged"]])
    metadata={"validation_seconds":time.perf_counter()-start,"config":config,"acceptance":acceptance,"protected_before":protected_before,"protected_after":protected_after}
    (out/"evaluation_metadata.json").write_text(json.dumps(metadata,indent=2)+"\n")
    print(json.dumps({"output":str(out),"selected":selected,"acceptance":acceptance},indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);a=p.parse_args();main(a.root)

