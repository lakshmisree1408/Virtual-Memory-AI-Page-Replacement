#!/usr/bin/env python3
"""Independent integrity check for the seven-policy comparison."""
import argparse,csv,hashlib,inspect,json,os,re,subprocess,sys
from pathlib import Path

ALGORITHMS=("FIFO","LRU","LFU","OPT","Original GRU","GRU-V2","GRU-LRU Hybrid")
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):
    with Path(p).open(newline="") as f:return list(csv.DictReader(f))

def main(root):
    root=Path(root).resolve();out=root/"reports/test_evaluation/comprehensive_analysis";out.mkdir(parents=True,exist_ok=True)
    protected=["models/gru_reuse.pt","models/gru_reuse_v2.pt","dataset/gcc.trace","dataset/swim.trace","results/phase2/ai_comparison.csv"]
    before={p:sha(root/p) for p in protected};env=os.environ.copy();env["PYTHONPYCACHEPREFIX"]="/tmp/vm_comprehensive_pycache"
    proc=subprocess.run([sys.executable,"-m","unittest","discover","-s","src","-p","test*.py","-v"],cwd=root,env=env,text=True,capture_output=True)
    log=proc.stdout+proc.stderr;(out/"tests.log").write_text(log);m=re.search(r"Ran (\d+) tests",log)
    rows=read(root/"results_hybrid/controlled_confidence_gate_2026-10-12/all_algorithm_comparison.csv");issues=[]
    if len(rows)!=70:issues.append(f"Expected 70 rows, found {len(rows)}")
    index={(r["dataset"],int(r["frames"]),r["algorithm"]):r for r in rows}
    if len(index)!=len(rows):issues.append("Duplicate dataset/frame/algorithm row")
    for dataset in ("GCC","SWIM"):
        for frames in (4,8,16,32,64):
            group=[]
            for algorithm in ALGORITHMS:
                r=index.get((dataset,frames,algorithm))
                if not r:issues.append(f"Missing {dataset}/{frames}/{algorithm}");continue
                group.append(r);total=int(r["total_accesses"]);hits=int(r["page_hits"]);faults=int(r["page_faults"])
                if total!=150000 or hits+faults!=total:issues.append(f"Count error {dataset}/{frames}/{algorithm}")
                if abs(float(r["hit_rate"])-hits/total)>1e-12 or abs(float(r["page_fault_rate"])-faults/total)>1e-12:issues.append(f"Rate error {dataset}/{frames}/{algorithm}")
            if len(group)==7:
                opt=int(index[(dataset,frames,"OPT")]["page_faults"])
                if any(int(r["page_faults"])<opt for r in group if r["algorithm"]!="OPT"):issues.append(f"Causal policy beats OPT {dataset}/{frames}")
    hybrid=read(root/"results_hybrid/controlled_confidence_gate_2026-10-12/hybrid_metrics.csv")
    if any((r["first_source_step"],r["last_source_step"],r["total_memory_accesses"])!=("850001","1000000","150000") for r in hybrid):issues.append("Hybrid test scope mismatch")
    config=json.loads((root/"results_hybrid/controlled_confidence_gate_2026-10-12/frozen_config.json").read_text())
    if config["original_gru_sha256"]!=before["models/gru_reuse.pt"]:issues.append("Hybrid Original-GRU identity mismatch")
    policy=(root/"src/phase_hybrid/policy.py").read_text()
    if "src.phase2.targets" in policy or "src.policies" in policy:issues.append("Hybrid imports target/oracle implementation")
    after={p:sha(root/p) for p in protected}
    if before!=after:issues.append("Protected artifact changed")
    result={"status":"PASS" if proc.returncode==0 and not issues else "FAIL","tests_run":int(m.group(1)) if m else None,"tests_passed":proc.returncode==0,
            "comparison_rows":len(rows),"configurations":10,"identical_test_scope":not any("scope" in x for x in issues),"protected_before":before,"protected_after":after,
            "protected_unchanged":before==after,"original_gru_sha256":before["models/gru_reuse.pt"],"gru_v2_sha256":before["models/gru_reuse_v2.pt"],
            "causal_source_check":not any("target/oracle" in x for x in issues),"issues":issues}
    (out/"integrity.json").write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result,indent=2));raise SystemExit(0 if result["status"]=="PASS" else 1)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[2]);a=p.parse_args();main(a.root)

