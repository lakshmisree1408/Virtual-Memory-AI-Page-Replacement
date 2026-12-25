#!/usr/bin/env python3
"""Read-only seven-policy diagnostic analysis."""
import argparse,csv,json
from collections import defaultdict
from pathlib import Path

CAUSAL=("FIFO","LRU","LFU","Original GRU","GRU-V2","GRU-LRU Hybrid")
ALL=CAUSAL+("OPT",)

def read(path):
    with path.open(newline="") as f:return list(csv.DictReader(f))

def main(root):
    root=Path(root).resolve();out=root/"reports/data_diagnostics/comprehensive_analysis";out.mkdir(parents=True,exist_ok=True)
    source=read(root/"results_hybrid/controlled_confidence_gate_2026-10-12/all_algorithm_comparison.csv")
    index={(r["dataset"],int(r["frames"]),r["algorithm"]):r for r in source};best=[];gru_counts={"FIFO":0,"LRU":0,"LFU":0};traditional=[]
    for dataset in ("GCC","SWIM"):
        for frames in (4,8,16,32,64):
            faults={a:int(index[(dataset,frames,a)]["page_faults"]) for a in ALL}
            winner=min(CAUSAL,key=lambda a:(faults[a],CAUSAL.index(a)))
            best.append({"dataset":dataset,"frames":frames,"best_causal":winner,"best_causal_faults":faults[winner],"opt_faults":faults["OPT"],"gap_to_opt":faults[winner]-faults["OPT"]})
            for baseline in ("FIFO","LRU","LFU"):
                if faults["Original GRU"]<faults[baseline]:gru_counts[baseline]+=1
                elif faults[baseline]<faults["Original GRU"]:traditional.append({"dataset":dataset,"frames":frames,"algorithm":baseline,"traditional_faults":faults[baseline],"gru_faults":faults["Original GRU"]})
    aggregates=[]
    for algorithm in ALL:
        faults=sum(int(r["page_faults"]) for r in source if r["algorithm"]==algorithm);opt=sum(int(r["page_faults"]) for r in source if r["algorithm"]=="OPT")
        aggregates.append({"algorithm":algorithm,"aggregate_faults":faults,"gap_to_opt":faults-opt,"gap_to_opt_percent":100*(faults-opt)/opt})
    for name,rows in (("best_causal.csv",best),("aggregate_faults.csv",aggregates),("traditional_beats_original_gru.csv",traditional)):
        with (out/name).open("w",newline="") as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    analysis={"best_causal":best,"original_gru_beats":{"FIFO":gru_counts["FIFO"],"LRU":gru_counts["LRU"],"LFU":gru_counts["LFU"]},"traditional_beats_gru":traditional,"aggregates":aggregates,
              "common_errors":["overestimating a soon-reused page","ranking ambiguity as resident sets grow","workload-sensitive score calibration"],
              "complementary_strengths":{"FIFO":"low-cost stable insertion-order fallback; only beats Original GRU at SWIM-64 among FIFO comparisons","LRU":"strong causal recency baseline; beats Original GRU at GCC/SWIM 32/64","LFU":"retains long-term popularity but does not beat Original GRU in these frozen tests"}}
    (out/"analysis.json").write_text(json.dumps(analysis,indent=2)+"\n")

    lines=["# Comprehensive Algorithm Analysis","","## Scientific scope","",
           "All numbers are frozen measurements on the same final 150,000 references of GCC and SWIM for each frame count. OPT is shown separately as an offline oracle because it uses future references. No model was trained and no policy was changed for this analysis.","",
           "## Complete page-fault comparison","","| Dataset | Frames | FIFO | LRU | LFU | OPT (oracle) | Original GRU | GRU-V2 | GRU-LRU Hybrid | Best causal |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for dataset in ("GCC","SWIM"):
        for frames in (4,8,16,32,64):
            v={a:int(index[(dataset,frames,a)]["page_faults"]) for a in ALL};b=next(x for x in best if x["dataset"]==dataset and x["frames"]==frames)
            lines.append(f"| {dataset} | {frames} | {v['FIFO']:,} | {v['LRU']:,} | {v['LFU']:,} | {v['OPT']:,} | {v['Original GRU']:,} | {v['GRU-V2']:,} | {v['GRU-LRU Hybrid']:,} | {b['best_causal']} |")
    lines += ["","## Aggregate comparison","","| Policy | Aggregate faults | Gap to OPT | Gap percentage |","|---|---:|---:|---:|"]
    for a in sorted(aggregates,key=lambda x:x["aggregate_faults"]):lines.append(f"| {a['algorithm']} | {a['aggregate_faults']:,} | {a['gap_to_opt']:,} | {a['gap_to_opt_percent']:.2f}% |")
    lines += ["","## Findings","",
              "- Original GRU beats FIFO in **9/10**, LRU in **6/10**, and LFU in **10/10** configurations.",
              "- LRU beats Original GRU at GCC-32, GCC-64, SWIM-32, and SWIM-64. FIFO also narrowly beats Original GRU at SWIM-64. LFU never beats Original GRU.",
              "- At 4/8/16 frames, learned reuse information is generally strongest. Original GRU beats all three traditional policies in all six workload/frame cases.",
              "- At 32/64 frames, LRU becomes more competitive as GRU ranking ambiguity grows. The confidence-gated hybrid records the fewest causal faults in all four large-frame cases.",
              "- GCC responds consistently to the hybrid, which wins all five GCC cases. SWIM is more workload-sensitive: GRU-V2 wins SWIM-4, Original GRU wins SWIM-8, and the hybrid wins SWIM-16/32/64.",
              "- GRU-V2 wins only SWIM-4 among all best-causal comparisons and was already rejected because its ranking gains did not generalize.",
              "- The hybrid has the lowest aggregate causal faults, but it remains rejected under its pre-registered experiment criteria because SWIM-4/8 regressions exceeded the permitted guardrail.","",
              "## Common eviction mistakes","",
              "Original-GRU diagnostics show short-range reuse being overestimated: pages predicted far away sometimes return within a few accesses. Candidate ambiguity rises with larger resident sets. V2 improves some rankings but transfers poorly to SWIM. The hybrid reduces many low-confidence errors by falling back to LRU, yet can still abandon useful GRU decisions on SWIM-4/8.","",
              "## Complementary traditional strengths","",
              "- **FIFO:** very low complexity and stable insertion-order behavior; useful as an educational baseline, though rarely competitive here.",
              "- **LRU:** robust causal recency signal and the strongest traditional policy overall. It complements low-confidence GRU scores at larger frame counts.",
              "- **LFU:** models long-term popularity, but cumulative frequency adapts slowly and performs worst in aggregate on these traces.","",
              "## Presentation recommendations","",
              "1. Present OPT as an unattainable oracle reference, never as an online competitor.",
              "2. Present Original GRU as the accepted learned model because it is frozen, causal, and consistently validated.",
              "3. Show V2 and the hybrid as controlled rejected experiments: they provide scientific evidence without replacing the accepted model.",
              "4. Emphasize workload and frame-count dependence rather than claiming one universal winner.",
              "5. Use the ten-row table to explain that strong aggregate performance is insufficient when pre-registered guardrails fail."]
    final="\n".join(lines)+"\n";(out/"REPORT.md").write_text(final);(root/"reports/comprehensive_algorithm_analysis.md").write_text(final)
    print(json.dumps({"status":"PASS","rows":len(source),"best_rows":len(best),"output":str(out)},indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[2]);a=p.parse_args();main(a.root)

