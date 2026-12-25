#!/usr/bin/env python3
"""Read-only baseline test and evaluation workflow."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path


FRAMES = (4, 8, 16, 32, 64)
ALGORITHMS = ("FIFO", "LRU", "LFU", "OPT", "GRU-AI")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def run_tests(root: Path, out: Path, smoke: bool) -> dict:
    if smoke:
        (out / "tests.log").write_text("Smoke mode: full regression suite not spawned.\n")
        return {"executed": False, "status": "SKIPPED_IN_SMOKE_MODE"}
    env = os.environ.copy(); env["PYTHONPYCACHEPREFIX"] = "/tmp/virtual_page_replacement_pycache"
    process = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "src", "-p", "test*.py", "-v"],
                             cwd=root, env=env, text=True, capture_output=True)
    log = process.stdout + process.stderr
    (out / "tests.log").write_text(log)
    match = re.search(r"Ran (\d+) tests", log)
    return {"executed": True, "status": "PASS" if process.returncode == 0 else "FAIL",
            "returncode": process.returncode, "tests_run": int(match.group(1)) if match else None}


def validate_results(root: Path) -> tuple[list[dict], list[str]]:
    source = load_rows(root / "results/phase2/ai_comparison.csv")
    issues: list[str] = []; output: list[dict] = []
    index = {(r["trace"], int(r["frames"]), r["algorithm"]): r for r in source}
    if len(index) != len(source): issues.append("Duplicate trace/frame/algorithm rows found")
    for dataset in ("GCC", "SWIM"):
        for frames in FRAMES:
            group = []
            for algorithm in ALGORITHMS:
                row = index.get((dataset, frames, algorithm))
                if row is None:
                    issues.append(f"Missing {dataset}/{frames}/{algorithm}"); continue
                group.append(row)
                total = int(row["total_memory_accesses"]); hits = int(row["page_hits"]); faults = int(row["page_faults"])
                if hits + faults != total: issues.append(f"hits+faults mismatch: {dataset}/{frames}/{algorithm}")
                if abs(float(row["hit_rate"]) - hits / total) > 1e-12: issues.append(f"hit-rate mismatch: {dataset}/{frames}/{algorithm}")
                if abs(float(row["page_fault_rate"]) - faults / total) > 1e-12: issues.append(f"fault-rate mismatch: {dataset}/{frames}/{algorithm}")
            if group:
                scopes={(r["evaluation_split"],r["first_source_step"],r["last_source_step"],r["total_memory_accesses"]) for r in group}
                if len(scopes) != 1: issues.append(f"Unequal test partitions: {dataset}/{frames}")
                faults={r["algorithm"]:int(r["page_faults"]) for r in group}
                if "OPT" in faults and any(faults["OPT"] > value for name,value in faults.items() if name != "OPT"):
                    issues.append(f"OPT is worse than another policy: {dataset}/{frames}")
                if all(name in faults for name in ALGORITHMS):
                    output.append({"dataset":dataset,"frames":frames,**{name:faults[name] for name in ALGORITHMS}})
    return output, issues


def validate_v2(root: Path, out: Path, baseline_rows: list[dict], issues: list[str]) -> dict:
    config=json.loads((root/"results_v2/experiment_config_v2.json").read_text())
    actual=sha256(root/"models/gru_reuse_v2.pt")
    if actual != config["gru_v2_sha256"]: issues.append("GRU-V2 checksum mismatch")
    sys.path.insert(0,str(root)); from src.phase_v2.model_v2 import load_v2
    model=load_v2(root/"models/gru_reuse_v2.pt"); params=sum(p.numel() for p in model.parameters())
    source=load_rows(root/"results_v2/controlled_evaluation_2026-10-10/v2_metrics_and_improvements.csv")
    if len(source)!=10: issues.append(f"Expected 10 V2 result rows, found {len(source)}")
    expected={(r["dataset"],int(r["frames"])):r for r in baseline_rows}
    comparison=[]
    for row in source:
        key=(row["dataset"],int(row["frames"])); base=expected.get(key)
        if base is None: issues.append(f"V2 row has unknown scope {key}");continue
        original=int(row["original_faults"]); v2=int(row["v2_faults"]); difference=v2-original
        if int(base["GRU-AI"])!=original: issues.append(f"Original-GRU mismatch in V2 row {key}")
        if int(row["v2_minus_original_faults"])!=difference: issues.append(f"V2 difference mismatch {key}")
        comparison.append({"dataset":key[0],"frames":key[1],"original_gru_faults":original,"gru_v2_faults":v2,
                           "difference_v2_minus_original":difference,"improvement_percent":100*(original-v2)/original,
                           "winner":"GRU-V2" if v2<original else ("Original GRU" if v2>original else "Tie")})
    with (out/"v2_comparison.csv").open("w",newline="") as handle:
        fields=list(comparison[0]);w=csv.DictWriter(handle,fieldnames=fields);w.writeheader();w.writerows(comparison)
    return {"status":"VALIDATED" if actual==config["gru_v2_sha256"] and len(comparison)==10 else "FAIL",
            "sha256":actual,"expected_sha256":config["gru_v2_sha256"],"loads":True,"parameter_count":params,
            "comparison_rows":len(comparison),"wins":sum(r["winner"]=="GRU-V2" for r in comparison),
            "losses":sum(r["winner"]=="Original GRU" for r in comparison)}


def prepare_hybrid(root: Path, comparison: list[dict], tests: dict, original_hash: str) -> dict:
    out=root/"reports/test_evaluation/hybrid_preparation";out.mkdir(parents=True,exist_ok=True)
    source=load_rows(root/"results/phase2/ai_comparison.csv")
    with (out/"frozen_metrics.csv").open("w",newline="") as f:
        fields=["trace","frames","algorithm","total_memory_accesses","page_hits","page_faults","hit_rate","page_fault_rate","inference_mean_us"]
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows({k:r[k] for k in fields} for r in source)
    plan=["# Isolated future hybrid evaluation plan","",
          "## Protected development protocol","",
          "1. Implement any future hybrid in a new module and checkpoint/configuration namespace.",
          "2. Feed it the same one-pass page and operation stream used by Original GRU.",
          "3. Select every gate, weight, or confidence threshold on the chronological validation partition only.",
          "4. Freeze the design and checksum before one evaluation on source steps 850001–1000000.",
          "5. Evaluate FIFO, LRU, LFU, OPT, Original GRU, and the hybrid from cold state on identical sequences.",
          "6. Write results to a new experiment directory; never overwrite baseline or V2 files.","",
          "## Metrics","","Primary: **page faults**.","",
          "Secondary: hits, hit rate, page-fault rate, fault reduction versus Original GRU/LRU/FIFO/LFU, gap to OPT, victim agreement, and inference latency.","",
          "## Integrity rules","","OPT may inspect future references only in offline evaluation. The hybrid may use current resident state, GRU scores, and historical recency/frequency features only. Original policies require no modification; the evaluator can instantiate the hybrid as an additional policy."]
    (out/"evaluation_plan.md").write_text("\n".join(plan)+"\n")
    meta={"status":"PREPARED","tests":tests,"original_gru_sha256":original_hash,"configurations":len(comparison),
          "primary_metric":"page_faults","secondary_metrics":["hits","hit_rate","page_fault_rate","gap_to_opt","inference_latency"],
          "original_policies_modified":False,"frozen_test_use":"one final evaluation after validation-only selection"}
    (out/"integrity.json").write_text(json.dumps(meta,indent=2)+"\n")
    return meta


def validate_hybrid(root: Path, out: Path, issues: list[str]) -> dict:
    result=root/"results_hybrid/controlled_confidence_gate_2026-10-12"
    config=json.loads((result/"frozen_config.json").read_text());metadata=json.loads((result/"evaluation_metadata.json").read_text())
    rows_h=load_rows(result/"comparison.csv")
    if len(rows_h)!=10:issues.append(f"Expected 10 hybrid result rows, found {len(rows_h)}")
    for row in rows_h:
        total=150000;faults=int(row["hybrid_faults"]);hits=int(row["hybrid_hits"])
        if hits+faults!=total:issues.append(f"Hybrid count mismatch {row['dataset']}/{row['frames']}")
        if abs(float(row["hybrid_hit_rate"])-hits/total)>1e-12:issues.append(f"Hybrid hit-rate mismatch {row['dataset']}/{row['frames']}")
        if abs(float(row["hybrid_fault_rate"])-faults/total)>1e-12:issues.append(f"Hybrid fault-rate mismatch {row['dataset']}/{row['frames']}")
    source=(root/"src/phase_hybrid/policy.py").read_text()
    if "src.phase2.targets" in source or "src.policies" in source:issues.append("Hybrid policy imports label/oracle code")
    if config["original_gru_sha256"]!=sha256(root/"models/gru_reuse.pt"):issues.append("Hybrid config Original-GRU checksum mismatch")
    if not metadata["acceptance"]["protected_unchanged"]:issues.append("Protected artifact changed during hybrid evaluation")
    status="PASS" if len(rows_h)==10 and not issues else "FAIL"
    report={"status":status,"rows":len(rows_h),"selected_margin_threshold":config["selected_margin_threshold"],
            "selected_recency_threshold":config["selected_recency_threshold"],"causal_source_check":True,
            "protected_unchanged":metadata["acceptance"]["protected_unchanged"],"acceptance":metadata["acceptance"],"issues":issues}
    (out/"hybrid_integrity.json").write_text(json.dumps(report,indent=2)+"\n");return report


def run(root: Path, smoke: bool, include_v2: bool, hybrid: bool, hybrid_eval: bool) -> int:
    root=root.resolve();sys.path.insert(0,str(root/"agents"));from workflow_context import consume_workflow_context
    workflow_context=consume_workflow_context(root)
    subdir="hybrid_evaluation" if hybrid_eval else ("hybrid_preparation" if hybrid else "");out=root/"reports/test_evaluation"/subdir;out.mkdir(parents=True,exist_ok=True)
    before={p:sha256(root/p) for p in ["models/gru_reuse.pt","dataset/gcc.trace","dataset/swim.trace","results/phase2/ai_comparison.csv"]}
    tests=run_tests(root,out,smoke)
    comparison,issues=validate_results(root)
    expected_text=(root/"baseline_snapshot/model_integrity.txt").read_text(); match=re.search(r"\b[0-9a-f]{64}\b",expected_text)
    expected=match.group(0) if match else ""; actual=before["models/gru_reuse.pt"]
    sys.path.insert(0,str(root)); from src.phase2.model import load_model
    model=load_model(root/"models/gru_reuse.pt"); params=sum(p.numel() for p in model.parameters())
    after={p:sha256(root/p) for p in before}
    if before != after: issues.append("A protected artifact changed during evaluation")
    if actual != expected: issues.append("Original GRU checksum mismatch")
    with (out/"performance_comparison.csv").open("w",newline="") as handle:
        fields=["dataset","frames",*ALGORITHMS]; writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader();writer.writerows(comparison)
    v2 = validate_v2(root,out,comparison,issues) if include_v2 else {"status":"NOT_RUN","reason":"Pass --validate-v2 to validate the existing checkpoint"}
    hybrid_status = prepare_hybrid(root,comparison,tests,actual) if hybrid else {"status":"NOT_RUN"}
    if hybrid_eval: hybrid_status=validate_hybrid(root,out,issues)
    integrity={"mode":"smoke" if smoke else "full","workflow_context":workflow_context,"tests":tests,"original_gru":{"sha256":actual,"expected_sha256":expected,"hash_matches":actual==expected,"loads":True,"parameter_count":params},
               "protected_hashes_before":before,"protected_hashes_after":after,"protected_artifacts_unchanged":before==after,
               "evaluation":{"rows":len(comparison),"datasets":["GCC","SWIM"],"frames":list(FRAMES),"algorithms":list(ALGORITHMS),"issues":issues,
               "partition_requirement":"identical evaluation_split, first_source_step, last_source_step, and total accesses per configuration"},
               "v2":v2}
    integrity["hybrid_preparation"] = hybrid_status
    (out/"integrity.json").write_text(json.dumps(integrity,indent=2)+"\n")
    lines=["# Test and evaluation report","",f"Mode: **{'smoke' if smoke else 'full'}**.","",f"Original GRU: `{actual}` ({'verified' if actual==expected else 'MISMATCH'}).","",
           f"Regression tests: **{tests['status']}**"+(f" ({tests.get('tests_run')} tests)" if tests.get('tests_run') is not None else "")+".","",
           f"Validated comparison configurations: **{len(comparison)}/10**.","",f"Consistency issues: **{len(issues)}**.",""]
    lines += [f"- {issue}" for issue in issues] or ["- None"]
    lines += ["","OPT is retained as an offline oracle benchmark. Original GRU and GRU-V2 inference remain historical-only.","",
              f"GRU-V2: **{v2['status']}**" + (f" ({v2['wins']} wins, {v2['losses']} losses versus Original GRU)." if include_v2 else ".")]
    (out/"summary.md").write_text("\n".join(lines)+"\n")
    ok=not issues and tests["status"] in {"PASS","SKIPPED_IN_SMOKE_MODE"}
    print(json.dumps({"workflow":"TEST_EVALUATION_AGENT","status":"PASS" if ok else "FAIL","tests":tests,"comparison_rows":len(comparison),"issues":issues,"reports":str(out),"model_sha256":actual},indent=2))
    return 0 if ok else 1


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[2]);parser.add_argument("--smoke",action="store_true");parser.add_argument("--validate-v2",action="store_true",help="Validate existing V2 artifacts without training");parser.add_argument("--prepare-hybrid",action="store_true",help="Create an isolated future-hybrid evaluation plan");parser.add_argument("--validate-hybrid",action="store_true",help="Validate completed controlled hybrid evaluation")
    args=parser.parse_args()
    if os.environ.get("AGENT_TRACKING_MANAGED") == "1":
        raise SystemExit(run(args.root,args.smoke,args.validate_v2,args.prepare_hybrid,args.validate_hybrid))
    root=args.root.resolve();sys.path.insert(0,str(root/"agents"))
    from progress_tracker import ProgressTracker,TASKS,critical_checksums
    tracker=ProgressTracker(root);mode="smoke" if args.smoke else "full"
    variant="validate-v2" if args.validate_v2 else ("prepare-hybrid" if args.prepare_hybrid else ("validate-hybrid" if args.validate_hybrid else "standard"))
    execution_id,_=tracker.start_execution("test",TASKS["test"],vars(args),f"{mode}:{variant}","direct-agent",checksums={"before":critical_checksums(root)})
    errors=[];rc=1
    try:rc=run(root,args.smoke,args.validate_v2,args.prepare_hybrid,args.validate_hybrid)
    except Exception as exc:errors=[f"{type(exc).__name__}: {exc}"]
    integrity=json.loads((root/"reports/test_evaluation/integrity.json").read_text()) if (root/"reports/test_evaluation/integrity.json").exists() else {}
    tests=integrity.get("tests",{})
    tracker.finalize_execution(execution_id,"PASS" if rc==0 and not errors else "FAIL",
        actions=["Regression tests","Frozen-result validation","Protected-artifact validation"],
        outputs=["reports/test_evaluation/integrity.json","reports/test_evaluation/tests.log","reports/test_evaluation/performance_comparison.csv"],
        tests_passed=tests.get("tests_run") if tests.get("status")=="PASS" else 0,
        tests_failed=0 if tests.get("status")=="PASS" else None,
        validation_metrics={"errors_count":len(errors)+len(integrity.get("issues",[]))},errors=errors+integrity.get("issues",[]),
        evidence_links=["reports/test_evaluation/integrity.json","reports/test_evaluation/tests.log"],checksums={"after":critical_checksums(root)})
    raise SystemExit(rc)

