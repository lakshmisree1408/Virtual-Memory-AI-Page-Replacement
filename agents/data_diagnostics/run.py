#!/usr/bin/env python3
"""Read-only integrity and Original-GRU diagnostic workflow."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import statistics
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rows(path: Path):
    with path.open(newline="") as handle:
        yield from csv.DictReader(handle)


def expected_source_hashes(root: Path) -> tuple[dict[str, str], dict[str, str]]:
    source = json.loads((root / "dataset/source_files.json").read_text())
    found: dict[str, str] = {}
    if isinstance(source, list):
        for item in source:
            name = Path(item["name"]).stem.lower()
            if name in {"gcc", "swim"}:
                found[name] = item["sha256"]
    elif isinstance(source, dict):
        for name in ("gcc", "swim"):
            item = source.get(name) or source.get(name.upper())
            if isinstance(item, dict):
                value = item.get("sha256") or item.get("source_sha256")
                if value:
                    found[name] = value
    preprocessing = json.loads((root / "results/preprocessing_manifest.json").read_text())
    for item in preprocessing["traces"]:
        name = item["trace"].lower()
        if name in found and found[name] != item["source_sha256"]:
            raise ValueError(f"Conflicting authoritative source hashes for {name}")
        found[name] = item["source_sha256"]
    manifest = json.loads((root / "dataset/phase2/manifest.json").read_text())
    phase2_references: dict[str, str] = {}
    for name in ("gcc", "swim"):
        item = manifest["traces"].get(name.upper()) or manifest["traces"].get(name)
        phase2_references[name] = item["source_sha256"]
    return found, phase2_references


def validate_processed(path: Path, smoke: bool) -> dict:
    required = {"step", "address", "page_number", "operation"}
    checked = reads = writes = 0
    first_step = last_step = None
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        missing = sorted(required - set(reader.fieldnames or []))
        if missing:
            raise ValueError(f"{path}: missing columns {missing}")
        for row in reader:
            step = int(row["step"])
            address = int(row["address"], 16) if row["address"].lower().startswith("0x") else int(row["address"])
            if int(row["page_number"]) != address // 4096:
                raise ValueError(f"{path}: invalid page conversion at step {step}")
            op = row["operation"].upper()
            if op not in {"R", "W"}:
                raise ValueError(f"{path}: invalid operation {op!r} at step {step}")
            reads += op == "R"; writes += op == "W"; checked += 1
            first_step = step if first_step is None else first_step; last_step = step
            if smoke and checked >= 5000:
                break
    return {"rows_checked": checked, "first_step": first_step, "last_step": last_step,
            "reads_checked": reads, "writes_checked": writes, "mode": "sample" if smoke else "full"}


def five_examples(root: Path) -> list[dict]:
    source = root / "diagnostics/results/worst_cases.csv"
    if not source.exists():
        return []
    selected: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for row in rows(source):
        key = (row["dataset"], row["frame_count"])
        if key in seen:
            continue
        predicted = json.loads(row["gru_predicted_next_use_distance"])
        actual = json.loads(row["actual_next_use_distance"])
        selected.append({
            "dataset": row["dataset"], "frames": int(row["frame_count"]),
            "step": int(row["access_step"]), "requested": int(row["requested_page"]),
            "gru_victim": int(row["gru_selected_victim"]), "opt_victim": int(row["opt_selected_victim"]),
            "gru_score": float(predicted[str(row["gru_selected_victim"])]),
            "gru_actual_reuse": int(actual[str(row["gru_selected_victim"])]),
            "opt_actual_reuse": int(actual[str(row["opt_selected_victim"])]),
            "category": row["error_category"],
        })
        seen.add(key)
        if len(selected) == 5:
            break
    return selected


def validate_v2(root: Path, out: Path) -> dict:
    config = json.loads((root / "results_v2/experiment_config_v2.json").read_text())
    actual_hash = sha256(root / "models/gru_reuse_v2.pt")
    rows_v2 = list(rows(root / "results_v2/victim_agreement_v2.csv"))
    findings = []
    for row in rows_v2:
        change = float(row["agreement_change_percentage_points"])
        findings.append({"dataset": row["dataset"], "frames": int(row["frames"]),
                         "original_agreement": float(row["original_victim_agreement_rate"]),
                         "v2_agreement": float(row["v2_victim_agreement_rate"]), "change_pp": change})
    lines = ["# GRU-V2 ranking diagnostic validation", "",
             f"Checkpoint: `{actual_hash}` ({'verified' if actual_hash == config['gru_v2_sha256'] else 'MISMATCH'}).", "",
             "V2 preserves the Original-GRU architecture and causal feature pipeline. Its controlled change is the pairwise ranking term in training.", "",
             "| Dataset | Frames | Original agreement | V2 agreement | Change (pp) |", "|---|---:|---:|---:|---:|"]
    for item in findings:
        lines.append(f"| {item['dataset']} | {item['frames']} | {item['original_agreement']:.2%} | {item['v2_agreement']:.2%} | {item['change_pp']:+.2f} |")
    weaker = [f"{x['dataset']}-{x['frames']}" for x in findings if x["change_pp"] < 0]
    lines += ["", "Ranking agreement weakened in: **" + ", ".join(weaker) + "**.", "",
              "This post-decision comparison uses OPT only as an offline oracle; neither GRU receives future references during inference."]
    (out / "v2_diagnostics.md").write_text("\n".join(lines) + "\n")
    return {"sha256": actual_hash, "expected_sha256": config["gru_v2_sha256"],
            "hash_matches": actual_hash == config["gru_v2_sha256"], "ranking_rows": len(findings),
            "weaker_agreement_configurations": weaker}


def prepare_hybrid(root: Path, integrity: dict) -> dict:
    out = root / "reports/data_diagnostics/hybrid_preparation"; out.mkdir(parents=True, exist_ok=True)
    benchmark = list(rows(root / "results/phase2/ai_comparison.csv"))
    comparison=[]
    for dataset in ("GCC","SWIM"):
        for frames in (4,8,16,32,64):
            group={r["algorithm"]:r for r in benchmark if r["trace"]==dataset and int(r["frames"])==frames}
            gru=int(group["GRU-AI"]["page_faults"]);lru=int(group["LRU"]["page_faults"])
            comparison.append({"dataset":dataset,"frames":frames,"gru_faults":gru,"lru_faults":lru,
                               "gru_minus_lru":gru-lru,"winner":"GRU-AI" if gru<lru else ("LRU" if lru<gru else "Tie")})
    with (out/"gru_vs_lru.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(comparison[0]));w.writeheader();w.writerows(comparison)

    aggregates={}
    for row in rows(root/"diagnostics/results/error_categories.csv"):
        key=(row["dataset"],int(row["frame_count"]));item=aggregates.setdefault(key,{"margins":[],"ambiguous":0,"total":0})
        item["margins"].append(float(row["prediction_margin"]));item["ambiguous"]+=row["category"]=="close/ambiguous prediction";item["total"]+=1
    ambiguity=[]
    for key,item in sorted(aggregates.items()):
        ambiguity.append({"dataset":key[0],"frames":key[1],"decisions":item["total"],
                          "median_prediction_margin":statistics.median(item["margins"]),
                          "ambiguous_fraction":item["ambiguous"]/item["total"]})
    with (out/"ranking_ambiguity.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(ambiguity[0]));w.writeheader();w.writerows(ambiguity)

    from src.phase2.data import load_processed, boundaries
    test_pages={}
    for dataset in ("GCC","SWIM"):
        full,_=load_processed(root/f"dataset/processed/{dataset.lower()}_pages.csv");a,b=boundaries(len(full))[-1]
        test_pages[dataset]=(a,[int(x) for x in full[a:b]])
    candidates=[]
    for row in rows(root/"diagnostics/results/worst_cases.csv"):
        actual=json.loads(row["actual_next_use_distance"]);pred=json.loads(row["gru_predicted_next_use_distance"])
        residents=[str(x) for x in json.loads(row["resident_pages_before_replacement"])]
        start,pages=test_pages[row["dataset"]];index=int(row["access_step"])-1-start
        last={p:-1 for p in residents}
        pending=set(residents)
        for j in range(index-1,-1,-1):
            page=str(pages[j])
            if page in pending:last[page]=j;pending.remove(page)
            if not pending:break
        lru=min(residents,key=lambda p:last[p]);gru=str(row["gru_selected_victim"]);opt=str(row["opt_selected_victim"])
        if lru!=gru and actual[lru]>actual[gru]:
            candidates.append({"dataset":row["dataset"],"frames":int(row["frame_count"]),"step":int(row["access_step"]),
                "requested":int(row["requested_page"]),"gru_victim":int(gru),"lru_victim":int(lru),"opt_victim":int(opt),
                "gru_prediction":float(pred[gru]),"gru_actual_reuse":int(actual[gru]),"lru_actual_reuse":int(actual[lru]),
                "opt_actual_reuse":int(actual[opt]),"category":row["error_category"]})
    chosen=[];seen=set()
    for item in candidates:
        key=(item["dataset"],item["frames"])
        if key not in seen:chosen.append(item);seen.add(key)
        if len(chosen)==5:break
    (out/"five_eviction_examples.json").write_text(json.dumps(chosen,indent=2)+"\n")
    lines=["# GRU/LRU hybrid preparation — data diagnostics","", "## Frozen GRU versus LRU", "",
           "| Dataset | Frames | GRU faults | LRU faults | GRU − LRU | Winner |","|---|---:|---:|---:|---:|---|"]
    for x in comparison:lines.append(f"| {x['dataset']} | {x['frames']} | {x['gru_faults']} | {x['lru_faults']} | {x['gru_minus_lru']:+d} | {x['winner']} |")
    losses=[f"{x['dataset']}-{x['frames']}" for x in comparison if x["winner"]=="LRU"]
    lines += ["",f"GRU loses to LRU in: **{', '.join(losses)}**.","","## Ranking ambiguity evidence","",
              "Margins and ambiguity below describe archived Original-GRU decisions. They are diagnostic evidence, not a hybrid threshold.","",
              "| Dataset | Frames | Decisions | Median score margin | Ambiguous fraction |","|---|---:|---:|---:|---:|"]
    for x in ambiguity:lines.append(f"| {x['dataset']} | {x['frames']} | {x['decisions']} | {x['median_prediction_margin']:.3f} | {x['ambiguous_fraction']:.2%} |")
    lines += ["","## Causal feature candidates","",
              "- Normalized LRU recency rank among current residents.","- GRU top-two score margin as a confidence signal.",
              "- Agreement or disagreement between the GRU victim and LRU victim.","- Candidate cumulative and recent-window frequency already available from history.",
              "- Previous completed reuse interval and current resident-set pressure.","",
              "All candidates are available at decision time. Actual next use and OPT decisions are excluded from hybrid inference.","",
              "## Interpretation","","A hybrid is supported as a controlled research question because LRU wins the four frozen 32/64 configurations while GRU wins every 4/8/16 configuration. These frozen outcomes must not define a frame-count switch. Any gate or threshold must be selected exclusively on validation decisions."]
    (out/"REPORT.md").write_text("\n".join(lines)+"\n")
    ex=["# Five recency-related eviction examples","","Each example was selected from archived post-decision diagnostics where LRU's causal recency choice had a farther actual reuse than the GRU choice. Actual reuse and OPT are shown only for offline explanation.",""]
    for i,x in enumerate(chosen,1):
        ex += [f"## Example {i}: {x['dataset']} at {x['frames']} frames","",
               f"At source step **{x['step']}**, page **{x['requested']}** caused a replacement. GRU evicted **{x['gru_victim']}** (predicted distance {x['gru_prediction']:.2f}, actual reuse {x['gru_actual_reuse']}). LRU would evict **{x['lru_victim']}** (actual reuse {x['lru_actual_reuse']}). OPT chose **{x['opt_victim']}** (actual reuse {x['opt_actual_reuse']}). This is evidence that the GRU overestimated a nearer-use page; it is not an online use of future data.",""]
    (out/"five_eviction_examples.md").write_text("\n".join(ex)+"\n")
    return {"status":"PREPARED","output":str(out),"gru_loses_to_lru":losses,"examples":len(chosen),"rows":len(comparison)}


def validate_hybrid(root: Path, out: Path) -> dict:
    result=root/"results_hybrid/controlled_confidence_gate_2026-10-12"
    comparison=list(rows(result/"comparison.csv"));metrics=list(rows(result/"hybrid_metrics.csv"))
    lines=["# Hybrid post-evaluation diagnostics","",
           "The hybrid uses only Original-GRU scores and causal recency. This report reads frozen results after policy decisions; it does not alter inference.","",
           "| Dataset | Frames | Fault change vs GRU | LRU fallbacks | Mean latency (µs) |","|---|---:|---:|---:|---:|"]
    for c,m in zip(comparison,metrics):
        lines.append(f"| {c['dataset']} | {c['frames']} | {int(c['difference_hybrid_minus_original']):+d} | {float(m['lru_fallback_rate']):.2%} | {float(m['inference_mean_us']):.2f} |")
    improved=sum(int(r["hybrid_faults"])<int(r["original_gru_faults"]) for r in comparison)
    degraded=sum(int(r["hybrid_faults"])>int(r["original_gru_faults"]) for r in comparison)
    lines += ["",f"Improved configurations: **{improved}**. Degraded configurations: **{degraded}**.","",
              "Fallback usage rises with resident-set size, consistent with more low-confidence GRU rankings. The two regressions are SWIM-4 and SWIM-8; both must remain visible in the adoption decision."]
    (out/"REPORT.md").write_text("\n".join(lines)+"\n")
    return {"status":"PASS" if len(comparison)==10 and len(metrics)==10 else "FAIL","rows":len(comparison),"improved":improved,"degraded":degraded}


def run(root: Path, smoke: bool, include_v2: bool, hybrid: bool, hybrid_eval: bool) -> int:
    root = root.resolve()
    sys.path.insert(0, str(root / "agents"))
    from workflow_context import consume_workflow_context
    workflow_context = consume_workflow_context(root)
    subdir="hybrid_evaluation" if hybrid_eval else ("hybrid_preparation" if hybrid else "")
    out = root / "reports/data_diagnostics" / subdir
    out.mkdir(parents=True, exist_ok=True)
    expected, phase2_references = expected_source_hashes(root)
    integrity: dict[str, object] = {"mode": "smoke" if smoke else "full", "page_size_bytes": 4096,
                                    "workflow_context": workflow_context, "traces": {}}
    for name in ("gcc", "swim"):
        source = root / f"dataset/{name}.trace"
        actual = sha256(source)
        processed = validate_processed(root / f"dataset/processed/{name}_pages.csv", smoke)
        integrity["traces"][name.upper()] = {"path": str(source.relative_to(root)), "sha256": actual,
            "expected_sha256": expected[name], "hash_matches": actual == expected[name], "processed_validation": processed}
    integrity["metadata_warnings"] = []
    for name in ("gcc", "swim"):
        if phase2_references[name] != expected[name]:
            integrity["metadata_warnings"].append(
                f"dataset/phase2/manifest.json source_sha256 for {name.upper()} differs from the "
                "authoritative trace hash and equals the processed CSV identity; source trace remains verified"
            )

    integrity_text = (root / "baseline_snapshot/model_integrity.txt").read_text()
    match = re.search(r"\b[0-9a-f]{64}\b", integrity_text)
    expected_model = match.group(0) if match else ""
    actual_model = sha256(root / "models/gru_reuse.pt")
    sys.path.insert(0, str(root))
    from src.phase2.model import load_model
    model = load_model(root / "models/gru_reuse.pt")
    parameter_count = sum(p.numel() for p in model.parameters())
    integrity["original_gru"] = {"sha256": actual_model, "expected_sha256": expected_model,
        "hash_matches": actual_model == expected_model, "loads": True, "parameter_count": parameter_count}
    integrity["causality"] = {"inference_inputs": "historical features only",
        "next_use_distance": "offline target/diagnostic only", "opt": "offline oracle only"}
    if include_v2:
        integrity["v2"] = validate_v2(root, out)
    if hybrid:
        integrity["hybrid_preparation"] = prepare_hybrid(root, integrity)
    if hybrid_eval:
        integrity["hybrid_evaluation"] = validate_hybrid(root,out)
    (out / "integrity.json").write_text(json.dumps(integrity, indent=2) + "\n")

    summary_rows = list(rows(root / "diagnostics/results/diagnostic_summary.csv"))
    lines = ["# Original GRU diagnostic summary", "", f"Mode: **{'smoke' if smoke else 'full validation'}**.", "",
             f"Original GRU SHA-256: `{actual_model}`", "", "The checkpoint loaded successfully with " + f"**{parameter_count:,} parameters**.", "",
             "The table below summarizes archived causal replacement diagnostics. Predictions were made first from history; actual reuse and OPT were calculated afterward only for offline error analysis.", "",
             "| Dataset | Frames | Decisions | Different from OPT | Agreement | GRU faults |", "|---|---:|---:|---:|---:|---:|"]
    for row in summary_rows:
        lines.append(f"| {row['dataset']} | {row['frame_count']} | {row['total_gru_replacement_decisions']} | {row['gru_victim_differs_from_opt']} | {float(row['victim_agreement_rate']):.2%} | {row['original_gru_page_faults']} |")
    lines += ["", "OPT is a theoretical oracle and is not an inference competitor with equal information."]
    (out / "diagnostic_summary.md").write_text("\n".join(lines) + "\n")

    examples = five_examples(root)
    example_lines = ["# Five understandable eviction examples", "", "These are recorded offline diagnostics, not new or fabricated measurements. Future reuse appears only as post-decision explanatory evidence.", ""]
    for index, item in enumerate(examples, 1):
        example_lines += [f"## Example {index}: {item['dataset']}, {item['frames']} frames, source step {item['step']}", "",
            f"The request was page **{item['requested']}**. GRU evicted page **{item['gru_victim']}** with predicted next-use distance **{item['gru_score']:.2f}**. Its actual reuse was **{item['gru_actual_reuse']}** accesses away, while OPT chose page **{item['opt_victim']}**, actually **{item['opt_actual_reuse']}** accesses away. Category: **{item['category']}**.", ""]
    (out / "eviction_examples.md").write_text("\n".join(example_lines) + "\n")
    ok = all(v["hash_matches"] for v in integrity["traces"].values()) and integrity["original_gru"]["hash_matches"]
    if include_v2:
        ok = ok and integrity["v2"]["hash_matches"] and integrity["v2"]["ranking_rows"] == 10
    if hybrid:
        ok = ok and integrity["hybrid_preparation"]["status"] == "PREPARED" and integrity["hybrid_preparation"]["examples"] == 5
    if hybrid_eval:
        ok = ok and integrity["hybrid_evaluation"]["status"] == "PASS"
    print(json.dumps({"workflow": "DATA_DIAGNOSTICS_AGENT", "status": "PASS" if ok else "FAIL", "reports": str(out), "model_sha256": actual_model}, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--validate-v2", action="store_true", help="Validate existing V2 artifacts without training")
    parser.add_argument("--prepare-hybrid", action="store_true", help="Create read-only GRU/LRU hybrid diagnostics")
    parser.add_argument("--validate-hybrid", action="store_true", help="Validate the completed controlled hybrid evaluation")
    args = parser.parse_args()
    if os.environ.get("AGENT_TRACKING_MANAGED") == "1":
        raise SystemExit(run(args.root, args.smoke, args.validate_v2, args.prepare_hybrid, args.validate_hybrid))
    root = args.root.resolve(); sys.path.insert(0, str(root / "agents"))
    from progress_tracker import ProgressTracker, TASKS, critical_checksums
    tracker = ProgressTracker(root); mode = "smoke" if args.smoke else "full"
    variant = "validate-v2" if args.validate_v2 else ("prepare-hybrid" if args.prepare_hybrid else ("validate-hybrid" if args.validate_hybrid else "standard"))
    execution_id, _ = tracker.start_execution("data", TASKS["data"], vars(args), f"{mode}:{variant}", "direct-agent",
                                              checksums={"before": critical_checksums(root)})
    errors=[]; rc=1
    try:
        rc = run(root, args.smoke, args.validate_v2, args.prepare_hybrid, args.validate_hybrid)
    except Exception as exc:
        errors=[f"{type(exc).__name__}: {exc}"]
    tracker.finalize_execution(execution_id, "PASS" if rc == 0 and not errors else "FAIL",
        actions=["Trace integrity", "Processed-data validation", "Original GRU validation"],
        outputs=["reports/data_diagnostics/integrity.json", "reports/data_diagnostics/diagnostic_summary.md", "reports/data_diagnostics/eviction_examples.md"],
        validation_metrics={"errors_count": len(errors)}, errors=errors,
        evidence_links=["reports/data_diagnostics/integrity.json"], checksums={"after": critical_checksums(root)})
    raise SystemExit(rc)

