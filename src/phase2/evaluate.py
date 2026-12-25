"""Offline evaluation. Baselines are imported unchanged from Phase 1."""
import csv,json,hashlib,platform
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from src.policies import compare
from .data import load_processed,boundaries
from .model import load_model
from .policy import simulate_online,warmup

FRAMES=(4,8,16,32,64)


def evaluate(root):
    root=Path(root);out=root/'results/phase2'
    torch.set_num_threads(1);model=load_model(root/'models/gru_reuse.pt');warmup(model)
    results=[];summary=[]
    for name in ('gcc','swim'):
        pages,ops=load_processed(root/f'dataset/processed/{name}_pages.csv')
        start,end=boundaries(len(pages))[-1];pages=pages[start:end];ops=ops[start:end]
        # Future-aware OPT stays in this separate offline baseline path.
        baseline_rows=compare(pages.tolist(),FRAMES)
        for frames in FRAMES:
            print(f'Evaluating {name.upper()} test partition, {frames} frames...',flush=True)
            begin=perf_counter();ai=simulate_online(iter(pages),iter(ops),frames,model)
            elapsed=perf_counter()-begin
            group=[r for r in baseline_rows if r['frames']==frames]
            values={r['algorithm']:r['page_faults'] for r in group}
            if ai['page_faults']<values['OPT']:raise AssertionError('GRU-AI below OPT; evaluation invalid')
            for row in group+[ai]:
                results.append({'trace':name.upper(),'evaluation_split':'test','first_source_step':start+1,
                                'last_source_step':end,'page_size_bytes':4096,**row})
            entry={'trace':name.upper(),'frames':frames,'total_accesses':len(pages),
                   'gru_ai_faults':ai['page_faults'],'gru_ai_hits':ai['page_hits'],
                   'gru_ai_hit_rate':ai['hit_rate'],'gru_ai_page_fault_rate':ai['page_fault_rate']}
            for policy in ('FIFO','LRU','LFU'):
                base=values[policy];entry[f'faults_saved_vs_{policy.lower()}']=base-ai['page_faults']
                entry[f'improvement_vs_{policy.lower()}_percent']=100*(base-ai['page_faults'])/base if base else None
            gap=ai['page_faults']-values['OPT']
            entry.update(gap_to_opt_faults=gap,gap_to_opt_percent=100*gap/values['OPT'] if values['OPT'] else None,
                         gap_to_opt_percentage_points=100*gap/len(pages),
                         **{k:v for k,v in ai.items() if k.startswith(('inference_','forward_','eviction_','mean_scoring_'))},
                         simulation_wall_seconds=elapsed)
            summary.append(entry)
    fields=list(dict.fromkeys(k for row in results for k in row))
    with (out/'ai_comparison.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(results)
    with (out/'ai_improvement_latency.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)
    metadata={'scope':'Final 150000 references of each workload; cold history and cache',
              'source_steps':'850001 through 1000000 inclusive','platform':platform.platform(),
              'processor':platform.machine(),'torch_threads':torch.get_num_threads(),
              'latency_definition':'CPU microseconds per full-cache-miss eviction batch: feature construction, forward pass, distance conversion, argmax; excludes per-access history updates. Ten dummy forward warmups excluded.',
              'forward_definition':'CPU model encode/score, exponentiation, and conversion to Python values; no CUDA/MPS',
              'timing_note':'Single local run; system load affects latency. Per-candidate figure amortizes each batch, not a separate prediction call.',
              'checkpoint_sha256':hashlib.sha256((root/'models/gru_reuse.pt').read_bytes()).hexdigest()}
    (out/'evaluation_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    return results,summary
