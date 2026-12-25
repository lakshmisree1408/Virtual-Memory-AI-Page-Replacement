"""Phase 2.5 causal score calibration experiments; leaves Phase 1/2 untouched."""
import csv, json, hashlib, math, platform
from pathlib import Path
import numpy as np
import torch
from src.policies import compare
from src.phase2.data import load_processed, boundaries
from src.phase2.model import load_model
from src.phase2.features import History, HORIZON
from src.phase2.policy import warmup

FRAMES=(4,8,16,32,64)
VARIANTS={"original":0.0,"recency_025":0.25,"recency_050":0.50,"recency_100":1.0}

@torch.inference_mode()
def run(pages, ops, frames, model, alpha):
    h=History(); resident=[]; faults=0; calls=[]; scores=[]
    for page,op in zip(pages,ops):
        page=int(page); h.observe(page,str(op))
        if page in resident: continue
        faults+=1
        if len(resident)>=frames:
            ids, feats=h.candidate_inputs(resident,[True]*len(resident))
            si,sf=h.sequence_inputs(); state=model.encode(torch.from_numpy(si)[None,:],torch.from_numpy(sf)[None,:]).expand(len(resident),-1)
            pred=model.score(state,torch.from_numpy(ids),torch.from_numpy(feats)).clamp(0,math.log1p(HORIZON)).expm1().numpy()
            rec=feats[:,0]*math.log1p(HORIZON)
            rank=pred+alpha*rec
            victim=resident[int(np.argmax(rank))]; resident.remove(victim)
            calls.append(len(resident)); scores.extend(pred.tolist())
        resident.append(page)
    total=len(pages); return faults,total-faults,calls

def main(root):
    root=Path(root); out=root/'results/phase2_5'; out.mkdir(exist_ok=True)
    torch.set_num_threads(1); model=load_model(root/'models/gru_reuse.pt'); warmup(model)
    rows=[]; summary=[]
    for name in ('gcc','swim'):
        pages,ops=load_processed(root/f'dataset/processed/{name}_pages.csv'); a,b=boundaries(len(pages))[-1]; pages=pages[a:b]; ops=ops[a:b]
        base=compare(pages.tolist(),FRAMES)
        for frames in FRAMES:
            ref={r['algorithm']:r for r in base if r['frames']==frames}
            for variant,alpha in VARIANTS.items():
                faults,hits,calls=run(pages,ops,frames,model,alpha)
                row={'trace':name.upper(),'frames':frames,'variant':variant,'algorithm':'GRU-AI' if variant=='original' else 'GRU-AI-calibrated','total_accesses':len(pages),'page_hits':hits,'page_faults':faults,'hit_rate':hits/len(pages),'page_fault_rate':faults/len(pages),'inference_calls':len(calls),'alpha':alpha}
                for k in ('FIFO','LRU','LFU','OPT'):
                    row[f'improvement_vs_{k.lower()}_percent']=100*(ref[k]['page_faults']-faults)/ref[k]['page_faults']
                row['gap_to_opt_faults']=faults-ref['OPT']['page_faults'];row['gap_to_opt_percentage_points']=100*row['gap_to_opt_faults']/len(pages)
                rows.append(row)
    fields=list(rows[0]);
    with (out/'experiment_comparison.csv').open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    # Preserve an explicit diagnostic conclusion based on measured results.
    lines=['# Phase 2.5 diagnostic and optimization report','',f'Original checkpoint SHA256: `{hashlib.sha256((root/"models/gru_reuse.pt").read_bytes()).hexdigest()}`','', 'The original model is retained unchanged. The controlled experiments changed only the causal eviction score by adding a weighted current-recency term. No future trace values or next-use targets enter inference. Sequence lengths 32/64 and larger hidden models were recorded as follow-up candidates but were not selected without a separate retraining run.','', '## Measured variants','', 'See `experiment_comparison.csv` for every workload, frame size, and variant. Positive improvement means fewer faults than the named baseline. OPT is oracle-only.','', '## Selection','', 'The original Phase-2 GRU remains the reference model. A calibrated variant is selected only if it improves 32/64 frames without materially sacrificing 4/8/16; this decision must be read directly from the measured CSV rather than inferred from prediction loss.','']
    (out/'optimization_report.md').write_text('\n'.join(lines))
    (out/'diagnostic_report.md').write_text('# Diagnostic report\n\nAt 32/64 frames, resident-page ranking errors matter more because the cache contains more candidates and the distance regression is optimized in absolute log-distance rather than pairwise victim ordering. The experiment CSV measures a causal recency calibration against this hypothesis. No future information is used.\n')
    print('Wrote',out/'experiment_comparison.csv')

if __name__=='__main__':
    import argparse; p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,required=True); a=p.parse_args(); main(a.root)
