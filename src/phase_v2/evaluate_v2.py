import csv,json,math,time,hashlib
from pathlib import Path
from collections import OrderedDict
import numpy as np
import torch
from src.policies import compare
from src.phase2.data import load_processed,boundaries
from src.phase2.features import History,HORIZON
from src.phase2.model import load_model
from src.phase2.policy import simulate_online,warmup
from .model_v2 import load_v2

FRAMES=(4,8,16,32,64)

def next_distances(pages,index,residents):
    pending=set(residents);out={};
    for j in range(index+1,len(pages)):
        p=pages[j]
        if p in pending:out[p]=j-index;pending.remove(p)
        if not pending:break
    for p in pending:out[p]=len(pages)-index
    return out

@torch.inference_mode()
def agreement(model,pages,ops,frames):
    h=History();resident=OrderedDict();matches=decisions=0;absolute_errors=[];lat=[]
    for i,(page,op) in enumerate(zip(pages,ops)):
        page=int(page);h.observe(page,str(op))
        if page in resident:continue
        if len(resident)<frames:resident[page]=None;continue
        candidates=list(resident);ids,seq=h.sequence_inputs();ci,cf=h.candidate_inputs(candidates,[True]*len(candidates));t=time.perf_counter_ns()
        state=model.encode(torch.from_numpy(ids)[None,:],torch.from_numpy(seq)[None,:]).expand(len(candidates),-1);pred=model.score(state,torch.from_numpy(ci),torch.from_numpy(cf)).clamp(0,math.log1p(HORIZON)).expm1().tolist();lat.append((time.perf_counter_ns()-t)/1000)
        victim=candidates[int(np.argmax(pred))]
        actual=next_distances(pages,i,candidates);opt=max(candidates,key=lambda p:actual[p]);matches+=int(victim==opt);decisions+=1
        absolute_errors.extend(abs(pred[k]-actual[p]) for k,p in enumerate(candidates));del resident[victim];resident[page]=None
    return {'replacement_decisions':decisions,'victim_matches_opt':matches,'victim_agreement_rate':matches/decisions if decisions else 0,'mean_prediction_error':float(np.mean(absolute_errors)),'median_prediction_error':float(np.median(absolute_errors)),'inference_mean_us':float(np.mean(lat)),'inference_p95_us':float(np.percentile(lat,95))}

def evaluate(root):
    root=Path(root);out=root/'results_v2';v2=load_v2(root/'models/gru_reuse_v2.pt');original=load_model(root/'models/gru_reuse.pt');warmup(v2);torch.set_num_threads(1)
    original_rows=list(csv.DictReader((root/'results/phase2/ai_comparison.csv').open()));orig_ag={(r['dataset'],int(r['frame_count'])):r for r in csv.DictReader((root/'diagnostics/results/diagnostic_summary.csv').open())}
    comparison=[];policy=[];agreement_rows=[]
    for name in ('gcc','swim'):
        full,ops=load_processed(root/f'dataset/processed/{name}_pages.csv');a,b=boundaries(len(full))[-1];pages=full[a:b].tolist();operations=ops[a:b].tolist();base=compare(pages,FRAMES)
        for frames in FRAMES:
            print(f'Frozen test evaluation {name.upper()} {frames} frames',flush=True);metrics=simulate_online(iter(pages),iter(operations),frames,v2);diag=agreement(v2,pages,operations,frames)
            refs={r['algorithm']:r for r in base if r['frames']==frames};orig=next(r for r in original_rows if r['trace']==name.upper() and int(r['frames'])==frames and r['algorithm']=='GRU-AI');of=int(orig['page_faults']);vf=metrics['page_faults']
            policy.extend([{'dataset':name.upper(),'frames':frames,'algorithm':r['algorithm'],**{k:r[k] for k in ('total_memory_accesses','page_hits','page_faults','hit_rate','page_fault_rate')}} for r in refs.values()]);policy.append({'dataset':name.upper(),'frames':frames,'algorithm':'Original GRU','total_memory_accesses':int(orig['total_memory_accesses']),'page_hits':int(orig['page_hits']),'page_faults':of,'hit_rate':float(orig['hit_rate']),'page_fault_rate':float(orig['page_fault_rate'])});policy.append({'dataset':name.upper(),'frames':frames,'algorithm':'GRU-V2',**{k:metrics[k] for k in ('total_memory_accesses','page_hits','page_faults','hit_rate','page_fault_rate')}})
            row={'dataset':name.upper(),'frames':frames,'original_faults':of,'v2_faults':vf,'absolute_difference_v2_minus_original':vf-of,'percentage_difference':100*(vf-of)/of,'winner':'GRU-V2' if vf<of else ('Original GRU' if vf>of else 'Tie'),'v2_hits':metrics['page_hits'],'v2_hit_rate':metrics['hit_rate'],'v2_page_fault_rate':metrics['page_fault_rate']}
            for p in ('FIFO','LRU','LFU'):row[f'v2_improvement_vs_{p.lower()}_percent']=100*(refs[p]['page_faults']-vf)/refs[p]['page_faults']
            row['v2_gap_to_opt_faults']=vf-refs['OPT']['page_faults'];row['v2_inference_mean_us']=metrics['inference_mean_us'];row['original_inference_mean_us']=float(orig['inference_mean_us']);comparison.append(row)
            old=orig_ag[(name.upper(),frames)];agreement_rows.append({'dataset':name.upper(),'frames':frames,'original_victim_agreement_rate':float(old['victim_agreement_rate']),'v2_victim_agreement_rate':diag['victim_agreement_rate'],'agreement_change_percentage_points':100*(diag['victim_agreement_rate']-float(old['victim_agreement_rate'])),'v2_replacement_decisions':diag['replacement_decisions'],'v2_mean_prediction_error':diag['mean_prediction_error'],'v2_median_prediction_error':diag['median_prediction_error'],'v2_inference_mean_us':diag['inference_mean_us'],'v2_inference_p95_us':diag['inference_p95_us']})
    for path,rows in [('policy_comparison_v2.csv',policy),('v2_vs_original.csv',comparison),('victim_agreement_v2.csv',agreement_rows)]:
        with (out/path).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    return comparison,agreement_rows
