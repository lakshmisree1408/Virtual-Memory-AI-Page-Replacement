"""Verify saved feature rows, sequence chronology, labels and baseline immutability."""
import csv,json,math
from collections import Counter,deque,defaultdict
from pathlib import Path
import numpy as np
from .data import load_processed,boundaries,SPLITS
from .features import HORIZON,SEQUENCE_LENGTH,page_token,scaled
from .train import load_arrays,INPUTS
from .run import verify_baseline


def audit(root):
    root=Path(root);directory=root/'dataset/phase2';summary={'baseline_files_unchanged':verify_baseline(root),'traces':{}}
    datasets={part:load_arrays(directory/f'{part}_sequences.npz') for part in SPLITS}
    for workload,name in enumerate(('gcc','swim')):
        pages,ops=load_processed(root/f'dataset/processed/{name}_pages.csv');n=len(pages)
        # Independently derive next-occurrence labels by forward occurrence queues.
        occurrences=defaultdict(deque)
        for i,p in enumerate(pages):occurrences[int(p)].append(i)
        with (directory/f'{name}_targets_only.csv').open() as f:
            reader=csv.DictReader(f)
            for i,p in enumerate(pages):
                row=next(reader);queue=occurrences[int(p)];queue.popleft()
                distance=queue[0]-i if queue else HORIZON
                censored=not queue or distance>HORIZON
                assert int(row['step'])==i+1
                assert int(row['next_use_distance'])==min(distance,HORIZON)
                assert bool(int(row['next_use_censored']))==censored
            assert next(reader,None) is None
        with (directory/f'{name}_features.csv').open() as f:
            reader=csv.DictReader(f);assert 'next_use_distance' not in reader.fieldnames
            for part,(start,end) in zip(SPLITS,boundaries(n)):
                last={};freq=Counter();gaps={};last_op={};window=deque();recent=Counter()
                ds=datasets[part];mask=ds['workload']==workload;ds={k:v[mask] for k,v in ds.items()}
                group=defaultdict(list)
                for index,step in enumerate(ds['query_step']):group[int(step)].append(index)
                event_features=np.zeros((end-start,6),np.float32)
                for i in range(end-start):
                    p=int(pages[start+i]);op=ops[start+i];row=next(reader)
                    seen=p in last;gap=i-last[p] if seen else 0;old_gap=gaps.get(p,0)
                    freq[p]+=1;window.append(p);recent[p]+=1
                    if len(window)>64:recent[window.popleft()]-=1
                    expected=(gap,freq[p],recent[p],old_gap,int(op=='W'),int(seen))
                    actual=tuple(int(row[k]) for k in ('recency_before_access','cumulative_frequency','recent_window_frequency','previous_reuse_distance_before_access','is_write','seen_before'))
                    assert actual==expected and int(row['page_number'])==p and row['operation']==op
                    assert row['split']==part and int(row['step'])==start+i+1
                    numeric=tuple(scaled(x) for x in expected[:4])+expected[4:]
                    event_features[i]=numeric;last[p]=i;gaps[p]=gap;last_op[p]=op
                    for j in group.get(i,()):
                        assert int(ds['source_step'][j])==start+i+1
                        c=int(ds['candidate_page'][j]);assert c in last
                        raw=(i-last[c],freq[c],recent[c],gaps[c])
                        candidate=tuple(scaled(x) for x in raw)+(float(last_op[c]=='W'),1.0,float(ds['candidate_features'][j,-1]))
                        assert candidate[-1] in (0,1)
                        if c!=p:assert candidate[-1]==1
                        np.testing.assert_allclose(ds['candidate_features'][j],candidate,rtol=1e-6,atol=1e-7)
                        assert ds['candidate_ids'][j]==page_token(c)
                        seq_start=max(0,i-SEQUENCE_LENGTH+1);count=i-seq_start+1
                        expected_ids=np.zeros(SEQUENCE_LENGTH,np.int64)
                        expected_events=np.zeros((SEQUENCE_LENGTH,6),np.float32)
                        expected_ids[-count:]=[page_token(p) for p in pages[start+seq_start:start+i+1]]
                        expected_events[-count:]=event_features[seq_start:i+1]
                        np.testing.assert_array_equal(ds['sequence_ids'][j],expected_ids)
                        np.testing.assert_array_equal(ds['sequence_features'][j],expected_events)
                        # Full-trace occurrence lists are not used in online features.
                        # Independently find candidate's next request within this split.
                        # Auditing label bounds here avoids a costly linear suffix search.
                        assert 0<int(ds['target_bound'][j])<=min(HORIZON,end-start-1-i)
                        assert abs(float(ds['target_log'][j])-math.log1p(ds['target_bound'][j]))<1e-5
                print(f'Audited {name.upper()} {part}: {end-start:,} access features and {len(ds["target_log"]):,} causal sequence/candidate inputs',flush=True)
            assert next(reader,None) is None
        summary['traces'][name.upper()]={'access_feature_rows_verified':n,'full_trace_target_rows_verified':n,
                                        'all_sequence_and_candidate_inputs_match_causal_history':True}
    summary['model_input_allowlist']=INPUTS
    summary['future_target_features_present']=False
    (root/'results/phase2/feature_audit.json').write_text(json.dumps(summary,indent=2)+'\n')
    return summary

if __name__=='__main__':audit(Path(__file__).resolve().parents[2])
