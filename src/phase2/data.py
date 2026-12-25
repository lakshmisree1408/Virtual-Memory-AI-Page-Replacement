"""Build causal sequence examples. Offline labels are stored separately from inputs."""
import csv,hashlib,json,random
from collections import OrderedDict
from pathlib import Path
import numpy as np
from .features import History,EVENT_FEATURES,QUERY_FEATURES,SEQUENCE_LENGTH,HORIZON,WINDOW
from .targets import next_indices,access_targets,candidate_target

SPLITS=('train','validation','test')


def load_processed(path):
    pages=[];operations=[]
    with Path(path).open(newline='') as f:
        for step,row in enumerate(csv.DictReader(f),1):
            if int(row['step'])!=step or int(row['page_number'])!=int(row['address'],16)//4096:
                raise ValueError('Invalid processed trace or non-4096-byte page size')
            if row['operation'] not in ('R','W'):raise ValueError('Invalid operation')
            pages.append(int(row['page_number']));operations.append(row['operation'])
    return np.asarray(pages,dtype=np.int64),np.asarray(operations,dtype='U1')


def boundaries(n):
    return ((0,int(n*.70)),(int(n*.70),int(n*.85)),(int(n*.85),n))


def examples(pages,operations,sample_times=12000,seed=42,on_access=None):
    """A shadow LRU cache creates causal resident examples; never uses labels.

    At a sampled time, query the current page and up to two random residents
    from one of five shadow capacities (4/8/16/32/64), before inserting misses.
    Future indices are used exclusively to create the separate output labels.
    """
    rng=random.Random(seed);n=len(pages)
    selected=set(rng.sample(range(n-1),min(sample_times,n-1)))
    future=next_indices(pages) # only this partition, never full-trace labels
    history=History();shadows={f:OrderedDict() for f in (4,8,16,32,64)}
    output={k:[] for k in ('sequence_ids','sequence_features','candidate_ids','candidate_features',
                         'target_log','censored','target_bound','query_step','candidate_page','query_kind')}
    for i,(p,op) in enumerate(zip(pages,operations)):
        p=int(p);raw=history.observe(p,str(op))
        if on_access:on_access(i,p,str(op),raw)
        if i in selected:
            capacity=rng.choice(list(shadows));resident=shadows[capacity]
            candidate_pages=list(dict.fromkeys([p]+rng.sample(list(resident),min(2,len(resident)))))
            ids,seq=history.sequence_inputs()
            cand_ids,cand_features=history.candidate_inputs(candidate_pages,[x in resident for x in candidate_pages])
            for j,candidate in enumerate(candidate_pages):
                target=candidate_target(history.last[candidate],i,future,n)
                if target is None:continue
                y,censored,bound=target
                values=(ids.copy(),seq.copy(),cand_ids[j],cand_features[j].copy(),y,censored,bound,i,candidate,int(candidate==p))
                for key,value in zip(output,values):output[key].append(value)
        for capacity,resident in shadows.items():
            if p in resident:resident.move_to_end(p)
            else:
                if len(resident)==capacity:resident.popitem(last=False)
                resident[p]=None
    dtypes={'sequence_features':np.float32,'candidate_features':np.float32,'target_log':np.float32,'censored':np.bool_}
    return {key:np.asarray(value,dtype=dtypes.get(key,np.int64)) for key,value in output.items()}


def build(root,sample_times=12000,validation_times=3000,test_times=3000,seed=42):
    root=Path(root);out=root/'dataset/phase2';out.mkdir(parents=True,exist_ok=True)
    combined={split:[] for split in SPLITS};manifest={'traces':{},'seed':seed,'sequence_length':SEQUENCE_LENGTH,
        'window':WINDOW,'horizon':HORIZON,'event_features':EVENT_FEATURES,'query_features':QUERY_FEATURES,
        'input_array_names':['sequence_ids','sequence_features','candidate_ids','candidate_features'],
        'target_array_names':['target_log','censored','target_bound'],
        'histories':'Reset for each workload and partition; cold-start evaluation',
        'target_sentinel':HORIZON,'sentinel_flag':'next_use_censored=1; unknown or beyond prediction horizon'}
    for workload,name in enumerate(('gcc','swim')):
        path=root/f'dataset/processed/{name}_pages.csv';pages,ops=load_processed(path)
        meta={'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'total_accesses':len(pages),'splits':{}}
        # This full-trace target export is for audit only, never read by training.
        distances,censored=access_targets(pages)
        with (out/f'{name}_targets_only.csv').open('w',newline='') as f:
            writer=csv.writer(f,lineterminator='\n');writer.writerow(['step','next_use_distance','next_use_censored'])
            writer.writerows((i+1,int(d),int(c)) for i,(d,c) in enumerate(zip(distances,censored)))
        with (out/f'{name}_features.csv').open('w',newline='') as f:
            writer=csv.writer(f,lineterminator='\n')
            writer.writerow(['step','split','page_number',*EVENT_FEATURES,'operation'])
            for part,(start,end),count in zip(SPLITS,boundaries(len(pages)),(sample_times,validation_times,test_times)):
                print(f'Building {name.upper()} {part}: accesses {start+1:,}–{end:,}',flush=True)
                def emit(i,page,operation,raw):writer.writerow([start+i+1,part,page,*raw,operation])
                ds=examples(pages[start:end],ops[start:end],count,seed+workload*100+SPLITS.index(part),emit)
                ds['workload']=np.full(len(ds['target_log']),workload,dtype=np.int64)
                ds['source_step']=ds['query_step']+start+1
                combined[part].append(ds)
                meta['splits'][part]={'first_source_step':start+1,'last_source_step':end,'accesses':end-start,
                                     'query_examples':len(ds['target_log']),'censored_queries':int(ds['censored'].sum())}
        manifest['traces'][name.upper()]=meta
    for part,sets in combined.items():
        arrays={k:np.concatenate([ds[k] for ds in sets]) for k in sets[0]}
        np.savez_compressed(out/f'{part}_sequences.npz',**arrays)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest
