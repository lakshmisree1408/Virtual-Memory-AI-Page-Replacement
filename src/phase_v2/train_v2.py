import csv,json,math,random,hashlib
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader,TensorDataset
from src.phase2.train import load_arrays,dataset,measure
from src.phase2.model import loss_function
from src.phase2.features import HORIZON,SEQUENCE_LENGTH,EVENT_FEATURES,QUERY_FEATURES,BUCKETS
from .model_v2 import ReuseGRUV2

def pair_indices(a):
    groups={}
    for i,key in enumerate(zip(a['workload'].tolist(),a['source_step'].tolist())):groups.setdefault(key,[]).append(i)
    pairs=[]
    for idx in groups.values():
        exact=[i for i in idx if not bool(a['censored'][i])]
        for x in range(len(exact)):
            for y in range(x+1,len(exact)):
                i,j=exact[x],exact[y]
                if a['target_bound'][i]!=a['target_bound'][j]:pairs.append((i,j))
    return np.asarray(pairs,dtype=np.int64)

@torch.inference_mode()
def ranking_loss(model,a,pairs,batch=512):
    if not len(pairs):return None
    total=0.0
    for start in range(0,len(pairs),batch):
        p=pairs[start:start+batch];ii,jj=p[:,0],p[:,1]
        def pred(ix):return model(*(torch.from_numpy(a[k][ix]) for k in ('sequence_ids','sequence_features','candidate_ids','candidate_features')))
        pi,pj=pred(ii),pred(jj);sign=torch.from_numpy(np.sign(a['target_bound'][ii]-a['target_bound'][jj]).astype(np.float32))
        total+=torch.nn.functional.softplus(-sign*(pi-pj)).sum().item()
    return total/len(pairs)

def fit(root,epochs=12,seed=84,rank_weight=.5):
    root=Path(root);out=root/'results_v2';out.mkdir(exist_ok=True)
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    train=load_arrays(root/'dataset/phase2/train_sequences.npz');val=load_arrays(root/'dataset/phase2/validation_sequences.npz');test=load_arrays(root/'dataset/phase2/test_sequences.npz')
    train_pairs=pair_indices(train);val_pairs=pair_indices(val)
    model=ReuseGRUV2();optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0001)
    loader=DataLoader(dataset(train),batch_size=256,shuffle=True,generator=torch.Generator().manual_seed(seed))
    pair_loader=DataLoader(TensorDataset(torch.from_numpy(train_pairs)),batch_size=256,shuffle=True,generator=torch.Generator().manual_seed(seed+1))
    history=[];best=math.inf;state=None;selected=None
    for epoch in range(1,epochs+1):
        model.train();piter=iter(pair_loader);total=0
        for a,b,c,d,y,censor in loader:
            optimizer.zero_grad(set_to_none=True);pred=model(a,b,c,d);reg=loss_function(pred,y,censor)
            try:(pair_batch,)=next(piter)
            except StopIteration:piter=iter(pair_loader);(pair_batch,)=next(piter)
            ii,jj=pair_batch[:,0].numpy(),pair_batch[:,1].numpy()
            def pp(ix):return model(*(torch.from_numpy(train[k][ix]) for k in ('sequence_ids','sequence_features','candidate_ids','candidate_features')))
            pi,pj=pp(ii),pp(jj);sign=torch.from_numpy(np.sign(train['target_bound'][ii]-train['target_bound'][jj]).astype(np.float32))
            rank=torch.nn.functional.softplus(-sign*(pi-pj)).mean();loss=(1-rank_weight)*reg+rank_weight*rank
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optimizer.step();total+=loss.item()*len(y)
        tm,_=measure(model,train);vm,_=measure(model,val);vr=ranking_loss(model,val,val_pairs);score=(1-rank_weight)*vm['loss']+rank_weight*vr
        row={'epoch':epoch,'combined_training_loss':total/len(train['target_log']),'training_regression_loss':tm['loss'],'validation_regression_loss':vm['loss'],'validation_ranking_loss':vr,'checkpoint_selection_score':score,'validation_mae':vm['mae'],'validation_rmse':vm['rmse']};history.append(row);print(json.dumps(row),flush=True)
        if score<best:best=score;selected=epoch;state={k:v.detach().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(state);model.eval()
    config={'label':'GRU-V2 ranking-aware','seed':seed,'epochs':epochs,'selected_epoch':selected,'optimizer':'AdamW','learning_rate':.002,'weight_decay':.0001,'batch_size':256,'sequence_length':SEQUENCE_LENGTH,'recent_window':64,'embedding_buckets':BUCKETS,'embedding_dim':12,'gru_hidden_size':32,'gru_layers':1,'head_hidden_size':48,'parameter_count':sum(p.numel() for p in model.parameters()),'loss':'0.5 censored Smooth L1 regression + 0.5 pairwise logistic ranking loss','ranking_definition':'softplus(-sign(actual_i-actual_j)*(score_i-score_j)); exact targets within same workload/access group only','feature_normalization':'log1p clipped to horizon 100000 divided by log1p(100000)','event_features':list(EVENT_FEATURES),'query_features':list(QUERY_FEATURES),'split_boundaries':'70% train, 15% validation, 15% frozen test per workload','checkpoint_selection':'minimum validation combined regression/ranking score','original_gru_sha256':hashlib.sha256((root/'models/gru_reuse.pt').read_bytes()).hexdigest(),'gcc_trace_sha256':hashlib.sha256((root/'dataset/gcc.trace').read_bytes()).hexdigest(),'swim_trace_sha256':hashlib.sha256((root/'dataset/swim.trace').read_bytes()).hexdigest()}
    torch.save({'state_dict':model.state_dict(),'config':config},root/'models/gru_reuse_v2.pt');config['gru_v2_sha256']=hashlib.sha256((root/'models/gru_reuse_v2.pt').read_bytes()).hexdigest();(out/'experiment_config_v2.json').write_text(json.dumps(config,indent=2)+'\n')
    with (out/'training_metrics_v2.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(history[0]));w.writeheader();w.writerows(history)
    rows=[]
    for split,a in [('train',train),('validation',val),('test',test)]:
        metrics,_=measure(model,a);pairs=pair_indices(a);rows.append({'split':split,**metrics,'pairwise_ranking_loss':ranking_loss(model,a,pairs),'ranking_pairs':len(pairs)})
    with (out/'prediction_metrics_v2.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    return model,config
