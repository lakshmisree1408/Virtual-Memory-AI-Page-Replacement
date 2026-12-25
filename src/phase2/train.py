"""Train on causal arrays; report uncensored distance metrics separately from bounds."""
import csv,json,math,random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import TensorDataset,DataLoader
from .features import HORIZON,SEQUENCE_LENGTH,EVENT_FEATURES,QUERY_FEATURES,BUCKETS
from .model import ReuseGRU,loss_function

INPUTS=('sequence_ids','sequence_features','candidate_ids','candidate_features')


def load_arrays(path):
    with np.load(path,allow_pickle=False) as data:return {k:data[k] for k in data.files}


def dataset(arrays):
    # Explicit allowlist; no numeric-column auto-selection or target-derived inputs.
    return TensorDataset(*(torch.from_numpy(arrays[k]) for k in (*INPUTS,'target_log','censored')))


@torch.inference_mode()
def measure(model,arrays,batch_size=512):
    model.eval();total_loss=0;predictions=[]
    for a,b,c,d,y,censor in DataLoader(dataset(arrays),batch_size=batch_size):
        prediction=model(a,b,c,d)
        total_loss+=loss_function(prediction,y,censor).item()*len(y)
        predictions.append(prediction.clamp(0,math.log1p(HORIZON)).expm1().numpy())
    predictions=np.concatenate(predictions)
    exact=~arrays['censored'];truth=arrays['target_bound'].astype(np.float64)
    def regression(mask):
        error=predictions[mask]-truth[mask]
        return (float(np.mean(np.abs(error))),float(np.sqrt(np.mean(error**2)))) if mask.any() else (None,None)
    mae,rmse=regression(exact)
    return {'loss':total_loss/len(truth),'mae':mae,'rmse':rmse,'uncensored_examples':int(exact.sum()),
            'censored_examples':int((~exact).sum()),'total_examples':len(truth)},predictions


def fit(root,epochs=12,seed=42):
    root=Path(root);out=root/'results/phase2';out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    train=load_arrays(root/'dataset/phase2/train_sequences.npz')
    validation=load_arrays(root/'dataset/phase2/validation_sequences.npz')
    model=ReuseGRU()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0001)
    loader=DataLoader(dataset(train),batch_size=256,shuffle=True,generator=torch.Generator().manual_seed(seed))
    best_loss=math.inf;best_state=None;best_epoch=None;history=[]
    for epoch in range(1,epochs+1):
        model.train();total=0
        for a,b,c,d,y,censor in loader:
            optimizer.zero_grad(set_to_none=True)
            predicted=model(a,b,c,d);loss=loss_function(predicted,y,censor)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optimizer.step()
            total+=loss.item()*len(y)
        train_metrics,_=measure(model,train)
        val_metrics,_=measure(model,validation)
        row={'epoch':epoch,'online_training_loss':total/len(train['target_log']),
             'training_loss':train_metrics['loss'],'validation_loss':val_metrics['loss'],
             'training_mae':train_metrics['mae'],'training_rmse':train_metrics['rmse'],
             'validation_mae':val_metrics['mae'],'validation_rmse':val_metrics['rmse']}
        history.append(row);print(json.dumps(row),flush=True)
        if val_metrics['loss']<best_loss:
            best_loss=val_metrics['loss'];best_epoch=epoch
            best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state);model.eval()
    config={'seed':seed,'selected_epoch':best_epoch,'epochs':epochs,'learning_rate':.002,'batch_size':256,
            'sequence_length':SEQUENCE_LENGTH,'window':64,'embedding_buckets':BUCKETS,'embedding_dim':12,
            'gru_hidden_size':32,'gru_layers':1,'head_hidden_size':48,'prediction_horizon':HORIZON,
            'event_features':list(EVENT_FEATURES),'query_features':list(QUERY_FEATURES),
            'parameter_count':sum(p.numel() for p in model.parameters()),
            'selection':'minimum combined GCC/SWIM validation censored Smooth L1 loss',
            'metric_units':'reference steps; MAE/RMSE evaluated only on uncensored observed targets',
            'torch_version':str(torch.__version__),'numpy_version':str(np.__version__)}
    torch.save({'state_dict':model.state_dict(),'config':config},root/'models/gru_reuse.pt')
    with (out/'training_metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(history[0]));writer.writeheader();writer.writerows(history)
    prediction_rows=[]
    for part in ('train','validation','test'):
        arrays=load_arrays(root/f'dataset/phase2/{part}_sequences.npz')
        for workload,name in ((None,'COMBINED'),(0,'GCC'),(1,'SWIM')):
            subsets=[('all_queries',np.ones(len(arrays['target_log']),dtype=bool)),
                     ('access_queries',arrays['query_kind']==1),('resident_queries',arrays['query_kind']==0)]
            for kind,mask in subsets:
                if workload is not None:mask=mask&(arrays['workload']==workload)
                subset={k:v[mask] for k,v in arrays.items()}
                metrics,_=measure(model,subset)
                prediction_rows.append({'split':part,'workload':name,'query_kind':kind,**metrics})
    with (out/'prediction_metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(prediction_rows[0]));writer.writeheader();writer.writerows(prediction_rows)
    (out/'model_config.json').write_text(json.dumps(config,indent=2)+'\n')
    return model,config
