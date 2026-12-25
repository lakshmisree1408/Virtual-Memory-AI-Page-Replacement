from __future__ import annotations
import csv,hashlib,math,random,time
from pathlib import Path
import numpy as np, torch
from torch.utils.data import DataLoader,TensorDataset
from src.phase2.model import loss_function
from .config import F1_CONFIG,validate_schema
from .data import INPUTS,build_nested
from .model import F1ReuseGRU,save_f1

def tensor_dataset(a): return TensorDataset(*(torch.from_numpy(a[k]) for k in (*INPUTS,"target_log","censored")))
@torch.inference_mode()
def measure(model,a,batch=512):
    total=0.; pred=[]
    for *inputs,y,censor in DataLoader(tensor_dataset(a),batch_size=batch):
        p=model(*inputs); total+=loss_function(p,y,censor).item()*len(y); pred.append(p.clamp(0,math.log1p(100000)).expm1().numpy())
    p=np.concatenate(pred); exact=~a["censored"]; error=p[exact]-a["target_bound"][exact]
    return {"loss":total/len(p),"mae":float(np.abs(error).mean()),"rmse":float(np.sqrt((error**2).mean())),"examples":len(p),"uncensored":int(exact.sum()),"censored":int((~exact).sum())}

def fit(root:Path,epochs=12,seed=42):
    root=Path(root); validate_schema(); arrays,split_meta=build_nested(root,seed=seed)
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model=F1ReuseGRU(); optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0001)
    loader=DataLoader(tensor_dataset(arrays["train"]),batch_size=256,shuffle=True,generator=torch.Generator().manual_seed(seed))
    best=math.inf; best_state=None; best_epoch=None; rows=[]; started=time.perf_counter()
    for epoch in range(1,epochs+1):
        model.train(); online=0.
        for *inputs,y,censor in loader:
            optimizer.zero_grad(set_to_none=True); loss=loss_function(model(*inputs),y,censor); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); optimizer.step(); online+=loss.item()*len(y)
        tr=measure(model,arrays["train"]); dev=measure(model,arrays["development"])
        row={"epoch":epoch,"online_training_loss":online/len(arrays["train"]["target_log"]),**{f"train_{k}":v for k,v in tr.items()},**{f"development_{k}":v for k,v in dev.items()}}; rows.append(row)
        if dev["loss"]<best: best=dev["loss"];best_epoch=epoch;best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
    duration=time.perf_counter()-started; model.load_state_dict(best_state); model.eval()
    meta={"schema":"phase3_5b.checkpoint.v1","configuration":"F1_LEAN_HISTORY","feature_schema":F1_CONFIG.to_dict(),"feature_schema_hash":F1_CONFIG.sha256(),"seed":seed,"epochs":epochs,"selected_epoch":best_epoch,"selection":"minimum nested development censored Smooth L1 loss","learning_rate":.002,"batch_size":256,"weight_decay":.0001,"parameter_count":sum(p.numel() for p in model.parameters()),"training_seconds":duration,"device":"cpu","torch_version":str(torch.__version__),"numpy_version":str(np.__version__),"splits":split_meta}
    path=root/"models/phase3_5b/f1_lean_history.pt"; save_f1(path,model,meta); meta["checkpoint_sha256"]=hashlib.sha256(path.read_bytes()).hexdigest(); meta["checkpoint_size_bytes"]=path.stat().st_size
    out=root/"results/phase3_5b";out.mkdir(parents=True,exist_ok=True)
    with (out/"f1_training_history.csv").open("w",newline="") as h: w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    return meta,rows
