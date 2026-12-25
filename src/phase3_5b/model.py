from __future__ import annotations
import torch
from torch import nn
from .config import F1_CONFIG

class F1ReuseGRU(nn.Module):
    def __init__(self):
        super().__init__(); c=F1_CONFIG
        self.embedding=nn.Embedding(c.page_embedding_buckets,c.embedding_dimension,padding_idx=0)
        self.gru=nn.GRU(c.embedding_dimension+c.event_dimension,c.hidden_size,batch_first=True)
        self.head=nn.Sequential(nn.Linear(c.hidden_size+c.embedding_dimension+c.query_dimension,48),nn.ReLU(),nn.Linear(48,1),nn.Softplus())
    def encode(self,ids,features):
        _,state=self.gru(torch.cat((self.embedding(ids),features),dim=-1)); return state[-1]
    def score(self,state,ids,features): return self.head(torch.cat((state,self.embedding(ids),features),dim=-1)).squeeze(-1)
    def forward(self,a,b,c,d): return self.score(self.encode(a,b),c,d)

def save_f1(path,model,metadata):
    path.parent.mkdir(parents=True,exist_ok=True); torch.save({"state_dict":model.state_dict(),"metadata":metadata},path)
def load_f1(path):
    cp=torch.load(path,map_location="cpu",weights_only=True)
    if cp["metadata"]["configuration"]!="F1_LEAN_HISTORY": raise ValueError("Checkpoint configuration mismatch")
    if cp["metadata"]["feature_schema_hash"]!=F1_CONFIG.sha256(): raise ValueError("Feature schema mismatch")
    model=F1ReuseGRU(); model.load_state_dict(cp["state_dict"]); model.eval(); return model,cp["metadata"]
