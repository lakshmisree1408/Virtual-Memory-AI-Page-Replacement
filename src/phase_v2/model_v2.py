import torch
from torch import nn
from src.phase2.features import BUCKETS,EVENT_FEATURES,QUERY_FEATURES

class ReuseGRUV2(nn.Module):
    """Same capacity as Original GRU; trained with a ranking-aware objective."""
    def __init__(self):
        super().__init__()
        self.embedding=nn.Embedding(BUCKETS,12,padding_idx=0)
        self.gru=nn.GRU(12+len(EVENT_FEATURES),32,batch_first=True)
        self.head=nn.Sequential(nn.Linear(32+12+len(QUERY_FEATURES),48),nn.ReLU(),nn.Linear(48,1),nn.Softplus())
    def encode(self,ids,features):
        _,state=self.gru(torch.cat((self.embedding(ids),features),-1));return state[-1]
    def score(self,state,candidate_ids,candidate_features):
        return self.head(torch.cat((state,self.embedding(candidate_ids),candidate_features),-1)).squeeze(-1)
    def forward(self,a,b,c,d):return self.score(self.encode(a,b),c,d)

def load_v2(path):
    checkpoint=torch.load(path,map_location='cpu',weights_only=True);model=ReuseGRUV2();model.load_state_dict(checkpoint['state_dict']);model.eval();return model
