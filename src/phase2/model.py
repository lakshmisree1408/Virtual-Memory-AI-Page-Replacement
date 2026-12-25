import torch
from torch import nn
from .features import BUCKETS,EVENT_FEATURES,QUERY_FEATURES,HORIZON


class ReuseGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding=nn.Embedding(BUCKETS,12,padding_idx=0)
        self.gru=nn.GRU(12+len(EVENT_FEATURES),32,batch_first=True)
        self.head=nn.Sequential(nn.Linear(32+12+len(QUERY_FEATURES),48),nn.ReLU(),nn.Linear(48,1),nn.Softplus())

    def encode(self,sequence_ids,sequence_features):
        x=torch.cat((self.embedding(sequence_ids),sequence_features),dim=-1)
        _,state=self.gru(x)
        return state[-1]

    def score(self,state,candidate_ids,candidate_features):
        return self.head(torch.cat((state,self.embedding(candidate_ids),candidate_features),dim=-1)).squeeze(-1)

    def forward(self,sequence_ids,sequence_features,candidate_ids,candidate_features):
        return self.score(self.encode(sequence_ids,sequence_features),candidate_ids,candidate_features)


def loss_function(predicted_log_distance,target_log_distance,censored):
    error=predicted_log_distance-target_log_distance
    error=torch.where(censored,error.clamp(max=0),error)
    return nn.functional.smooth_l1_loss(error,torch.zeros_like(error))


def load_model(path):
    checkpoint=torch.load(path,map_location='cpu',weights_only=True)
    model=ReuseGRU();model.load_state_dict(checkpoint['state_dict']);model.eval()
    return model
