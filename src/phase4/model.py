"""Candidate-dimension GRU; Original ReuseGRU remains untouched."""
from __future__ import annotations
import torch
from torch import nn
from src.phase2.features import BUCKETS, HORIZON
from src.phase2.model import loss_function
from src.phase3.config import get_configuration


class ConfigurableReuseGRU(nn.Module):
    def __init__(self, configuration: str):
        super().__init__(); self.configuration = get_configuration(configuration)
        self.embedding = nn.Embedding(BUCKETS, 12, padding_idx=0)
        self.gru = nn.GRU(12 + self.configuration.event_dimension, 32, batch_first=True)
        self.head = nn.Sequential(nn.Linear(32 + 12 + self.configuration.query_dimension, 48),
                                  nn.ReLU(), nn.Linear(48, 1), nn.Softplus())

    def encode(self, sequence_ids, sequence_features):
        _, state = self.gru(torch.cat((self.embedding(sequence_ids), sequence_features), dim=-1))
        return state[-1]

    def score(self, state, candidate_ids, candidate_features):
        return self.head(torch.cat((state, self.embedding(candidate_ids), candidate_features), dim=-1)).squeeze(-1)

    def forward(self, sequence_ids, sequence_features, candidate_ids, candidate_features):
        return self.score(self.encode(sequence_ids, sequence_features), candidate_ids, candidate_features)


def save_candidate(path, model, metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "metadata": metadata}, path)


def load_candidate(path, expected_configuration=None):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    identifier = checkpoint["metadata"]["configuration"]
    if expected_configuration and identifier != expected_configuration:
        raise ValueError("Checkpoint configuration mismatch")
    model = ConfigurableReuseGRU(identifier); model.load_state_dict(checkpoint["state_dict"]); model.eval()
    return model, checkpoint["metadata"]
