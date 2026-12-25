"""GRU-V2 uses the existing causal online policy with a separately trained model."""
from src.phase2.policy import GRUAI,simulate_online,warmup

GRUAIV2=GRUAI
simulate_v2=simulate_online
warmup_v2=warmup
