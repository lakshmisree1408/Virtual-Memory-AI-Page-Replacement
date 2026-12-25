"""OFFLINE LABEL GENERATION ONLY. Never imported by the online replacement policy."""
import numpy as np
from .features import HORIZON


def next_indices(pages):
    n=len(pages);result=np.full(n,n,dtype=np.int64);seen={}
    for i in range(n-1,-1,-1):
        page=int(pages[i]);result[i]=seen.get(page,n);seen[page]=i
    return result


def access_targets(pages):
    """Every access: capped distance; HORIZON sentinel for terminal accesses.

    next_use_censored=1 distinguishes an unknown/capped future from an exact
    distance. Actual observed distances equal to HORIZON remain uncensored.
    """
    future=next_indices(pages);steps=np.arange(len(pages))
    observed=future<len(pages);distance=future-steps
    censored=(~observed)|(distance>HORIZON)
    return np.where(censored,HORIZON,distance).astype(np.int64),censored


def candidate_target(last_access_index,query_step,future,partition_length):
    """Only a partition-local future index is accepted by dataset construction.

    Crossing/absent targets are right-censored at the observable boundary.
    Label tuple: log1p(exact distance or lower bound), censored, observed bound.
    """
    nxt=int(future[last_access_index])
    remaining=min(HORIZON,partition_length-1-query_step)
    if remaining<=0:return None
    if nxt<=query_step:raise ValueError('Last-access label is stale')
    censored=nxt>=partition_length or nxt-query_step>remaining
    value=remaining if censored else nxt-query_step
    return float(np.log1p(value)),bool(censored),int(value)
