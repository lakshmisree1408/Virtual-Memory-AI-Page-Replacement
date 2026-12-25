"""Causal feature extraction. This module has no target or future-trace interface."""
from collections import Counter,deque
import math
import numpy as np

SEQUENCE_LENGTH=16
WINDOW=64
HORIZON=100000
BUCKETS=8192
EVENT_FEATURES=('recency_before_access','cumulative_frequency','recent_window_frequency',
                'previous_reuse_distance_before_access','is_write','seen_before')
QUERY_FEATURES=('current_recency','cumulative_frequency','recent_window_frequency',
                'last_completed_reuse_distance','last_operation_is_write','seen','is_resident')


def page_token(page):
    return int(page) % (BUCKETS-1) + 1


def scaled(value):
    return math.log1p(min(max(value,0),HORIZON))/math.log1p(HORIZON)


class History:
    def __init__(self):
        self.last={};self.frequency=Counter();self.previous_gap={};self.last_operation={}
        self.window=deque(maxlen=WINDOW);self.window_count=Counter()
        self.sequence=deque(maxlen=SEQUENCE_LENGTH)
        self.current_step=-1

    def observe(self,page,operation):
        """Called once for every incoming request, before replacement decisions."""
        page=int(page)
        if operation not in ('R','W'):raise ValueError('operation must be R or W')
        self.current_step+=1;t=self.current_step
        seen=page in self.last
        recency=t-self.last[page] if seen else 0
        previous=self.previous_gap.get(page,0)
        self.frequency[page]+=1
        if len(self.window)==WINDOW:self.window_count[self.window[0]]-=1
        self.window.append(page);self.window_count[page]+=1
        raw=(recency,self.frequency[page],self.window_count[page],previous,int(operation=='W'),int(seen))
        numeric=tuple(scaled(x) for x in raw[:4])+raw[4:]
        self.sequence.append((page_token(page),numeric))
        self.last[page]=t;self.previous_gap[page]=recency;self.last_operation[page]=operation
        return raw

    def sequence_inputs(self):
        ids=np.zeros(SEQUENCE_LENGTH,dtype=np.int64)
        events=np.zeros((SEQUENCE_LENGTH,len(EVENT_FEATURES)),dtype=np.float32)
        sequence=list(self.sequence);offset=SEQUENCE_LENGTH-len(sequence)
        for i,(page,features) in enumerate(sequence,offset):ids[i]=page;events[i]=features
        return ids,events

    def candidate_inputs(self,pages,resident_flags):
        if len(pages)!=len(resident_flags):raise ValueError('residency length mismatch')
        features=[];ids=[]
        for page,resident in zip(pages,resident_flags):
            page=int(page)
            if page not in self.last:raise ValueError('Cannot score an unobserved page')
            values=(self.current_step-self.last[page],self.frequency[page],
                    self.window_count[page],self.previous_gap[page])
            features.append(tuple(scaled(v) for v in values)+(float(self.last_operation[page]=='W'),1.0,float(resident)))
            ids.append(page_token(page))
        return np.asarray(ids,dtype=np.int64),np.asarray(features,dtype=np.float32)
