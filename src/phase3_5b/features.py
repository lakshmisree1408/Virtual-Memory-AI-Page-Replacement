import numpy as np
from src.phase3.features import Phase3History
from .config import F1_CONFIG

class F1History(Phase3History):
    """E3 causal history with only candidate seen (index 5) and working-set (index 8) removed."""
    def __init__(self): super().__init__("E3")
    def candidate_inputs(self,pages,resident_flags):
        ids,features=super().candidate_inputs(pages,resident_flags)
        lean=np.delete(features,(5,8),axis=1)
        if lean.shape[1]!=F1_CONFIG.query_dimension: raise ValueError("F1 candidate dimension mismatch")
        return ids,lean.astype(np.float32,copy=False)
