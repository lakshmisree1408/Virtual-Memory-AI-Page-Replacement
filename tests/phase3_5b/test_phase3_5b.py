import json,tempfile,unittest
from pathlib import Path
import numpy as np,torch
from src.phase3.config import get_configuration
from src.phase3_5b.config import F1_CONFIG,REMOVED,validate_schema
from src.phase3_5b.features import F1History
from src.phase3_5b.model import F1ReuseGRU,save_f1,load_f1
from src.phase3_5b.policy import F1Policy

class Phase35BTests(unittest.TestCase):
    def test_01_schema(self): self.assertTrue(validate_schema());self.assertEqual((7,7),(F1_CONFIG.event_dimension,F1_CONFIG.query_dimension))
    def test_02_exact_order(self): self.assertEqual(F1_CONFIG.query_features,("current_recency","cumulative_frequency","recent_window_frequency","last_completed_reuse_distance","last_operation_is_write","is_resident","mean_historical_completed_reuse_interval"))
    def test_03_removed(self): self.assertTrue(set(REMOVED).isdisjoint(F1_CONFIG.query_features))
    def test_04_event_parity(self): self.assertEqual(F1_CONFIG.event_features,get_configuration("E3").event_features)
    def test_05_deterministic_hash(self): self.assertEqual(F1_CONFIG.sha256(),F1_CONFIG.sha256())
    def test_06_causal_history(self):
        h=F1History();h.observe(1,"R");h.observe(2,"W");_,seq=h.sequence_inputs();_,cand=h.candidate_inputs([1,2],[True,True]);self.assertEqual(seq.shape,(16,7));self.assertEqual(cand.shape,(2,7))
    def test_07_candidate_values_are_e3_projection(self):
        h=F1History();h.observe(1,"R");_,full=super(F1History,h).candidate_inputs([1],[True]);_,lean=h.candidate_inputs([1],[True]);np.testing.assert_array_equal(lean,np.delete(full,(5,8),axis=1))
    def test_08_model_shapes(self):
        m=F1ReuseGRU();self.assertEqual(m(torch.zeros((2,16),dtype=torch.long),torch.zeros((2,16,7)),torch.ones(2,dtype=torch.long),torch.zeros((2,7))).shape,(2,))
    def test_09_checkpoint_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"f.pt";m=F1ReuseGRU();save_f1(p,m,{"configuration":"F1_LEAN_HISTORY","feature_schema_hash":F1_CONFIG.sha256()});loaded,_=load_f1(p);self.assertIsInstance(loaded,F1ReuseGRU)
    def test_10_victim_is_max_score(self):
        p=F1Policy(F1ReuseGRU(),2,0);p.request(1,"R");p.request(2,"R");_,v=p.request(3,"R");self.assertEqual(p.last_scores[v],max(p.last_scores.values()))
    def test_11_all_frames(self):
        for f in (4,8,16,32,64):self.assertEqual(F1Policy(F1ReuseGRU(),f).frames,f)
    def test_12_target_absent_from_schema(self): self.assertNotIn("next_use_distance",F1_CONFIG.event_features+F1_CONFIG.query_features)
    def test_13_config_boundaries(self):
        c=json.loads((Path(__file__).parents[2]/"experiments/phase3_5b/f1_lean_history_config.json").read_text());self.assertEqual(c["splits"]["sealed_heldout_not_read"],[850001,1000000])
    def test_14_parameter_reduction(self):
        from src.phase4.model import ConfigurableReuseGRU
        self.assertLess(sum(p.numel() for p in F1ReuseGRU().parameters()),sum(p.numel() for p in ConfigurableReuseGRU("E3").parameters()))
    def test_15_config_determinism(self): self.assertEqual(F1_CONFIG.to_dict(),F1_CONFIG.to_dict())

if __name__=="__main__":unittest.main()
