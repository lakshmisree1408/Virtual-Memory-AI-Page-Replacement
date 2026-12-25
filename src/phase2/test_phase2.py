import ast,inspect,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from src.phase2.features import History,EVENT_FEATURES,QUERY_FEATURES,HORIZON
from src.phase2.targets import access_targets,next_indices,candidate_target
from src.phase2.data import examples,boundaries
from src.phase2.model import ReuseGRU,loss_function
from src.phase2.policy import GRUAI,simulate_online
from src.phase2.train import INPUTS,dataset
from src.phase2.run import verify_baseline
import src.phase2.policy as online

class GRUPhase2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1);torch.manual_seed(7);cls.model=ReuseGRU().eval()

    def test_exact_causal_features(self):
        h=History()
        self.assertEqual(h.observe(5,'R'),(0,1,1,0,0,0))
        h.observe(8,'W')
        self.assertEqual(h.observe(5,'W'),(2,2,2,0,1,1))
        self.assertEqual(h.observe(5,'R'),(1,3,3,2,0,1))
        _,features=h.candidate_inputs([5,8],[True,False])
        self.assertEqual(features.shape,(2,7))
        self.assertEqual(features[0,-1],1);self.assertEqual(features[1,-1],0)

    def test_recent_window_forgets_expired_access(self):
        h=History();h.observe(1,'R')
        for _ in range(64):h.observe(2,'R')
        self.assertEqual(h.window_count[1],0);self.assertEqual(h.frequency[1],1)
        self.assertEqual(h.window_count[2],64)

    def test_target_generation_and_sentinel(self):
        y,c=access_targets([7,8,7,9,8])
        self.assertEqual(y.tolist(),[2,3,HORIZON,HORIZON,HORIZON])
        self.assertEqual(c.tolist(),[False,False,True,True,True])

    def test_split_boundary_censors(self):
        future=next_indices([1,2,3,4])
        target,censored,bound=candidate_target(0,1,future,4)
        self.assertTrue(censored);self.assertEqual(bound,2)
        self.assertAlmostEqual(target,np.log1p(2))
        self.assertEqual(boundaries(1000000),((0,700000),(700000,850000),(850000,1000000)))
        self.assertIsNone(candidate_target(3,3,future,4))

    def test_future_suffix_cannot_change_inputs(self):
        prefix=[1,2,1,3,2,4,1,2,3,4]*3
        a=examples(np.array(prefix+[1]*30),np.array(['R']*60),sample_times=59,seed=3)
        b=examples(np.array(prefix+[99]*30),np.array(['R']*30+['W']*30),sample_times=59,seed=3)
        ma=a['query_step']<30;mb=b['query_step']<30
        for field in (*INPUTS,'query_step','candidate_page'):
            np.testing.assert_array_equal(a[field][ma],b[field][mb])
        self.assertTrue(np.any(a['target_log'][ma]!=b['target_log'][mb]))

    def test_targets_only_never_model_inputs(self):
        data=examples(np.array([1,2,3,1,2]*8),np.array(['R']*40),sample_times=10)
        original=dataset(data);poisoned={k:v.copy() for k,v in data.items()}
        poisoned['target_log'][:]=9999;poisoned['target_bound'][:]=999999
        changed=dataset(poisoned)
        for i in range(4):self.assertTrue(torch.equal(original.tensors[i],changed.tensors[i]))
        with torch.inference_mode():
            p=self.model(*(x[:4] for x in original.tensors[:4]))
            q=self.model(*(x[:4] for x in changed.tensors[:4]))
        self.assertTrue(torch.equal(p,q))
        self.assertNotIn('next_use_distance',EVENT_FEATURES+QUERY_FEATURES)
        with self.assertRaises(TypeError):History().observe(1,'R',next_use_distance=2)
        with self.assertRaises(TypeError):GRUAI(self.model,4).request(1,'R',next_use_distance=2)

    def test_online_policy_does_not_import_oracle_or_targets(self):
        tree=ast.parse(inspect.getsource(online))
        for node in ast.walk(tree):
            if isinstance(node,ast.ImportFrom):self.assertNotIn(node.module,('targets','src.policies','data'))
        with patch('src.policies.future_positions',side_effect=AssertionError('oracle called')), patch('src.phase2.targets.next_indices',side_effect=AssertionError('labels called')):
            result=simulate_online(iter([1,2,3,1,4]),iter('RWRWR'),2,self.model)
            self.assertEqual(result['total_memory_accesses'],5)

    def test_historical_only_one_pass_stream(self):
        class Stream:
            def __init__(self,values):self.it=iter(values)
            def __iter__(self):return self
            def __next__(self):return next(self.it)
            def __getitem__(self,i):raise AssertionError('Future indexing is forbidden')
        result=simulate_online(Stream([1,2,3,1,4,2]),Stream('RRWWRR'),2,self.model)
        self.assertEqual(result['page_hits']+result['page_faults'],6)
        self.assertEqual(result['eviction_inference_calls'],result['page_faults']-2)
        self.assertGreater(result['inference_mean_us'],0)

    def test_victim_is_farthest_predicted_resident(self):
        policy=GRUAI(self.model,2)
        policy.request(1,'R');policy.request(2,'W')
        hit,victim=policy.request(3,'R')
        self.assertFalse(hit);self.assertIn(victim,(1,2));self.assertNotIn(3,policy.last_scores)
        self.assertEqual(policy.last_scores[victim],max(policy.last_scores.values()))

    def test_censored_loss_is_lower_bound(self):
        censored=torch.tensor([True])
        self.assertEqual(loss_function(torch.tensor([7.]),torch.tensor([5.]),censored).item(),0)
        self.assertGreater(loss_function(torch.tensor([3.]),torch.tensor([5.]),censored).item(),0)

    def test_baseline_artifacts_unchanged(self):
        self.assertEqual(verify_baseline(Path(__file__).resolve().parents[2]),23)

    def test_mismatched_streams_fail(self):
        with self.assertRaises(ValueError):simulate_online(iter([1,2]),iter('R'),2,self.model)

if __name__=='__main__':unittest.main()
