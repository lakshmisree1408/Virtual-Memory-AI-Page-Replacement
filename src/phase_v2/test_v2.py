import hashlib,unittest
from pathlib import Path
from src.phase2.train import INPUTS,load_arrays
from .train_v2 import pair_indices

ROOT=Path(__file__).resolve().parents[2]
class V2SafetyTests(unittest.TestCase):
    def test_original_model_checksum_frozen(self):
        self.assertEqual(hashlib.sha256((ROOT/'models/gru_reuse.pt').read_bytes()).hexdigest(),'89a29a6c58c530e8026b97f92b7119030f8ccded440c224fe1e3786a3dd854fe')
    def test_target_only_arrays_not_in_inputs(self):
        self.assertEqual(INPUTS,('sequence_ids','sequence_features','candidate_ids','candidate_features'))
        self.assertNotIn('target_log',INPUTS);self.assertNotIn('target_bound',INPUTS)
    def test_ranking_pairs_share_access_group(self):
        a=load_arrays(ROOT/'dataset/phase2/validation_sequences.npz')
        for i,j in pair_indices(a)[:1000]:
            self.assertEqual(int(a['workload'][i]),int(a['workload'][j]));self.assertEqual(int(a['source_step'][i]),int(a['source_step'][j]))
    def test_models_are_separate_files(self):
        self.assertTrue((ROOT/'models/gru_reuse.pt').exists());self.assertTrue((ROOT/'models/gru_reuse_v2.pt').exists())
        self.assertNotEqual((ROOT/'models/gru_reuse.pt').resolve(),(ROOT/'models/gru_reuse_v2.pt').resolve())
