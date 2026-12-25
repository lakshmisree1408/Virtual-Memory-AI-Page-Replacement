import inspect,unittest
from src.phase_hybrid.policy import choose_victim
import src.phase_hybrid.policy as policy


class HybridTests(unittest.TestCase):
    def test_agreement_selects_common_victim(self):
        victim,d=choose_victim([1,2],[2.0,9.0],[3,10],.9,.9)
        self.assertEqual(victim,2);self.assertTrue(d["policies_agree"])

    def test_confident_gru_selection(self):
        victim,d=choose_victim([1,2,3],[10.0,2.0,1.0],[8,10,2],.5,.5)
        self.assertEqual(victim,1);self.assertEqual(d["selected_policy"],"GRU")

    def test_low_confidence_falls_back_to_lru(self):
        victim,d=choose_victim([1,2,3],[10.0,9.5,1.0],[2,10,1],.1,.5)
        self.assertEqual(victim,2);self.assertEqual(d["selected_policy"],"LRU")

    def test_recent_gru_candidate_falls_back(self):
        victim,d=choose_victim([1,2,3],[10.0,1.0,0.0],[1,10,5],.2,.75)
        self.assertEqual(victim,2)

    def test_policy_source_has_no_oracle_or_label_import(self):
        source=inspect.getsource(policy)
        self.assertNotIn("src.policies",source)
        self.assertNotIn("src.phase2.targets",source)


if __name__=="__main__":unittest.main()

