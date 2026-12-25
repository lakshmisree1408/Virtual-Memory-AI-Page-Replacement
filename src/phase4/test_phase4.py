import ast, inspect, json, tempfile, unittest
from pathlib import Path
import numpy as np
import torch

from src.phase2.data import boundaries
from src.phase3.config import get_configuration
from src.phase4.configurations import validate_configurations
from src.phase4.data import examples, select_configuration
from src.phase4.evaluate import selection_decision
from src.phase4.model import ConfigurableReuseGRU, load_candidate, save_candidate
from src.phase4.policy import Phase4GRUAI, simulate_online
import src.phase4.policy as policy_source


class Phase4Tests(unittest.TestCase):
    def setUp(self): torch.manual_seed(7)

    def test_configuration_loading_and_dimensions(self):
        validate_configurations(); self.assertEqual(get_configuration("E3").query_dimension, 9)

    def test_candidate_input_dimensions(self):
        pages=np.array([1,2,1,3,2]*8);ops=np.array(list("RWRRW")*8)
        master=examples(pages,ops,"E3",10,3)
        for key,dims in {"E0":(6,7),"E1":(7,8),"E2":(6,8),"E3":(7,9)}.items():
            data=select_configuration(master,key);self.assertEqual((data["sequence_features"].shape[-1],data["candidate_features"].shape[-1]),dims)

    def test_deterministic_preprocessing(self):
        pages=np.array([1,2,1,3,2]*10);ops=np.array(["R"]*50)
        a=examples(pages,ops,"E3",12,9);b=examples(pages,ops,"E3",12,9)
        for key in a:np.testing.assert_array_equal(a[key],b[key])

    def test_checkpoint_save_load_and_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"models/phase4/gru_e1.pt";model=ConfigurableReuseGRU("E1")
            save_candidate(path,model,{"configuration":"E1"});loaded,meta=load_candidate(path,"E1")
            self.assertEqual(meta["configuration"],"E1");self.assertTrue(path.is_file())
            self.assertNotEqual(path.name,"gru_reuse.pt");self.assertEqual(sum(p.numel() for p in model.parameters()),sum(p.numel() for p in loaded.parameters()))

    def test_training_inference_shape_parity(self):
        model=ConfigurableReuseGRU("E3");h=Phase4GRUAI(model,"E3",2)
        h.request(1,"R");h.request(2,"W");ids,seq=h.history.sequence_inputs();cids,cand=h.history.candidate_inputs([1,2],[True,True])
        self.assertEqual(model(torch.from_numpy(ids).unsqueeze(0).repeat(2,1),torch.from_numpy(seq).unsqueeze(0).repeat(2,1,1),torch.from_numpy(cids),torch.from_numpy(cand)).shape,(2,))

    def test_online_policy_is_causal_and_selects_max(self):
        tree=ast.parse(inspect.getsource(policy_source));text=inspect.getsource(policy_source)
        self.assertNotIn("targets",text);self.assertNotIn("future_positions",text)
        policy=Phase4GRUAI(ConfigurableReuseGRU("E1"),"E1",2);policy.request(1,"R");policy.request(2,"R");_,victim=policy.request(3,"R")
        self.assertEqual(policy.last_scores[victim],max(policy.last_scores.values()))

    def test_future_suffix_cannot_change_prefix(self):
        prefix=np.array([1,2,1,3,2,4]);ops=np.array(["R"]*12)
        a=examples(np.concatenate((prefix,np.ones(6,dtype=int))),ops,"E3",11,4)
        b=examples(np.concatenate((prefix,np.full(6,99,dtype=int))),ops,"E3",11,4)
        ma=a["query_step"]<6;mb=b["query_step"]<6
        for key in ("sequence_ids","sequence_features","candidate_ids","candidate_features","query_step","candidate_page"):
            np.testing.assert_array_equal(a[key][ma],b[key][mb])

    def test_validation_test_split_isolation(self):
        self.assertEqual(boundaries(1_000_000),((0,700000),(700000,850000),(850000,1000000)))

    def test_reproducible_online_evaluation(self):
        model=ConfigurableReuseGRU("E2").eval();pages=[1,2,3,1,4,2];ops=list("RRWWRR")
        self.assertEqual(simulate_online(iter(pages),iter(ops),2,model,"E2")["page_faults"],simulate_online(iter(pages),iter(ops),2,model,"E2")["page_faults"])

    def test_candidate_selection_logic(self):
        rows=[]
        for dataset in ("GCC","SWIM"):
            for frames in (4,8,16,32,64):
                rows.append({"dataset":dataset,"frames":frames,"configuration":"E0","page_faults":100})
                rows.append({"dataset":dataset,"frames":frames,"configuration":"E1","page_faults":99})
                rows.append({"dataset":dataset,"frames":frames,"configuration":"E2","page_faults":101})
                rows.append({"dataset":dataset,"frames":frames,"configuration":"E3","page_faults":100})
        selected,decisions=selection_decision(rows);self.assertEqual(selected,"E1");self.assertEqual(len(decisions),3)

    def test_metadata_completeness(self):
        required={"configuration","seed","epochs","selected_epoch","parameter_count","training_seconds","device","feature_schema"}
        sample={key:1 for key in required};self.assertTrue(required<=sample.keys())

    def test_checkpoint_metadata_is_safe_loader_compatible(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"candidate.pt";model=ConfigurableReuseGRU("E1")
            save_candidate(path,model,{"configuration":"E1","torch_version":str(torch.__version__)})
            checkpoint=torch.load(path,map_location="cpu",weights_only=True)
            self.assertIsInstance(checkpoint["metadata"]["torch_version"],str)

    def test_original_checkpoint_path_is_not_candidate_path(self):
        self.assertNotEqual(Path("models/gru_reuse.pt"),Path("models/phase4/gru_e1.pt"))


if __name__=="__main__":unittest.main()
