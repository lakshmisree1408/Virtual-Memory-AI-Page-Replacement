import hashlib
from pathlib import Path
import unittest

import pandas as pd

from src.phase4.model import load_candidate
from src.walkthrough import WalkthroughSimulator


ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Stage5IntegrationTests(unittest.TestCase):
    def test_original_checkpoint_is_preserved(self):
        self.assertEqual(sha256(ROOT / 'models/gru_reuse.pt'),
                         '89a29a6c58c530e8026b97f92b7119030f8ccded440c224fe1e3786a3dd854fe')

    def test_e3_checkpoint_is_preserved(self):
        self.assertEqual(sha256(ROOT / 'models/phase4/gru_e3.pt'),
                         'f018cb41a6bc4c2120337e648b36593855f32b23b0e80388748a5b01dd18fea3')

    def test_e3_checkpoint_loads_with_exact_schema(self):
        model, metadata = load_candidate(ROOT / 'models/phase4/gru_e3.pt', 'E3')
        self.assertEqual(model.configuration.identifier, 'E3')
        self.assertEqual(metadata['feature_schema']['event_dimension'], 7)
        self.assertEqual(metadata['feature_schema']['query_dimension'], 9)
        self.assertEqual(metadata['feature_schema']['sequence_length'], 16)

    def test_e3_policy_executes_real_inference(self):
        model, _ = load_candidate(ROOT / 'models/phase4/gru_e3.pt', 'E3')
        sim = WalkthroughSimulator([7, 0, 1, 2], 'RRRR', 3, 'GRU-E3',
                                   enhanced_model=model)
        for _ in range(4):
            event = sim.step()
        self.assertIsNotNone(event.victim)
        self.assertEqual(event.victim, max(event.predicted_next_use,
                                           key=event.predicted_next_use.get))

    def test_six_policy_algorithm_list(self):
        self.assertEqual(WalkthroughSimulator.ALGORITHMS,
                         ('FIFO', 'LRU', 'LFU', 'OPT', 'GRU-AI', 'GRU-E3'))

    def test_heldout_results_are_separate_and_complete(self):
        heldout = pd.read_csv(ROOT / 'results/phase4/heldout_selected_comparison.csv')
        validation = pd.read_csv(ROOT / 'results/phase4/validation_comparison.csv')
        self.assertEqual(set(heldout.split), {'test'})
        self.assertEqual(set(validation.split), {'validation'})
        self.assertEqual(len(heldout[heldout.algorithm == 'E3']), 10)
        self.assertEqual(int(heldout[heldout.algorithm == 'E3'].page_faults.sum()), 202561)
        self.assertEqual(int(heldout[heldout.algorithm == 'GRU-AI'].page_faults.sum()), 218191)
        paired = heldout[heldout.algorithm.isin(['E3', 'GRU-AI'])].pivot(
            index=['dataset', 'frames'], columns='algorithm', values='page_faults')
        self.assertEqual(int((paired.E3 < paired['GRU-AI']).sum()), 9)

    def test_dashboard_uses_verified_files_and_status_labels(self):
        source = (ROOT / 'app/streamlit_app.py').read_text()
        for text in ('results/phase4/validation_comparison.csv',
                     'results/phase4/heldout_selected_comparison.csv',
                     'Original GRU · Accepted default',
                     'Enhanced GRU (E3 — Experimental)'):
            self.assertIn(text, source)

    def test_stage3_feature_definitions_are_preserved(self):
        self.assertEqual(sha256(ROOT / 'src/phase3/config.py'),
                         '88c76751af3f12f5735a3e1212557a7f9bc64d2a2d136e3b33448d477c865d9f')
        self.assertEqual(sha256(ROOT / 'src/phase3/features.py'),
                         '1dcca84c4ca653510b919414d663fef7b2bfb08c358ec6cffb7f09b3da4a12af')

    def test_frozen_result_files_are_preserved(self):
        expected = {
            'results/phase2/ai_comparison.csv': '2fb93cbd02ff00e897f7fc2f1e91001fe05fed14c1b55595ea462baba4e0aeb5',
            'results/phase4/validation_comparison.csv': 'b21eedc8d8675d806429c85d208dc3e84fc4ca7821e9b9dfc6b8323d0c2d8458',
            'results/phase4/heldout_selected_comparison.csv': '06cfa97e9be12141e76c0cc45c132f23407276d5dcc85d48cadd752f246f7074',
        }
        for relative, digest in expected.items():
            with self.subTest(relative=relative):
                self.assertEqual(sha256(ROOT / relative), digest)

    def test_trace_files_are_preserved(self):
        self.assertEqual(sha256(ROOT / 'dataset/gcc.trace'),
                         '7d2a87f2a12b3f6aae1e6164ae31e8dbe44f3e508e23e4be65f2723afb31fcb7')
        self.assertEqual(sha256(ROOT / 'dataset/swim.trace'),
                         '1202a223f9c6cf0f6499ab46212915573976adb9870857ce9f68301344a27a86')


if __name__ == '__main__':
    unittest.main()
