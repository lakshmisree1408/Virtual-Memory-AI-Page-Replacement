import unittest
from unittest.mock import patch

import torch

from src.walkthrough import PlaybackController, WalkthroughSimulator


class CandidateIdModel(torch.nn.Module):
    """Test model: larger page token always receives the larger eviction score."""
    def eval(self):
        return self

    def encode(self, sequence_ids, sequence_features):
        return torch.zeros((sequence_ids.shape[0], 1))

    def score(self, state, candidate_ids, candidate_features):
        return candidate_ids.float()


class WalkthroughTests(unittest.TestCase):
    def test_fifo_victim(self):
        sim = WalkthroughSimulator([1, 2, 3], frames=2, algorithm='FIFO')
        sim.step(); sim.step(); event = sim.step()
        self.assertEqual(event.victim, 1)
        self.assertEqual(event.frames, (2, 3))

    def test_lru_victim(self):
        sim = WalkthroughSimulator([1, 2, 1, 3], frames=2, algorithm='LRU')
        for _ in range(3): sim.step()
        event = sim.step()
        self.assertEqual(event.victim, 2)

    def test_lfu_victim_and_tie_break(self):
        sim = WalkthroughSimulator([1, 2, 1, 3], frames=2, algorithm='LFU')
        for _ in range(3): sim.step()
        self.assertEqual(sim.step().victim, 2)

    def test_opt_uses_complete_sequence(self):
        sim = WalkthroughSimulator([1, 2, 3, 1, 2], frames=2, algorithm='OPT')
        sim.step(); sim.step(); event = sim.step()
        self.assertEqual(event.victim, 2)
        self.assertEqual(event.frames, (1, 3))

    def test_opt_never_used_again_has_max_priority(self):
        sim = WalkthroughSimulator([1, 2, 3, 1], frames=2, algorithm='OPT')
        sim.step(); sim.step(); self.assertEqual(sim.step().victim, 2)

    def test_gru_selects_largest_real_model_score(self):
        sim = WalkthroughSimulator([1, 2, 3], operations='RRR', frames=2,
                                   algorithm='GRU-AI', model=CandidateIdModel())
        sim.step(); sim.step(); event = sim.step()
        self.assertEqual(event.victim, 2)
        self.assertEqual(max(event.predicted_next_use, key=event.predicted_next_use.get), 2)

    def test_enhanced_gru_selects_largest_real_model_score(self):
        sim = WalkthroughSimulator([1, 2, 3], operations='RRR', frames=2,
                                   algorithm='GRU-E3', enhanced_model=CandidateIdModel())
        sim.step(); sim.step(); event = sim.step()
        self.assertEqual(event.victim, 2)
        self.assertEqual(max(event.predicted_next_use, key=event.predicted_next_use.get), 2)

    def test_enhanced_gru_requires_checkpoint(self):
        with self.assertRaisesRegex(ValueError, 'frozen experimental E3 model'):
            WalkthroughSimulator([1], frames=1, algorithm='GRU-E3')

    def test_current_event_in_cumulative_statistics(self):
        sim = WalkthroughSimulator([1, 1, 2], frames=1, algorithm='FIFO')
        first = sim.step(); second = sim.step(); third = sim.step()
        self.assertEqual((first.hits, first.faults), (0, 1))
        self.assertEqual((second.hits, second.faults), (1, 1))
        self.assertEqual((third.hits, third.faults), (1, 2))
        self.assertEqual(third.hits + third.faults, third.step)
        self.assertAlmostEqual(third.hit_rate, 1/3)
        self.assertAlmostEqual(third.page_fault_rate, 2/3)

    def test_step_reset_and_playback_transitions(self):
        controller = PlaybackController(WalkthroughSimulator([1, 2], frames=1))
        self.assertEqual(controller.step().step, 1)
        self.assertFalse(controller.running)
        controller.run(); self.assertTrue(controller.running)
        self.assertEqual(controller.tick().step, 2)
        self.assertFalse(controller.running)
        controller.reset(); self.assertEqual(controller.simulator.index, 0)
        self.assertEqual(controller.simulator.hits, 0)
        self.assertEqual(controller.simulator.faults, 0)

    def test_gru_path_does_not_call_future_or_target_helpers(self):
        with patch('src.policies.future_positions', side_effect=AssertionError('future used')), \
             patch('src.phase2.targets.next_indices', side_effect=AssertionError('target used')):
            sim = WalkthroughSimulator([1, 2, 3], operations='RWR', frames=2,
                                       algorithm='GRU-AI', model=CandidateIdModel())
            sim.step(); sim.step(); sim.step()


if __name__ == '__main__':
    unittest.main()
