import unittest
import numpy as np

from src.phase2.features import History, scaled
from src.phase3.config import CONFIGURATIONS, MEAN_REUSE, WORKING_SET, get_configuration
from src.phase3.features import Phase3History, assert_phase2_compatibility


class Phase3FeatureTests(unittest.TestCase):
    def test_first_access_has_empty_reuse_history(self):
        h = Phase3History("E1")
        raw = h.observe(7, "R")
        self.assertEqual(raw[-1], 0.0)
        self.assertEqual(h.completed_reuse_count[7], 0)

    def test_repeated_access_running_mean(self):
        h = Phase3History("E1")
        h.observe(5, "R"); h.observe(8, "R"); h.observe(5, "W")
        h.observe(9, "R"); h.observe(9, "R"); h.observe(10, "R"); raw = h.observe(5, "R")
        self.assertEqual(h.completed_reuse_count[5], 2)
        self.assertEqual(raw[-1], 3.0)  # completed gaps 2 and 4

    def test_alternating_pages(self):
        h = Phase3History("E1")
        for page in [1, 2, 1, 2, 1]: h.observe(page, "R")
        self.assertEqual(h.mean_completed_reuse_interval(1), 2)
        self.assertEqual(h.mean_completed_reuse_interval(2), 2)

    def test_long_gap_is_stable_and_scaled(self):
        h = Phase3History("E1"); h.observe(1, "R")
        for _ in range(1000): h.observe(2, "R")
        h.observe(1, "R")
        _, candidate = h.candidate_inputs([1], [True])
        self.assertAlmostEqual(candidate[0, -1], scaled(1001), places=6)
        self.assertTrue(np.isfinite(candidate).all())

    def test_working_set_window_boundary(self):
        h = Phase3History("E2"); h.observe(1, "R")
        for _ in range(63): h.observe(2, "R")
        _, before = h.candidate_inputs([1], [True])
        self.assertEqual(before[0, -1], 1)
        h.observe(2, "R")
        _, after = h.candidate_inputs([1], [True])
        self.assertEqual(after[0, -1], 0)

    def test_working_set_is_recent_frequency_indicator(self):
        h = Phase3History("E2")
        for page in [1, 2, 3, 2]: h.observe(page, "R")
        _, features = h.candidate_inputs([1, 2, 3], [True, True, True])
        for page, row in zip([1, 2, 3], features):
            self.assertEqual(row[-1], float(h.window_count[page] > 0))
            self.assertEqual(row[-1], float(row[2] > 0))

    def test_no_future_suffix_leakage(self):
        prefix = [(1, "R"), (2, "W"), (1, "R"), (3, "R")]
        def features(suffix):
            h = Phase3History("E3"); output = []
            for page, op in prefix + suffix:
                h.observe(page, op)
                ids, seq = h.sequence_inputs(); cids, cand = h.candidate_inputs(list(h.last), [True] * len(h.last))
                output.append((ids.copy(), seq.copy(), cids.copy(), cand.copy()))
            return output[:len(prefix)]
        left = features([(1, "R")]); right = features([(99, "W"), (99, "W")])
        for a, b in zip(left, right):
            for x, y in zip(a, b): np.testing.assert_array_equal(x, y)

    def test_shapes_for_all_configurations(self):
        expected = {"E0": (6, 7), "E1": (7, 8), "E2": (6, 8), "E3": (7, 9)}
        for key, (event_dim, query_dim) in expected.items():
            h = Phase3History(key); h.observe(1, "R")
            self.assertEqual(h.sequence_inputs()[1].shape, (16, event_dim))
            self.assertEqual(h.candidate_inputs([1], [True])[1].shape, (1, query_dim))

    def test_deterministic_feature_ordering(self):
        self.assertEqual(CONFIGURATIONS["E3"].event_features[-1], MEAN_REUSE)
        self.assertEqual(CONFIGURATIONS["E3"].query_features[-2:], (MEAN_REUSE, WORKING_SET))
        self.assertEqual(get_configuration("e3"), CONFIGURATIONS["E3"])

    def test_training_inference_parity_from_identical_prefix(self):
        a = Phase3History("E3"); b = Phase3History("E3")
        for page, op in [(4, "R"), (8, "W"), (4, "R"), (9, "R")]:
            a.observe(page, op); b.observe(page, op)
        for x, y in zip(a.sequence_inputs(), b.sequence_inputs()): np.testing.assert_array_equal(x, y)
        for x, y in zip(a.candidate_inputs([4, 8], [True, False]), b.candidate_inputs([4, 8], [True, False])):
            np.testing.assert_array_equal(x, y)

    def test_e0_bitwise_phase2_compatibility(self):
        base = History(); phase3 = Phase3History("E0")
        for page, op in [(1, "R"), (2, "W"), (1, "R")]: base.observe(page, op); phase3.observe(page, op)
        for x, y in zip(base.sequence_inputs(), phase3.sequence_inputs()): np.testing.assert_array_equal(x, y)
        for x, y in zip(base.candidate_inputs([1, 2], [True, False]), phase3.candidate_inputs([1, 2], [True, False])):
            np.testing.assert_array_equal(x, y)
        assert_phase2_compatibility()

    def test_invalid_configuration_and_operation(self):
        with self.assertRaises(ValueError): Phase3History("unknown")
        with self.assertRaises(ValueError): Phase3History("E1").observe(1, "X")


if __name__ == "__main__":
    unittest.main()
