import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.phase3.config import get_configuration
from src.phase3_5.correlation import correlation_matrices, strong_pairs
from src.phase3_5.data import FEATURE_NAMES, load_training_sample
from src.phase3_5.mutual_information import empirical_mutual_information, mutual_information_table
from src.phase3_5.ranking import build_ranking
from src.phase3_5.redundancy import boundary_examples, working_set_equivalent
from src.phase3_5.run_analysis import run


ROOT = Path(__file__).resolve().parents[2]


class Phase35Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gcc, cls.gcc_meta = load_training_sample(ROOT, "GCC", 500, 77)
        cls.swim, cls.swim_meta = load_training_sample(ROOT, "SWIM", 500, 77)

    def test_training_only_data_access(self):
        self.assertEqual(self.gcc_meta["split"], "train")
        self.assertLessEqual(self.gcc_meta["source_step_max"], 700000)
        self.assertNotIn("validation", self.gcc_meta["input"])
        self.assertNotIn("test", self.gcc_meta["input"])

    def test_target_alignment(self):
        np.testing.assert_allclose(self.gcc.target_log, np.log1p(self.gcc.target_distance), rtol=1e-6)

    def test_reproducible_sampling(self):
        second, meta = load_training_sample(ROOT, "GCC", 500, 77)
        pd.testing.assert_frame_equal(self.gcc, second)
        self.assertEqual(self.gcc_meta, meta)

    def test_schema_consistency(self):
        config = get_configuration("E3")
        self.assertEqual(len(FEATURE_NAMES), config.event_dimension + config.query_dimension)

    def test_correlation_and_constant_handling(self):
        frame = self.gcc.copy(); frame[FEATURE_NAMES[0]] = 1.0
        pearson, spearman, constants = correlation_matrices(frame)
        self.assertIn(FEATURE_NAMES[0], constants)
        self.assertTrue(np.isfinite(pearson.to_numpy()).all())
        self.assertTrue(np.isfinite(spearman.to_numpy()).all())

    def test_strong_pair_threshold(self):
        pearson, _, _ = correlation_matrices(self.gcc)
        self.assertTrue(all(row["absolute_coefficient"] >= .8 for row in strong_pairs(pearson, .8)))

    def test_mutual_information_regression_estimator(self):
        table = mutual_information_table(self.gcc, 8)
        self.assertEqual(set(table.feature), set(FEATURE_NAMES))
        self.assertTrue((table.mutual_information_nats >= 0).all())
        self.assertTrue(table.target_estimator.str.contains("continuous_target").all())

    def test_mutual_information_known_dependence(self):
        x = np.tile(np.arange(4), 100)
        self.assertGreater(empirical_mutual_information(x, x), empirical_mutual_information(x, np.zeros_like(x)))

    def test_exact_redundancy_real_workloads(self):
        self.assertTrue(working_set_equivalent(self.gcc))
        self.assertTrue(working_set_equivalent(self.swim))

    def test_working_set_boundaries(self):
        rows = boundary_examples()
        self.assertTrue(all(row["equivalent"] for row in rows))
        self.assertEqual(rows[-2]["working_set_membership"], 0.0)

    def test_no_future_reference_interface(self):
        import inspect
        from src.phase3_5 import data
        source = inspect.getsource(data)
        self.assertNotIn("next_indices", source)
        self.assertNotIn("future_positions", source)

    def test_original_phase3_compatibility(self):
        self.assertEqual(get_configuration("E3").event_dimension, 7)
        self.assertEqual(get_configuration("E3").query_dimension, 9)

    def test_deterministic_ranking(self):
        from src.phase3_5.correlation import target_correlations
        mi = {"GCC": mutual_information_table(self.gcc), "SWIM": mutual_information_table(self.swim)}
        corr = {"GCC": target_correlations(self.gcc), "SWIM": target_correlations(self.swim)}
        constants = {"GCC": [], "SWIM": []}
        pd.testing.assert_frame_equal(build_ranking(mi, corr, constants), build_ranking(mi, corr, constants))

    def test_output_reproducibility(self):
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            run(ROOT, Path(first), sample_size=200, seed=19)
            run(ROOT, Path(second), sample_size=200, seed=19)
            names = ["gcc_correlation.csv", "swim_correlation.csv", "gcc_mutual_information.csv",
                     "swim_mutual_information.csv", "feature_redundancy.csv", "feature_ranking.csv"]
            for name in names:
                self.assertEqual((Path(first) / name).read_bytes(), (Path(second) / name).read_bytes())

    def test_protected_artifact_hashes(self):
        expected = {
            "models/gru_reuse.pt": "89a29a6c58c530e8026b97f92b7119030f8ccded440c224fe1e3786a3dd854fe",
            "models/phase4/gru_e3.pt": "f018cb41a6bc4c2120337e648b36593855f32b23b0e80388748a5b01dd18fea3",
            "src/phase3/features.py": "1dcca84c4ca653510b919414d663fef7b2bfb08c358ec6cffb7f09b3da4a12af",
            "results/phase4/validation_comparison.csv": "b21eedc8d8675d806429c85d208dc3e84fc4ca7821e9b9dfc6b8323d0c2d8458",
        }
        for relative, digest in expected.items():
            actual = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
            self.assertEqual(actual, digest)


if __name__ == "__main__":
    unittest.main()
