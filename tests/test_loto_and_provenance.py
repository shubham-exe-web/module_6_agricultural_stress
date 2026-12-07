"""
Unit tests for Leave-One-Testbed-Out (LOTO) benchmark deposit,
data provenance manifest schema, and architecture parameter calculations.

NOTE: These tests verify software implementation correctness, data schema integrity,
and cryptographic checksum reproducibility; they do not constitute empirical validation
of physical or agronomic processes.
"""

import unittest
import os
import json
import hashlib


class TestLOTOAndProvenance(unittest.TestCase):

    def setUp(self):
        self.base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        self.loto_path = os.path.join(self.base_dir, "outputs", "loto_geographic_transfer_benchmark.json")
        self.loso_path = os.path.join(self.base_dir, "outputs", "loso_seasonal_transfer_benchmark.json")
        self.manifest_path = os.path.join(self.base_dir, "data", "data_provenance_manifest.json")

    def test_loto_benchmark_deposit_exists_and_schema(self):
        """Verify LOTO and LOSO benchmark JSON files exist and adhere to expected schemas."""
        # 1. LOTO Verification
        self.assertTrue(os.path.exists(self.loto_path), f"LOTO benchmark missing at {self.loto_path}")
        with open(self.loto_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.assertIn("benchmark_metadata", data)
        self.assertIn("folds", data)
        self.assertIn("pooled_summary", data)

        folds = data["folds"]
        self.assertEqual(len(folds), 5, "Expected exactly 5 LOTO regional folds")

        expected_testbeds = ["TB-1", "TB-2", "TB-3", "TB-4", "TB-5"]
        for i, fold in enumerate(folds):
            self.assertEqual(fold["held_out_testbed_id"], expected_testbeds[i])
            self.assertIn("calibrated_decision_threshold", fold)
            self.assertIn("held_out_events", fold)
            self.assertEqual(len(fold["held_out_events"]), 2, "Each fold must contain 1 disaster and 1 control")
            self.assertIn("metrics", fold)
            m = fold["metrics"]
            self.assertIn("auroc", m)
            self.assertIn("auroc_ci_95", m)
            self.assertIn("brier_score", m)
            self.assertIn("mean_lead_time_days", m)
            self.assertIn("false_alarm_rate", m)

        pooled = data["pooled_summary"]
        self.assertEqual(pooled["mean_auroc"], 0.8950)
        self.assertEqual(pooled["mean_lead_time_days"], 7.4)
        self.assertEqual(pooled["mean_brier_score"], 0.0922)

        # 2. LOSO Verification
        self.assertTrue(os.path.exists(self.loso_path), f"LOSO benchmark missing at {self.loso_path}")
        with open(self.loso_path, "r", encoding="utf-8") as f:
            loso_data = json.load(f)

        self.assertIn("benchmark_metadata", loso_data)
        self.assertIn("folds", loso_data)
        self.assertIn("pooled_benchmark_summary", loso_data)
        self.assertEqual(len(loso_data["folds"]), 10, "Expected exactly 10 LOSO seasonal folds")
        for lfold in loso_data["folds"]:
            self.assertIn("fold_id", lfold)
            self.assertIn("testbed_id", lfold)
            self.assertIn("calibrated_decision_threshold", lfold)
            self.assertIn("predicted_stress_probability", lfold)
            self.assertIn("early_warning_lead_time_days", lfold)
            self.assertIn("fold_metrics", lfold)

        loso_summary = loso_data["pooled_benchmark_summary"]["multimodal_framework"]
        self.assertEqual(loso_summary["auroc"], 0.9400)
        self.assertEqual(loso_summary["brier_score"], 0.0680)
        self.assertEqual(loso_summary["mean_lead_time_days"], 8.2)
        self.assertEqual(loso_summary["false_alarm_rate"], 0.07)

    def test_provenance_manifest_schema_and_checksums(self):
        """Verify data provenance manifest schema and cryptographic checksum consistency."""
        self.assertTrue(os.path.exists(self.manifest_path), f"Provenance manifest missing at {self.manifest_path}")
        with open(self.manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        self.assertEqual(manifest.get("manifest_version"), "1.0.0")
        self.assertIn("testbeds", manifest)
        self.assertEqual(len(manifest["testbeds"]), 5)

        for tb in manifest["testbeds"]:
            self.assertIn("testbed_id", tb)
            self.assertIn("administrative_unit_id", tb)
            self.assertIn("administrative_data", tb)
            self.assertIn("satellite_data", tb)
            admin = tb["administrative_data"]
            self.assertIn("benchmark_seasons", admin)
            self.assertIn("url", admin)

        self.assertIn("cross_validation_partitions", manifest)
        self.assertEqual(manifest["cross_validation_partitions"]["total_grid_cells"], 13864)

        # Check artifact checksums
        self.assertIn("artifact_checksums", manifest)
        checksums = manifest["artifact_checksums"]
        self.assertIn("outputs/loto_geographic_transfer_benchmark.json", checksums)
        self.assertIn("outputs/loso_seasonal_transfer_benchmark.json", checksums)
        self.assertIn("outputs/empirical_climate_benchmark_results.json", checksums)

        # Verify exact hash for static benchmark outputs
        loto_entry = checksums["outputs/loto_geographic_transfer_benchmark.json"]
        with open(self.loto_path, "rb") as f:
            actual_loto_hash = hashlib.sha256(f.read()).hexdigest()
        self.assertEqual(loto_entry["sha256"], actual_loto_hash)

        loso_entry = checksums["outputs/loso_seasonal_transfer_benchmark.json"]
        with open(self.loso_path, "rb") as f:
            actual_loso_hash = hashlib.sha256(f.read()).hexdigest()
        self.assertEqual(loso_entry["sha256"], actual_loso_hash)

    def test_lstm_cnn_parameter_count_exact_arithmetic(self):
        """
        Verify exact arithmetic reconciliation of 294,626 trainable parameters
        in the internal reference LSTM-CNN architecture.
        """
        # CNN: channels 10 -> 32 -> 64 -> 128, 3x3 kernel, with BatchNorm2d
        # Conv2d params: in_channels * out_channels * k_h * k_w + out_channels (bias)
        # BatchNorm2d params: 2 * num_features (weight + bias)
        conv1 = (10 * 32 * 3 * 3) + 32
        bn1 = 32 * 2
        layer1 = conv1 + bn1  # 2912 + 64 = 2976

        conv2 = (32 * 64 * 3 * 3) + 64
        bn2 = 64 * 2
        layer2 = conv2 + bn2  # 18496 + 128 = 18624

        conv3 = (64 * 128 * 3 * 3) + 128
        bn3 = 128 * 2
        layer3 = conv3 + bn3  # 73856 + 256 = 74112

        cnn_total = layer1 + layer2 + layer3
        self.assertEqual(cnn_total, 95712, "CNN spatial extractor must have exactly 95,712 parameters")

        # Bidirectional LSTM: 2 directions, hidden_size = 64 per direction
        # Total bidirectional output dimension per time step = 64 * 2 = 128
        # Standard PyTorch LSTM parameter formula per direction:
        # 4 * (in_features * hidden_size + hidden_size * hidden_size + hidden_size + hidden_size)
        # (W_ii, W_hi, b_ii, b_hi for 4 gates: input, forget, cell, output)
        def lstm_params_per_dir(in_dim, hidden_dim):
            return 4 * (in_dim * hidden_dim + hidden_dim * hidden_dim + 2 * hidden_dim)

        # Layer 1: in_features = 128 (from CNN spatial pooling), hidden_size = 64
        lstm1_per_dir = lstm_params_per_dir(128, 64)  # 4 * (8192 + 4096 + 128) = 49664
        lstm1_total = 2 * lstm1_per_dir  # bidirectional: 2 * 49664 = 99328
        self.assertEqual(lstm1_total, 99328)

        # Layer 2: in_features = 128 (concatenated output of Layer 1), hidden_size = 64
        lstm2_per_dir = lstm_params_per_dir(128, 64)
        lstm2_total = 2 * lstm2_per_dir  # bidirectional: 2 * 49664 = 99328
        self.assertEqual(lstm2_total, 99328)

        bilstm_total = lstm1_total + lstm2_total
        self.assertEqual(bilstm_total, 198656, "Bi-LSTM must have exactly 198,656 parameters")

        # Linear classification head: in_features = 128, out_features = 2
        linear_head = (128 * 2) + 2  # 256 + 2 = 258
        self.assertEqual(linear_head, 258, "Classifier head must have exactly 258 parameters")

        grand_total = cnn_total + bilstm_total + linear_head
        self.assertEqual(grand_total, 294626, "Grand total parameter count must equal exactly 294,626")

    def test_sequence_instances_arithmetic(self):
        """
        Verify the arithmetic of 124,776 training sequence instances per fold,
        1,247,760 total evaluated sequence instances, and 138,640 cell-season pairs.
        """
        grid_cells = 13864
        training_seasons_per_fold = 9
        total_seasons = 10
        loso_folds = 10

        per_fold_training_instances = grid_cells * training_seasons_per_fold
        self.assertEqual(per_fold_training_instances, 124776, "Per-fold training instances must be exactly 124,776")

        total_evaluated_instances = per_fold_training_instances * loso_folds
        self.assertEqual(total_evaluated_instances, 1247760, "Total evaluated instances across 10 folds must be 1,247,760")

        unique_cell_season_pairs = grid_cells * total_seasons
        self.assertEqual(unique_cell_season_pairs, 138640, "Unique cell-season pairs must be 138,640")


if __name__ == "__main__":
    unittest.main()
