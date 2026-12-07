"""
Earth One — Module 6 Automated Test Suite
Unit Tests: Cross-Region Transfer Evaluation & Metrics
"""

import unittest
import numpy as np

from src.evaluation.metrics import EvaluatorMetrics, BenchmarkResult
from src.evaluation.benchmark_runner import CrossRegionTransferBenchmark, TransferExperimentSummary


class TestEvaluation(unittest.TestCase):

    def test_metrics_perfect_separation(self):
        """Verify metric calculations on clear separation."""
        y_true = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
        y_prob = np.array([0.1, 0.15, 0.2, 0.1, 0.25, 0.8, 0.85, 0.9, 0.95, 0.75])

        res: BenchmarkResult = EvaluatorMetrics.compute_metrics(y_true, y_prob, "PerfectTest")
        self.assertEqual(res.auroc, 1.0)
        self.assertAlmostEqual(res.auprc, 1.0, places=2)
        self.assertLess(res.brier_score, 0.05)
        self.assertEqual(res.f1_score_optimal, 1.0)

    def test_retention_ratio_calculation(self):
        """Verify Zero-Shot Retention Ratio formula."""
        rr = EvaluatorMetrics.compute_retention_ratio(in_region_auroc=0.92, zero_shot_auroc=0.88)
        self.assertAlmostEqual(rr, 0.88 / 0.92, places=4)
        self.assertGreaterEqual(rr, 0.85)

    def test_bidirectional_transfer_benchmark(self):
        """Verify the full bidirectional zero-shot continental transfer benchmark."""
        benchmark = CrossRegionTransferBenchmark(timeline_days=30)
        summary1, summary2 = benchmark.run_bidirectional_benchmark(target_retention=0.85)

        # Run 1: US -> IGP
        self.assertGreater(summary1.in_region_result.auroc, 0.80)
        self.assertGreater(summary1.zero_shot_result.auroc, 0.80)
        self.assertGreaterEqual(summary1.retention_ratio, 0.85)
        self.assertTrue(summary1.criterion_met)

        # Run 2: IGP -> US
        self.assertGreater(summary2.in_region_result.auroc, 0.80)
        self.assertGreater(summary2.zero_shot_result.auroc, 0.80)
        self.assertGreaterEqual(summary2.retention_ratio, 0.85)
        self.assertTrue(summary2.criterion_met)


if __name__ == "__main__":
    unittest.main()
