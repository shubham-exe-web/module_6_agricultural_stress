"""
Tests for Earth One Module 6 — Global Benchmark Matrix (5 Continents)
"""

import unittest
from src.evaluation.global_benchmark_matrix import GlobalBenchmarkMatrixRunner, TestbedBenchmarkReport


class TestGlobalBenchmarkMatrix(unittest.TestCase):

    def test_global_matrix_execution(self):
        runner = GlobalBenchmarkMatrixRunner(timeline_days=25)
        # Verify 5 continents defined
        self.assertEqual(len(runner.TESTBED_DEFINITIONS), 5)

        continents = [tb["continent"] for tb in runner.TESTBED_DEFINITIONS]
        self.assertIn("North America", continents)
        self.assertIn("South Asia", continents)
        self.assertIn("South America", continents)
        self.assertIn("Southern Europe", continents)
        self.assertIn("Sub-Saharan Africa", continents)

        # Run matrix
        reports = runner.run_full_matrix()
        self.assertEqual(len(reports), 5)

        for rep in reports:
            self.assertTrue(rep.detection_pass)
            self.assertGreaterEqual(rep.detection_auroc, 0.90)
            self.assertGreaterEqual(rep.zero_shot_retention_ratio, 0.85)
            self.assertGreaterEqual(rep.warning_lead_time_days, 5)
            self.assertGreaterEqual(rep.true_positive_warning_rate, 0.80)
            self.assertGreater(rep.carbon_loss_t_c_ha, 0.0)
            self.assertGreater(rep.co2e_loss_t_ha, 0.0)


if __name__ == "__main__":
    unittest.main()
