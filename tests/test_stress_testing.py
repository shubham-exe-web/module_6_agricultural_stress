"""
Tests for Earth One Module 6 — Adversarial Stress Testing & Failure Mode Analysis
"""

import unittest
from src.evaluation.stress_testing import AdversarialStressTester, StressTestResult


class TestAdversarialStress(unittest.TestCase):

    def setUp(self):
        self.tester = AdversarialStressTester()

    def test_persistent_cloud_occlusion(self):
        res = self.tester.test_persistent_cloud_occlusion()
        self.assertTrue(res.test_passed)
        self.assertGreaterEqual(res.detection_auroc, 0.85)
        self.assertLessEqual(res.false_positive_rate, 0.10)

    def test_thermal_lst_blackout(self):
        res = self.tester.test_thermal_lst_blackout()
        self.assertTrue(res.test_passed)
        self.assertGreaterEqual(res.detection_auroc, 0.90)

    def test_edaphic_extreme_sand(self):
        res = self.tester.test_edaphic_extreme_coarse_sand()
        self.assertTrue(res.test_passed)

    def test_monotonic_escalation(self):
        res = self.tester.test_monotonic_severity_escalation()
        self.assertTrue(res.test_passed)

    def test_run_all_stress_tests(self):
        results = self.tester.run_all_stress_tests()
        self.assertEqual(len(results), 4)
        for r in results:
            self.assertTrue(r.test_passed)


if __name__ == "__main__":
    unittest.main()
