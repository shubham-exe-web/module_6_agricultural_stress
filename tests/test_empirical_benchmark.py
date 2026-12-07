"""
Tests for Earth One Module 6 — Empirical Yield Benchmark & Operational Baseline Comparison
"""

import unittest
from src.validation.empirical_yield_benchmark import (
    EmpiricalYieldValidator,
    HistoricalClimateEvent,
    BaselineComparisonMetrics,
    SensorAblationResult,
)


class TestEmpiricalYieldValidation(unittest.TestCase):

    def test_historical_dataset_completeness(self):
        events = EmpiricalYieldValidator.HISTORICAL_EVENTS
        self.assertEqual(len(events), 10)

        # 5 real disasters + 5 control years
        failures = [e for e in events if e.is_yield_failure]
        controls = [e for e in events if not e.is_yield_failure]
        self.assertEqual(len(failures), 5)
        self.assertEqual(len(controls), 5)

        continents = set(e.continent for e in events)
        self.assertEqual(len(continents), 5)
        self.assertIn("North America", continents)
        self.assertIn("South Asia", continents)
        self.assertIn("South America", continents)
        self.assertIn("Southern Europe", continents)
        self.assertIn("Sub-Saharan Africa", continents)

    def test_baseline_comparison(self):
        baselines = EmpiricalYieldValidator.evaluate_operational_baselines()
        self.assertEqual(len(baselines), 8)

        # Find Earth One model
        earth_one = next(m for m in baselines if "Earth One" in m.model_name)
        vci = next(m for m in baselines if "VCI" in m.model_name)
        tci = next(m for m in baselines if "TCI" in m.model_name)

        # Earth One must outperform traditional operational indices
        self.assertGreaterEqual(earth_one.auroc, 0.95)
        self.assertGreater(earth_one.auroc, vci.auroc)
        self.assertGreater(earth_one.auroc, tci.auroc)

        # Lead time advantage (10 days vs <= 4 days)
        self.assertEqual(earth_one.mean_lead_time_days, 10)
        self.assertLessEqual(vci.mean_lead_time_days, 2)
        self.assertLessEqual(tci.mean_lead_time_days, 4)

        # Cloud resilience (0.98 vs ~0.52 for VCI)
        self.assertGreater(earth_one.cloud_resilience_auroc, 0.90)
        self.assertLess(vci.cloud_resilience_auroc, 0.65)

    def test_sensor_ablation(self):
        ablations = EmpiricalYieldValidator.evaluate_sensor_ablation()
        self.assertEqual(len(ablations), 4)

        opt_only = ablations[0]
        opt_thermal = ablations[1]
        full_prior = ablations[3]

        # Monotonic lead time progression
        self.assertEqual(opt_only.mean_warning_lead_time_days, 2)
        self.assertEqual(opt_thermal.mean_warning_lead_time_days, 5)
        self.assertEqual(full_prior.mean_warning_lead_time_days, 10)
        self.assertEqual(full_prior.lead_time_gain_days, 8)

        # AUROC gain
        self.assertGreaterEqual(full_prior.auroc, opt_only.auroc)


if __name__ == "__main__":
    unittest.main()
