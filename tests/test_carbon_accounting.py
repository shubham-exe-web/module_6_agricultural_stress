"""
Tests for Earth One Module 6 — Paper 6.5 Carbon/GHG Accounting & Ledger Integration
"""

import unittest
import numpy as np
import tempfile
import os
import json

from src.carbon_accounting.gpp_model import (
    CropPhotosyntheticType,
    DailyGPPResult,
    BiophysicalGPPModel,
)
from src.carbon_accounting.uncertainty_propagator import (
    CarbonUncertaintyBounds,
    CarbonUncertaintyPropagator,
)
from src.carbon_accounting.carbon_ledger import (
    LedgerEntry,
    AgriculturalStressLedger,
)
from src.attribution.attribution_engine import (
    AttributionVector,
    StressDriver,
)


class TestCarbonAccounting(unittest.TestCase):

    def setUp(self):
        self.maize_model = BiophysicalGPPModel.from_crop_name("maize")
        self.rice_model = BiophysicalGPPModel.from_crop_name("rice")

    def test_gpp_model_unstressed_baseline(self):
        res = self.maize_model.compute_daily_gpp(
            solar_rad_mj=22.0,
            t_mean_c=26.0,
            vpd_kpa=1.2,
            ks_stress=1.0,
            nirv_obs=0.35,
            stress_severity=0.0,
        )
        self.assertGreater(res.gpp_potential_g_c_m2, 10.0)
        self.assertAlmostEqual(res.gpp_actual_g_c_m2, res.gpp_potential_g_c_m2, places=3)
        self.assertAlmostEqual(res.delta_gpp_deficit_g_c_m2, 0.0, places=3)
        self.assertAlmostEqual(res.co2e_loss_kg_ha, 0.0, places=3)

    def test_gpp_model_severe_stress_depression(self):
        res = self.maize_model.compute_daily_gpp(
            solar_rad_mj=24.0,
            t_mean_c=34.0,
            vpd_kpa=3.2,
            ks_stress=0.25,
            nirv_obs=0.22,
            stress_severity=0.75,
        )
        self.assertGreater(res.delta_gpp_deficit_g_c_m2, 2.5)
        self.assertGreater(res.co2e_loss_kg_ha, 100.0)
        # Check stoichiometric consistency
        expected_co2e = res.carbon_deficit_kg_c_ha * (44.01 / 12.011)
        self.assertAlmostEqual(res.co2e_loss_kg_ha, expected_co2e, places=2)

    def test_c4_vs_c3_productivity(self):
        # Under same radiation, C4 maize should have higher potential GPP than C3 rice
        res_c4 = self.maize_model.compute_daily_gpp(
            solar_rad_mj=25.0, t_mean_c=26.0, vpd_kpa=1.0, ks_stress=1.0, nirv_obs=0.35
        )
        res_c3 = self.rice_model.compute_daily_gpp(
            solar_rad_mj=25.0, t_mean_c=26.0, vpd_kpa=1.0, ks_stress=1.0, nirv_obs=0.35
        )
        self.assertGreater(res_c4.gpp_potential_g_c_m2, res_c3.gpp_potential_g_c_m2)

    def test_uncertainty_propagation_autocorrelation(self):
        daily_losses = np.full(10, 80.0)  # 80 kg C / ha / day for 10 days = 800 kg C = 0.8 t C

        # Zero autocorrelation (naive i.i.d.)
        bounds_iid = CarbonUncertaintyPropagator.propagate_cumulative_loss(
            daily_losses, base_fractional_error=0.15, temporal_autocorr_rho=0.0
        )
        # Realistic autocorrelation (rho = 0.6)
        bounds_corr = CarbonUncertaintyPropagator.propagate_cumulative_loss(
            daily_losses, base_fractional_error=0.15, temporal_autocorr_rho=0.6
        )

        self.assertAlmostEqual(bounds_iid.mean_carbon_loss_t_c_ha, 0.8, places=3)
        self.assertAlmostEqual(bounds_corr.mean_carbon_loss_t_c_ha, 0.8, places=3)

        # Correlated errors must produce wider, more conservative uncertainty bounds
        self.assertGreater(bounds_corr.std_carbon_loss_t_c_ha, bounds_iid.std_carbon_loss_t_c_ha)
        self.assertLess(bounds_corr.ci_90_lower_t_c_ha, bounds_iid.ci_90_lower_t_c_ha)
        self.assertGreater(bounds_corr.ci_90_upper_t_c_ha, bounds_iid.ci_90_upper_t_c_ha)

    def test_ledger_record_and_export(self):
        ledger = AgriculturalStressLedger("Test_GASSL_Ledger")

        dummy_attr = AttributionVector(
            p_water=0.85,
            p_heat=0.15,
            p_compound=0.0,
            p_excess_water=0.0,
            p_radiation=0.0,
            p_biotic_nutrient=0.0,
            primary_driver=StressDriver.WATER_DEFICIT,
            driver_confidence=0.88,
        )
        dummy_bounds = CarbonUncertaintyBounds(
            mean_carbon_loss_t_c_ha=0.65,
            std_carbon_loss_t_c_ha=0.10,
            ci_90_lower_t_c_ha=0.485,
            ci_90_upper_t_c_ha=0.815,
            mean_co2e_loss_t_ha=2.38,
            ci_90_lower_co2e_t_ha=1.78,
            ci_90_upper_co2e_t_ha=2.98,
            relative_uncertainty_pct=15.4,
        )

        entry = ledger.record_event(
            testbed_id="TB-01-US-MIDWEST",
            lat=41.175,
            lon=-96.475,
            crop_type="maize",
            event_id="EVT-0001",
            onset_date="2025-07-10",
            peak_date="2025-07-18",
            relief_date="2025-07-24",
            recovery_date="2025-07-30",
            duration_days=14,
            peak_severity=0.82,
            attribution=dummy_attr,
            cumulative_gpp_deficit_g_c_m2=65.0,
            uncertainty_bounds=dummy_bounds,
            yield_loss_pct=6.5,
        )

        self.assertEqual(entry.entry_id, "GASSL-LEDGER-000001")
        self.assertEqual(entry.primary_attribution, "water_deficit")
        self.assertEqual(len(ledger.entries), 1)

        stats = ledger.summary_statistics()
        self.assertEqual(stats["total_events"], 1)
        self.assertAlmostEqual(stats["total_carbon_loss_t_c_ha"], 0.65)

        # Test export
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            temp_path = f.name

        try:
            ledger.export_json(temp_path)
            self.assertTrue(os.path.exists(temp_path))
            with open(temp_path) as fp:
                data = json.load(fp)
            self.assertEqual(len(data["records"]), 1)
            self.assertEqual(data["records"][0]["testbed_id"], "TB-01-US-MIDWEST")
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)


if __name__ == "__main__":
    unittest.main()
