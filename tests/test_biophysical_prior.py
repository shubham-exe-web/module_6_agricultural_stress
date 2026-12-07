"""
Earth One — Module 6 Automated Test Suite
Unit Tests: Reduced Biophysical Prior Engine
"""

import unittest
from datetime import date
import numpy as np

from src.biophysical_prior.penman_monteith import FAO56PenmanMonteith, PenmanMonteithResult
from src.biophysical_prior.crop_coefficients import CropCoefficientModel, CROP_KC_PROFILES
from src.biophysical_prior.water_balance import DailyRootZoneWaterBalance, SoilWaterState
from src.biophysical_prior.biophysical_expectation import (
    BiophysicalExpectationEngine,
    BiophysicalExpectationRecord,
    AnomalyInnovationVector,
)
from src.harmonization.grid import GASSLGridDef
from src.harmonization.temporal import DailyTimeline
from src.phenology.stage import CropCalendarPrior
from src.ingestion.testbed_pipeline import UnifiedTestbedPipeline


class TestBiophysicalPrior(unittest.TestCase):

    def test_penman_monteith_summer_conditions(self):
        """Verify FAO-56 ET0 calculation under typical summer conditions."""
        res: PenmanMonteithResult = FAO56PenmanMonteith.compute_et0(
            t2m_max_k=305.15,          # 32°C
            t2m_min_k=291.15,          # 18°C
            solar_radiation_mj=22.0,   # 22 MJ/m^2/day
            vpd_kpa=2.2,               # 2.2 kPa
            wind_speed_2m=2.0,
            elevation_m=300.0,
        )
        self.assertGreater(res.et0_mm_day, 4.0)
        self.assertLess(res.et0_mm_day, 8.0)
        self.assertGreater(res.rn_net_radiation_mj, 10.0)
        self.assertGreater(res.delta_slope_kpa, 0.10)
        self.assertGreater(res.gamma_psychrometric, 0.05)

    def test_penman_monteith_winter_conditions(self):
        """Verify FAO-56 ET0 calculation under cool winter conditions."""
        res: PenmanMonteithResult = FAO56PenmanMonteith.compute_et0(
            t2m_max_k=278.15,          # 5°C
            t2m_min_k=271.15,          # -2°C
            solar_radiation_mj=8.0,    # 8 MJ/m^2/day
            vpd_kpa=0.4,               # 0.4 kPa
            wind_speed_2m=2.0,
            elevation_m=300.0,
        )
        self.assertGreater(res.et0_mm_day, 0.5)
        self.assertLess(res.et0_mm_day, 2.5)

    def test_crop_coefficient_curve(self):
        """Verify Kc(Phi) trajectory along the phenological progress axis."""
        # Out of season
        kc_out = CropCoefficientModel.get_kc(phi=0.0, is_in_season=False)
        self.assertAlmostEqual(kc_out, 0.15, places=2)

        # SOS (Phi = 0.0)
        kc_sos = CropCoefficientModel.get_kc(phi=0.01, is_in_season=True)
        self.assertAlmostEqual(kc_sos, 0.30, delta=0.05)

        # Peak (Phi = 0.5)
        kc_peak = CropCoefficientModel.get_kc(phi=0.5, is_in_season=True)
        self.assertAlmostEqual(kc_peak, 1.15, delta=0.05)

        # EOS (Phi = 0.99)
        kc_eos = CropCoefficientModel.get_kc(phi=0.99, is_in_season=True)
        self.assertAlmostEqual(kc_eos, 0.40, delta=0.05)

    def test_daily_root_zone_water_balance_depletion(self):
        """Verify soil water depletion and stress scaling Ks under drydown."""
        wb = DailyRootZoneWaterBalance(
            awc_mm=160.0,
            root_depth_m=1.0,
            depletion_fraction_p=0.50,
            initial_saturation=0.80,  # 128 mm available
        )
        # Day 1: No rain, ETc = 5.0 mm -> well-watered, Ks = 1.0
        s1: SoilWaterState = wb.step(precipitation_mm=0.0, et_potential_mm=5.0)
        self.assertEqual(s1.ks_stress_coefficient, 1.0)
        self.assertEqual(s1.et_actual_mm, 5.0)

        # Simulate prolonged 30-day drought with high demand ETc = 6.0 mm/day
        for _ in range(25):
            s = wb.step(precipitation_mm=0.0, et_potential_mm=6.0)

        # After 25 days of zero rain and 6mm/day demand, soil must be heavily depleted
        self.assertLess(s.ks_stress_coefficient, 0.5)
        self.assertLess(s.et_actual_mm, s.et_potential_mm)
        self.assertGreater(s.water_deficit_mm, 100.0)

        # Heavy rainstorm recharges soil
        s_rain = wb.step(precipitation_mm=80.0, et_potential_mm=2.0)
        self.assertGreater(s_rain.ks_stress_coefficient, 0.85)

    def test_biophysical_expectation_engine(self):
        """Verify expected physical trajectory generation and innovation extraction."""
        engine = BiophysicalExpectationEngine(
            awc_mm=180.0,
            crop_type="maize",
            lai_max=4.5,
        )
        # Mid-season peak, well-watered
        exp_rec = engine.compute_daily_expectation(
            t2m_max_k=304.0,
            t2m_min_k=292.0,
            solar_radiation_mj=24.0,
            vpd_kpa=1.8,
            precipitation_mm=10.0,
            phi=0.5,
            is_in_season=True,
        )
        self.assertGreater(exp_rec.lai_expected, 3.0)
        self.assertGreater(exp_rec.nirv_expected, 0.25)
        self.assertGreater(exp_rec.ndre_expected, 0.45)
        self.assertLess(exp_rec.delta_t_expected, 0.0)  # Transpirational cooling active
        self.assertEqual(exp_rec.ks_stress, 1.0)

        # Observed satellite state with lower NIRv and canopy heating
        innovations = engine.extract_innovations(
            observed_nirv=0.18,        # Deficit
            observed_ndre=0.35,        # Deficit
            observed_ndwi=0.05,
            observed_delta_t=2.5,      # Stomatal shutdown heating
            observed_gamma0_vh=-17.0,
            expectation=exp_rec,
        )
        self.assertLess(innovations.nirv_innovation, 0.0)
        self.assertLess(innovations.ndre_innovation, 0.0)
        self.assertGreater(innovations.delta_t_innovation, 0.0)

    def test_process_state_cube_integration(self):
        """Verify integration of BiophysicalExpectationEngine with AgriStateCube."""
        timeline = DailyTimeline(start_date=date(2025, 7, 1), end_date=date(2025, 7, 10))
        grid = GASSLGridDef(min_lat=41.15, max_lat=41.20, min_lon=-96.50, max_lon=-96.45)
        cal = CropCalendarPrior(sos_doy=120, pos_doy=200, eos_doy=285)

        pipeline = UnifiedTestbedPipeline("TEST-INTEG", grid, timeline)
        records = pipeline.generate_simulated_stream(41.175, -96.475, cal)
        cube, _ = pipeline.run_pipeline(records)

        engine = BiophysicalExpectationEngine(awc_mm=180.0, crop_type="maize")
        r, c = grid.coord_to_pixel(41.175, -96.475)
        expectations, innovations = engine.process_state_cube_pixel(cube, r, c)

        self.assertEqual(len(expectations), 10)
        self.assertEqual(len(innovations), 10)
        for exp in expectations:
            self.assertGreaterEqual(exp.ks_stress, 0.0)
            self.assertLessEqual(exp.ks_stress, 1.0)
            self.assertGreater(exp.et0_mm, 0.0)


if __name__ == "__main__":
    unittest.main()
