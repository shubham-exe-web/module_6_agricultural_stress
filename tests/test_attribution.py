"""
Tests for Earth One Module 6 — Paper 6.3 Probabilistic Stress Attribution
"""

import unittest
from src.stress_model.gasi_estimator import GASITuple, GASIStressClass
from src.stress_model.directional_gating import GatedStressDeficits
from src.attribution.attribution_engine import (
    ProbabilisticAttributionEngine,
    StressDriver,
    AttributionVector,
)
from src.attribution.disentanglement import (
    BiophysicalDisentangler,
    FactorDecomposition,
)


class TestStressAttribution(unittest.TestCase):

    def setUp(self):
        self.engine = ProbabilisticAttributionEngine()

        self.stressed_gasi = GASITuple(
            p_stress=0.82,
            s_severity=0.75,
            d_duration_days=6,
            c_confidence=0.92,
            stress_class=GASIStressClass.SEVERE_STRESS,
        )

        self.unstressed_gasi = GASITuple(
            p_stress=0.10,
            s_severity=0.05,
            d_duration_days=0,
            c_confidence=0.95,
            stress_class=GASIStressClass.NORMAL,
        )

    def test_unstressed_attribution_none(self):
        attr = self.engine.attribute_pixel(
            gasi=self.unstressed_gasi,
            t_max_c=28.0,
            t_mean_c=22.0,
            solar_rad_mj=20.0,
            precip_mm=5.0,
            ks_stress=1.0,
            root_zone_storage_mm=120.0,
            awc_mm=180.0,
            vpd_kpa=1.4,
            delta_t_innovation=0.0,
            gamma0_vh_innovation=0.0,
            nirv_innovation=0.0,
            crop_type="maize",
        )
        self.assertEqual(attr.primary_driver, StressDriver.NONE)
        self.assertEqual(attr.p_water, 0.0)
        self.assertEqual(attr.p_heat, 0.0)

    def test_water_deficit_attribution(self):
        attr = self.engine.attribute_pixel(
            gasi=self.stressed_gasi,
            t_max_c=29.0,  # Below Tcrit (35.0)
            t_mean_c=22.0,
            solar_rad_mj=22.0,
            precip_mm=0.0,
            ks_stress=0.20,  # Severe hydraulic depletion
            root_zone_storage_mm=25.0,
            awc_mm=180.0,
            vpd_kpa=2.8,
            delta_t_innovation=1.2,
            gamma0_vh_innovation=-1.8,
            nirv_innovation=-0.14,
            crop_type="maize",
        )
        self.assertEqual(attr.primary_driver, StressDriver.WATER_DEFICIT)
        self.assertGreater(attr.p_water, 0.50)
        self.assertLess(attr.p_heat, 0.20)

    def test_heat_stress_attribution(self):
        attr = self.engine.attribute_pixel(
            gasi=self.stressed_gasi,
            t_max_c=39.5,  # Exceeds Tcrit (35.0 for maize)
            t_mean_c=31.0,
            solar_rad_mj=25.0,
            precip_mm=0.0,
            ks_stress=0.88,  # Good soil moisture
            root_zone_storage_mm=140.0,
            awc_mm=180.0,
            vpd_kpa=2.4,
            delta_t_innovation=4.5,  # Extreme canopy heating
            gamma0_vh_innovation=-0.2,
            nirv_innovation=-0.12,
            crop_type="maize",
        )
        self.assertEqual(attr.primary_driver, StressDriver.HEAT_STRESS)
        self.assertGreater(attr.p_heat, 0.50)
        self.assertLess(attr.p_water, 0.20)

    def test_compound_extreme_attribution(self):
        attr = self.engine.attribute_pixel(
            gasi=self.stressed_gasi,
            t_max_c=40.0,  # Extreme heat
            t_mean_c=32.0,
            solar_rad_mj=26.0,
            precip_mm=0.0,
            ks_stress=0.22,  # Severe drought
            root_zone_storage_mm=20.0,
            awc_mm=180.0,
            vpd_kpa=3.8,
            delta_t_innovation=5.2,
            gamma0_vh_innovation=-2.1,
            nirv_innovation=-0.25,
            crop_type="maize",
        )
        self.assertEqual(attr.primary_driver, StressDriver.COMPOUND_HEAT_WATER)
        self.assertGreater(attr.p_compound, 0.40)

    def test_waterlogging_attribution(self):
        attr = self.engine.attribute_pixel(
            gasi=self.stressed_gasi,
            t_max_c=25.0,
            t_mean_c=20.0,
            solar_rad_mj=14.0,
            precip_mm=75.0,  # Torrential rainfall
            ks_stress=1.0,
            root_zone_storage_mm=195.0,  # Exceeds AWC (saturated)
            awc_mm=180.0,
            vpd_kpa=0.9,
            delta_t_innovation=-1.5,  # Canopy cooler than air
            gamma0_vh_innovation=1.5,
            nirv_innovation=-0.18,  # Root anoxia causing chlorosis
            crop_type="rice",
        )
        self.assertEqual(attr.primary_driver, StressDriver.WATERLOGGING)
        self.assertGreater(attr.p_excess_water, 0.50)

    def test_radiation_deficit_attribution(self):
        attr = self.engine.attribute_pixel(
            gasi=self.stressed_gasi,
            t_max_c=22.0,
            t_mean_c=18.0,
            solar_rad_mj=4.5,  # Dense monsoon overcast
            precip_mm=8.0,
            ks_stress=0.95,
            root_zone_storage_mm=150.0,
            awc_mm=180.0,
            vpd_kpa=0.8,
            delta_t_innovation=0.0,
            gamma0_vh_innovation=0.0,
            nirv_innovation=-0.15,
            crop_type="rice",
        )
        self.assertEqual(attr.primary_driver, StressDriver.RADIATION_DEFICIT)
        self.assertGreater(attr.p_radiation, 0.50)

    def test_factor_disentanglement(self):
        deficits = GatedStressDeficits(
            z_nirv_deficit=0.15,
            z_ndre_deficit=0.12,
            z_ndwi_deficit=0.10,
            z_thermal_excess=0.30,
            z_sar_vh_deficit=0.20,
            z_soil_water_deficit=0.50,
        )
        decomp = BiophysicalDisentangler.decompose(deficits)
        self.assertAlmostEqual(
            decomp.hydraulic_fraction + decomp.thermal_fraction +
            decomp.optical_chlorosis_fraction + decomp.microwave_dielectric_fraction,
            1.0,
            places=4,
        )
        self.assertGreater(decomp.hydraulic_fraction, decomp.thermal_fraction)


if __name__ == "__main__":
    unittest.main()
