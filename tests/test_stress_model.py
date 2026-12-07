"""
Earth One — Module 6 Automated Test Suite
Unit Tests: Probabilistic GASI Stress Model & Hotspot Detector
"""

import unittest
from datetime import date
import numpy as np

from src.stress_model.directional_gating import DirectionalBiophysicalGating, GatedStressDeficits
from src.stress_model.gasi_estimator import GASIEstimator, GASITuple, GASIStressClass
from src.stress_model.gassl_layer import GASSLLayerGenerator, GASSLRasterCube
from src.stress_model.hotspot_detector import HotspotDetector, HotspotCluster
from src.biophysical_prior.biophysical_expectation import BiophysicalExpectationEngine
from src.harmonization.grid import GASSLGridDef
from src.harmonization.temporal import DailyTimeline
from src.phenology.stage import CropCalendarPrior
from src.ingestion.testbed_pipeline import UnifiedTestbedPipeline


class TestStressModel(unittest.TestCase):

    def test_directional_biophysical_gating(self):
        """Verify that positive vigor anomalies are zeroed while deficits are penalized."""
        # Case A: Positive greening anomaly (NIRv +0.10, Delta_T -2.0K cooling)
        deficits_healthy = DirectionalBiophysicalGating.gate_innovations(
            nirv_innovation=0.10,     # Surplus greening
            ndre_innovation=0.08,     # Surplus chlorophyll
            ndwi_innovation=0.05,
            delta_t_innovation=-2.0,  # Surplus cooling
            gamma0_vh_innovation=1.5, # Surplus backscatter
            ks_stress=1.0,            # Unstressed soil moisture
        )
        self.assertEqual(deficits_healthy.z_nirv_deficit, 0.0)
        self.assertEqual(deficits_healthy.z_ndre_deficit, 0.0)
        self.assertEqual(deficits_healthy.z_thermal_excess, 0.0)
        self.assertEqual(deficits_healthy.z_sar_vh_deficit, 0.0)
        self.assertEqual(deficits_healthy.z_soil_water_deficit, 0.0)

        # Case B: Severe physiological stress (NIRv -0.20, Delta_T +4.5K heating)
        deficits_stressed = DirectionalBiophysicalGating.gate_innovations(
            nirv_innovation=-0.20,
            ndre_innovation=-0.18,
            ndwi_innovation=-0.15,
            delta_t_innovation=4.5,
            gamma0_vh_innovation=-3.2,
            ks_stress=0.25,
        )
        self.assertGreater(deficits_stressed.z_nirv_deficit, 2.0)
        self.assertGreater(deficits_stressed.z_thermal_excess, 2.0)
        self.assertGreater(deficits_stressed.z_sar_vh_deficit, 1.5)
        self.assertGreater(deficits_stressed.z_soil_water_deficit, 2.0)

    def test_dynamic_weights_under_cloud_cover(self):
        """Verify weight reallocation when optical data is cloud-occluded."""
        estimator = GASIEstimator()
        w_clear = estimator.get_dynamic_weights(is_cloudy=False)
        w_cloud = estimator.get_dynamic_weights(is_cloudy=True)

        self.assertGreater(w_clear["nirv"], 0.20)
        self.assertEqual(w_cloud["nirv"], 0.0)
        self.assertEqual(w_cloud["ndre"], 0.0)
        self.assertGreater(w_cloud["sar_vh"], w_clear["sar_vh"])
        self.assertGreater(w_cloud["soil_water"], w_clear["soil_water"])
        self.assertAlmostEqual(sum(w_cloud.values()), 1.0, places=4)

    def test_gasi_estimator_healthy_vs_stressed(self):
        """Verify calibrated 4-tuple outputs across contrasting physiological states."""
        estimator = GASIEstimator()

        # Healthy crop
        d_healthy = GatedStressDeficits(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        tuple_healthy = estimator.estimate(d_healthy, previous_duration=0, obs_age_days=1)
        self.assertLess(tuple_healthy.p_stress, 0.35)
        self.assertAlmostEqual(tuple_healthy.s_severity, 0.0, places=2)
        self.assertEqual(tuple_healthy.d_duration_days, 0)
        self.assertEqual(tuple_healthy.stress_class, GASIStressClass.NORMAL)

        # Stressed crop
        d_stressed = GatedStressDeficits(2.5, 2.2, 1.8, 2.4, 2.0, 2.3)
        tuple_stressed = estimator.estimate(d_stressed, previous_duration=3, obs_age_days=1)
        self.assertGreater(tuple_stressed.p_stress, 0.75)
        self.assertGreater(tuple_stressed.s_severity, 0.50)
        self.assertEqual(tuple_stressed.d_duration_days, 4)  # Increments from 3 to 4
        self.assertIn(
            tuple_stressed.stress_class,
            (GASIStressClass.MODERATE_STRESS, GASIStressClass.SEVERE_STRESS),
        )

    def test_hotspot_detector_clustering(self):
        """Verify spatial clustering of contiguous stressed pixels triggering ASRL refinement."""
        grid = GASSLGridDef(min_lat=41.10, max_lat=41.25, min_lon=-96.55, max_lon=-96.40)
        H, W = grid.shape
        T = 5

        p_arr = np.zeros((T, H, W), dtype=np.float32)
        s_arr = np.zeros((T, H, W), dtype=np.float32)
        d_arr = np.zeros((T, H, W), dtype=np.uint16)
        c_arr = np.ones((T, H, W), dtype=np.float32)
        cl_arr = np.ones((T, H, W), dtype=np.uint8) * GASIStressClass.NORMAL

        # Create a 3x3 block of severe stress at day 4
        # 9 pixels * 6.25 ha = 56.25 ha (> 25 ha threshold)
        p_arr[4, 10:13, 10:13] = 0.88
        s_arr[4, 10:13, 10:13] = 0.65
        d_arr[4, 10:13, 10:13] = 6
        cl_arr[4, 10:13, 10:13] = GASIStressClass.SEVERE_STRESS

        gassl_cube = GASSLRasterCube(
            testbed_id="TEST-HOTSPOT",
            timeline_iso=["2025-07-01", "2025-07-02", "2025-07-03", "2025-07-04", "2025-07-05"],
            grid_shape=(H, W),
            p_stress=p_arr,
            s_severity=s_arr,
            d_duration_days=d_arr,
            c_confidence=c_arr,
            stress_class=cl_arr,
        )

        detector = HotspotDetector(min_p_stress=0.65, min_severity=0.40, min_duration_days=4, min_pixel_cluster=4)
        hotspots = detector.detect_daily_hotspots(gassl_cube, day_idx=4, grid_def=grid)

        self.assertEqual(len(hotspots), 1)
        hs = hotspots[0]
        self.assertEqual(hs.pixel_count, 9)
        self.assertAlmostEqual(hs.affected_cropland_ha, 56.25, places=1)
        self.assertTrue(hs.asrl_refinement_triggered)
        self.assertGreater(hs.mean_p_stress, 0.80)


if __name__ == "__main__":
    unittest.main()
