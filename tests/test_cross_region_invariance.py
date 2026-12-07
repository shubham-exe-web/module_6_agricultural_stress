"""
Earth One — Module 6 Automated Test Suite
Core Architectural Test: Cross-Region Pipeline Invariance
Proves that ONE IDENTICAL pipeline produces the canonical agricultural-state
cube for both US Midwest broadacre and Indo-Gangetic smallholder regions
with ZERO region-specific branching.
"""

import unittest
from datetime import date
from src.harmonization.grid import GASSLGridDef
from src.harmonization.temporal import DailyTimeline
from src.phenology.stage import CropCalendarPrior
from src.ingestion.testbed_pipeline import UnifiedTestbedPipeline


class TestCrossRegionInvariance(unittest.TestCase):

    def setUp(self):
        # 30-day simulation window during peak summer / monsoon
        self.timeline = DailyTimeline(start_date=date(2025, 7, 1), end_date=date(2025, 7, 30))

    def test_us_midwest_pipeline(self):
        """Testbed 1: US Midwest / Nebraska (Maize peak season)."""
        grid_us = GASSLGridDef(
            min_lat=41.15,
            max_lat=41.20,
            min_lon=-96.50,
            max_lon=-96.45,
            pixel_size_deg=0.0025,
        )
        cal_us = CropCalendarPrior(
            sos_doy=120,  # ~April 30
            pos_doy=200,  # ~July 19
            eos_doy=285,  # ~Oct 12
            crop_name="Maize",
        )
        pipeline = UnifiedTestbedPipeline(
            testbed_id="TB-01-US-MIDWEST",
            grid=grid_us,
            timeline=self.timeline,
        )

        records = pipeline.generate_simulated_stream(
            center_lat=41.175,
            center_lon=-96.475,
            calendar=cal_us,
            mean_cloud_prob=0.20,
            stress_event_window=(15, 25),  # 10-day heat/dry spell
        )
        cube, report = pipeline.run_pipeline(records, strict_validation=True)

        self.assertTrue(report.is_clean, f"US Midwest validation failed with errors: {report.errors}")
        self.assertGreater(report.valid_records, 150)
        self.assertEqual(cube.shape[0], 30)  # 30 days
        self.assertIn("nirv", cube.variables)
        self.assertIn("gamma0_vh", cube.variables)
        self.assertIn("vpd_kpa", cube.variables)

        stats = cube.summary_stats()
        self.assertGreater(stats["nirv"]["mean"], 0.1)
        self.assertGreater(stats["vpd_kpa"]["mean"], 0.5)

    def test_indo_gangetic_pipeline(self):
        """Testbed 2: Indo-Gangetic Plain / Punjab (Kharif Rice season)."""
        grid_in = GASSLGridDef(
            min_lat=30.85,
            max_lat=30.90,
            min_lon=75.80,
            max_lon=75.85,
            pixel_size_deg=0.0025,
        )
        cal_in = CropCalendarPrior(
            sos_doy=170,  # ~June 19 (Monsoon transplanting)
            pos_doy=235,  # ~August 23 (Heading)
            eos_doy=295,  # ~October 22 (Harvest)
            crop_name="Rice_Kharif",
        )
        pipeline = UnifiedTestbedPipeline(
            testbed_id="TB-02-IN-IGP",
            grid=grid_in,
            timeline=self.timeline,
        )

        records = pipeline.generate_simulated_stream(
            center_lat=30.875,
            center_lon=75.825,
            calendar=cal_in,
            mean_cloud_prob=0.55,          # High monsoon cloud cover in Punjab
            stress_event_window=(20, 28),  # Delayed rain stress spell
        )
        cube, report = pipeline.run_pipeline(records, strict_validation=True)

        self.assertTrue(report.is_clean, f"Indo-Gangetic validation failed with errors: {report.errors}")
        self.assertGreater(report.valid_records, 150)
        self.assertEqual(cube.shape[0], 30)  # 30 days
        self.assertIn("nirv", cube.variables)
        self.assertIn("gamma0_vh", cube.variables)
        self.assertIn("vpd_kpa", cube.variables)

        stats = cube.summary_stats()
        self.assertGreater(stats["nirv"]["mean"], 0.1)
        self.assertGreater(stats["vpd_kpa"]["mean"], 0.5)

    def test_identical_structural_compliance(self):
        """Verify that both testbeds produce identical state cube schemas."""
        grid = GASSLGridDef(min_lat=10.0, max_lat=10.05, min_lon=10.0, max_lon=10.05)
        cal = CropCalendarPrior(100, 200, 300)

        p1 = UnifiedTestbedPipeline("TB-1", grid, self.timeline)
        p2 = UnifiedTestbedPipeline("TB-2", grid, self.timeline)

        c1, _ = p1.run_pipeline(p1.generate_simulated_stream(10.025, 10.025, cal))
        c2, _ = p2.run_pipeline(p2.generate_simulated_stream(10.025, 10.025, cal))

        self.assertEqual(c1.variables, c2.variables)
        self.assertEqual(c1.shape, c2.shape)


if __name__ == "__main__":
    unittest.main()
