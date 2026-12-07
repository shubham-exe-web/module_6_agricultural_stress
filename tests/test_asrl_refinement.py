"""
Earth One — Module 6 Automated Test Suite
Unit Tests: Tier-2 ASRL (10-20m) High-Resolution Refinement & Parcel Segmentation
"""

import unittest
from src.stress_model.hotspot_detector import HotspotCluster
from src.refinement.asrl_extractor import ASRLExtractor, ASRLHighResGrid
from src.refinement.parcel_segmenter import ParcelSegmenter, FieldParcelReport


class TestASRLRefinement(unittest.TestCase):

    def setUp(self):
        self.mock_hotspot = HotspotCluster(
            hotspot_id="HOTSPOT_TEST_2025_001",
            date_iso="2025-07-20",
            pixel_count=8,
            affected_cropland_ha=50.0,
            centroid_coord=(41.175, -96.475),
            bounding_box=(41.16, -96.49, 41.19, -96.46),
            mean_p_stress=0.82,
            mean_severity=0.62,
            peak_severity=0.74,
            mean_duration_days=6.0,
            asrl_refinement_triggered=True,
        )

    def test_asrl_extractor(self):
        """Verify extraction of 10m high-resolution multi-sensor grid."""
        extractor = ASRLExtractor(target_resolution_m=10.0)
        grid: ASRLHighResGrid = extractor.extract_hotspot_mesh(
            hotspot=self.mock_hotspot,
            nominal_nirv=0.14,
            nominal_sar_vh=-19.5,
        )
        self.assertEqual(grid.pixel_size_m, 10.0)
        self.assertGreaterEqual(grid.shape[0], 4)
        self.assertGreaterEqual(grid.shape[1], 4)
        self.assertEqual(grid.s2_nirv_10m.shape, grid.shape)
        self.assertEqual(grid.s1_gamma0_vh_10m.shape, grid.shape)
        self.assertGreater(grid.stress_prob_10m.mean(), 0.60)

    def test_parcel_segmenter_filtering(self):
        """Verify edge artifact removal and within-field parcel variance calculation."""
        extractor = ASRLExtractor(target_resolution_m=10.0)
        grid = extractor.extract_hotspot_mesh(self.mock_hotspot, nominal_nirv=0.14)

        segmenter = ParcelSegmenter(filter_boundary_ring=True)
        report: FieldParcelReport = segmenter.segment_and_analyze(grid)

        self.assertEqual(report.hotspot_id, self.mock_hotspot.hotspot_id)
        self.assertGreater(report.edge_pixels_filtered, 0)
        self.assertGreater(report.total_parcel_area_ha, 0.0)
        self.assertGreater(report.affected_stress_area_ha, 0.0)
        self.assertGreaterEqual(report.p90_p_stress, report.p10_p_stress)
        self.assertGreaterEqual(report.within_field_variance, 0.0)


if __name__ == "__main__":
    unittest.main()
