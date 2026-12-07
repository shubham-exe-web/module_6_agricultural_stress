"""
Earth One — Module 6 Automated Test Suite
Unit Tests: Spatiotemporal Harmonization & State Cube Builder
"""

import unittest
from datetime import date, datetime
import numpy as np

from src.contract.schema import ObservationRecord, SensorType, QualityFlag
from src.harmonization.grid import GASSLGridDef, SpatialHarmonizer
from src.harmonization.temporal import DailyTimeline, TemporalHarmonizer
from src.harmonization.cube import AgriStateCubeBuilder, AgriStateCube


class TestHarmonization(unittest.TestCase):

    def test_gassl_grid_indexing(self):
        grid = GASSLGridDef(min_lat=41.10, max_lat=41.25, min_lon=-96.55, max_lon=-96.40, pixel_size_deg=0.0025)
        self.assertEqual(grid.num_rows, 60)
        self.assertEqual(grid.num_cols, 60)

        # Centroid conversion
        c_lat, c_lon = 41.175, -96.475
        r, c = grid.coord_to_pixel(c_lat, c_lon)
        self.assertTrue(0 <= r < 60)
        self.assertTrue(0 <= c < 60)

        recon_lat, recon_lon = grid.pixel_to_coord(r, c)
        self.assertAlmostEqual(c_lat, recon_lat, delta=0.0025)
        self.assertAlmostEqual(c_lon, recon_lon, delta=0.0025)

    def test_timeline_indexing(self):
        tl = DailyTimeline(start_date=date(2025, 7, 1), end_date=date(2025, 7, 31))
        self.assertEqual(tl.num_days, 31)
        self.assertEqual(tl.date_to_index(date(2025, 7, 1)), 0)
        self.assertEqual(tl.date_to_index(date(2025, 7, 31)), 30)

    def test_observation_age_decay(self):
        t_harm = TemporalHarmonizer(lambda_decay_days=7.0)
        # 10 days, 1x1 grid
        obs_mask = np.zeros((10, 1, 1), dtype=bool)
        obs_mask[2, 0, 0] = True  # Observation arrived on day 2
        obs_mask[7, 0, 0] = True  # Observation arrived on day 7

        age = t_harm.compute_observation_age_matrix(obs_mask)
        # Day 2 age should be 0
        self.assertEqual(age[2, 0, 0], 0)
        # Day 3 age should be 1
        self.assertEqual(age[3, 0, 0], 1)
        # Day 7 age should be 0 again
        self.assertEqual(age[7, 0, 0], 0)

        conf = t_harm.compute_temporal_confidence(age)
        self.assertAlmostEqual(conf[2, 0, 0], 1.0, places=4)
        self.assertLess(conf[6, 0, 0], conf[3, 0, 0])

    def test_cube_builder_assembly(self):
        grid = GASSLGridDef(min_lat=41.15, max_lat=41.20, min_lon=-96.50, max_lon=-96.45, pixel_size_deg=0.0025)
        tl = DailyTimeline(start_date=date(2025, 7, 1), end_date=date(2025, 7, 5))
        builder = AgriStateCubeBuilder(
            testbed_id="TEST-01",
            grid=grid,
            timeline=tl,
            variables=["nirv", "gamma0_vv", "t2m_max"],
        )

        recs = [
            ObservationRecord(
                location=(41.175, -96.475),
                timestamp=datetime(2025, 7, 1, 12, 0),
                sensor=SensorType.SENTINEL_2,
                variable="nirv",
                value=0.42,
                uncertainty=0.02,
                quality_flag=QualityFlag.VALID,
                spatial_resolution_m=10.0,
                temporal_resolution_h=120.0,
                source_version="v1",
            ),
            ObservationRecord(
                location=(41.175, -96.475),
                timestamp=datetime(2025, 7, 1, 12, 0),
                sensor=SensorType.ERA5_LAND,
                variable="t2m_max",
                value=305.0,
                uncertainty=0.5,
                quality_flag=QualityFlag.VALID,
                spatial_resolution_m=9000.0,
                temporal_resolution_h=24.0,
                source_version="v1",
            ),
        ]
        builder.add_records(recs)
        cube: AgriStateCube = builder.build(forward_persist_asynchronous=True)

        self.assertEqual(cube.shape[0], 5)  # 5 days
        self.assertEqual(cube.shape[1], 3)  # 3 variables
        # On Day 1 (index 0), nirv should be 0.42
        r, c = grid.coord_to_pixel(41.175, -96.475)
        v_idx = cube.get_var_index("nirv")
        self.assertAlmostEqual(cube.data[0, v_idx, r, c], 0.42, places=2)
        # On Day 2 (index 1), forward persist should keep 0.42 with INTERPOLATED flag
        self.assertAlmostEqual(cube.data[1, v_idx, r, c], 0.42, places=2)
        self.assertTrue(bool(cube.quality[1, v_idx, r, c] & QualityFlag.INTERPOLATED))


if __name__ == "__main__":
    unittest.main()
