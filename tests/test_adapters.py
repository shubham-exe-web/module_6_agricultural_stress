"""
Earth One — Module 6 Automated Test Suite
Unit Tests: Modular Sensor Ingestion Adapters
"""

import unittest
from datetime import datetime
from src.contract.schema import SensorType, QualityFlag
from src.contract.validator import ContractValidator
from src.ingestion.sentinel2_adapter import Sentinel2Adapter
from src.ingestion.sentinel1_adapter import Sentinel1SARAdapter
from src.ingestion.thermal_adapter import ThermalLSTAdapter
from src.ingestion.era5_adapter import ERA5LandAdapter
from src.ingestion.context_adapter import ContextAdapter
from src.phenology.stage import PhenologyNormalizer, CropCalendarPrior


class TestSensorAdapters(unittest.TestCase):

    def setUp(self):
        self.loc = (41.175, -96.475)
        self.dt = datetime(2025, 6, 20, 11, 0, 0)

    def test_sentinel2_adapter(self):
        adapter = Sentinel2Adapter()
        raw = {
            "location": self.loc,
            "timestamp": self.dt,
            "bands": {"b4": 0.05, "b5": 0.12, "b8": 0.45, "b11": 0.18},
            "scl": 4,  # Vegetation
        }
        records = adapter.ingest(raw)
        self.assertEqual(len(records), 5)  # ndvi, nirv, ndre, ndwi, fvc

        # Validate with ContractValidator
        report = adapter.validate(records, strict=True)
        self.assertTrue(report.is_clean)

        # Check values
        var_map = {r.variable: r.value for r in records}
        # NDVI = (0.45 - 0.05) / (0.45 + 0.05) = 0.40 / 0.50 = 0.80
        self.assertAlmostEqual(var_map["ndvi"], 0.80, places=2)
        # NIRv = 0.45 * 0.80 = 0.36
        self.assertAlmostEqual(var_map["nirv"], 0.36, places=2)

    def test_sentinel2_cloud_quality_mapping(self):
        adapter = Sentinel2Adapter()
        raw = {
            "location": self.loc,
            "timestamp": self.dt,
            "bands": {"b4": 0.30, "b5": 0.35, "b8": 0.40, "b11": 0.35},
            "scl": 9,  # High prob cloud
        }
        records = adapter.ingest(raw)
        for rec in records:
            self.assertEqual(rec.quality_flag, QualityFlag.CLOUD)
            self.assertFalse(rec.is_valid_cropland_obs())

    def test_sentinel1_sar_adapter(self):
        adapter = Sentinel1SARAdapter()
        raw = {
            "location": self.loc,
            "timestamp": self.dt,
            "gamma0_vv_db": -11.5,
            "gamma0_vh_db": -17.2,
        }
        records = adapter.ingest(raw)
        self.assertEqual(len(records), 4)  # vv, vh, ratio, rvi

        report = adapter.validate(records, strict=True)
        self.assertTrue(report.is_clean)

        var_map = {r.variable: r.value for r in records}
        # Ratio = -17.2 - (-11.5) = -5.7 dB
        self.assertAlmostEqual(var_map["ratio_vh_vv"], -5.7, places=1)
        self.assertGreater(var_map["rvi"], 0.0)

    def test_thermal_lst_adapter(self):
        adapter = ThermalLSTAdapter()
        raw = {
            "location": self.loc,
            "timestamp": self.dt,
            "lst_kelvin": 305.5,
            "t2m_air_kelvin": 302.0,
            "is_cloudy": False,
        }
        records = adapter.ingest(raw)
        self.assertEqual(len(records), 2)  # lst, delta_t

        report = adapter.validate(records, strict=True)
        self.assertTrue(report.is_clean)

        var_map = {r.variable: r.value for r in records}
        self.assertAlmostEqual(var_map["lst_anomaly_delta_t"], 3.5, places=1)

    def test_era5_adapter(self):
        adapter = ERA5LandAdapter()
        raw = {
            "location": self.loc,
            "timestamp": self.dt,
            "t2m_max": 306.2,
            "t2m_min": 292.1,
            "vpd_kpa": 2.45,
            "solar_radiation_mj": 24.8,
            "precipitation_mm": 0.0,
            "root_zone_soil_moisture": 0.28,
        }
        records = adapter.ingest(raw)
        self.assertEqual(len(records), 6)

        report = adapter.validate(records, strict=True)
        self.assertTrue(report.is_clean)

    def test_context_adapter(self):
        adapter = ContextAdapter()
        raw = {
            "location": self.loc,
            "timestamp": self.dt,
            "awc_mm": 165.0,
            "clay_fraction": 22.5,
            "sand_fraction": 42.0,
            "is_cropland": 1.0,
        }
        records = adapter.ingest(raw)
        self.assertEqual(len(records), 4)

        report = adapter.validate(records, strict=True)
        self.assertTrue(report.is_clean)

    def test_phenology_normalizer(self):
        cal = CropCalendarPrior(sos_doy=120, pos_doy=200, eos_doy=285, crop_name="maize")
        # SOS DOY 120 -> April 30
        d_sos = datetime(2025, 4, 30)
        phi_sos, in_season = PhenologyNormalizer.compute_phi(d_sos, cal)
        self.assertTrue(in_season)
        self.assertAlmostEqual(phi_sos, 0.0, places=2)

        # POS DOY 200 -> July 19
        d_pos = datetime(2025, 7, 19)
        phi_pos, in_season = PhenologyNormalizer.compute_phi(d_pos, cal)
        self.assertTrue(in_season)
        self.assertAlmostEqual(phi_pos, 0.5, places=2)

        # Outside season -> Jan 10
        d_out = datetime(2025, 1, 10)
        phi_out, in_season = PhenologyNormalizer.compute_phi(d_out, cal)
        self.assertFalse(in_season)


if __name__ == "__main__":
    unittest.main()
