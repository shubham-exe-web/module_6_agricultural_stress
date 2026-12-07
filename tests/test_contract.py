"""
Earth One — Module 6 Automated Test Suite
Unit Tests: Data Contract v0.1 Specification & Validation
"""

import unittest
from datetime import datetime
from src.contract.schema import (
    SensorType,
    QualityFlag,
    ObservationRecord,
    CANONICAL_VARIABLES,
)
from src.contract.validator import (
    ContractValidator,
    ContractValidationError,
    ValidationReport,
)


class TestDataContract(unittest.TestCase):

    def setUp(self):
        self.valid_loc = (41.165, -96.476)  # Mead, Nebraska
        self.timestamp = datetime(2025, 7, 15, 10, 30, 0)

    def test_valid_observation_record(self):
        """Verify that a compliant observation record passes validation."""
        rec = ObservationRecord(
            location=self.valid_loc,
            timestamp=self.timestamp,
            sensor=SensorType.SENTINEL_2,
            variable="nirv",
            value=0.45,
            uncertainty=0.02,
            quality_flag=QualityFlag.VALID,
            spatial_resolution_m=10.0,
            temporal_resolution_h=120.0,
            source_version="ESA_S2_L2A_PB0500",
        )
        is_valid, errors = ContractValidator.validate_record(rec, strict=True)
        self.assertTrue(is_valid)
        self.assertEqual(len(errors), 0)
        self.assertTrue(rec.is_valid_cropland_obs())

    def test_out_of_bounds_variable_value(self):
        """Verify that impossible physical values trigger validation errors."""
        rec = ObservationRecord(
            location=self.valid_loc,
            timestamp=self.timestamp,
            sensor=SensorType.SENTINEL_2,
            variable="ndvi",
            value=1.55,  # Max allowable is 1.0
            uncertainty=0.02,
            quality_flag=QualityFlag.VALID,
            spatial_resolution_m=10.0,
            temporal_resolution_h=120.0,
            source_version="ESA_S2_L2A_PB0500",
        )
        with self.assertRaises(ContractValidationError):
            ContractValidator.validate_record(rec, strict=True)

    def test_invalid_coordinates(self):
        """Verify that latitude/longitude out of WGS84 range fails."""
        rec = ObservationRecord(
            location=(95.0, -96.476),  # Lat > 90
            timestamp=self.timestamp,
            sensor=SensorType.ERA5_LAND,
            variable="t2m_max",
            value=302.5,
            uncertainty=0.5,
            quality_flag=QualityFlag.VALID,
            spatial_resolution_m=9000.0,
            temporal_resolution_h=24.0,
            source_version="ECMWF_ERA5_LAND",
        )
        with self.assertRaises(ContractValidationError):
            ContractValidator.validate_record(rec, strict=True)

    def test_unknown_variable(self):
        """Verify that non-canonical variable names are rejected."""
        rec = ObservationRecord(
            location=self.valid_loc,
            timestamp=self.timestamp,
            sensor=SensorType.SENTINEL_2,
            variable="custom_unregistered_index",
            value=0.5,
            uncertainty=0.1,
            quality_flag=QualityFlag.VALID,
            spatial_resolution_m=10.0,
            temporal_resolution_h=120.0,
            source_version="CUSTOM_TEST",
        )
        with self.assertRaises(ContractValidationError):
            ContractValidator.validate_record(rec, strict=True)

    def test_negative_uncertainty(self):
        """Verify that negative uncertainty is rejected."""
        rec = ObservationRecord(
            location=self.valid_loc,
            timestamp=self.timestamp,
            sensor=SensorType.SENTINEL_1,
            variable="gamma0_vv",
            value=-12.5,
            uncertainty=-0.5,  # Invalid
            quality_flag=QualityFlag.VALID,
            spatial_resolution_m=10.0,
            temporal_resolution_h=144.0,
            source_version="ESA_S1_RTC",
        )
        with self.assertRaises(ContractValidationError):
            ContractValidator.validate_record(rec, strict=True)

    def test_quality_bitmask_operations(self):
        """Verify that bitwise combination of quality flags works as expected."""
        q = QualityFlag.CLOUD | QualityFlag.SHADOW
        self.assertTrue(bool(q & QualityFlag.CLOUD))
        self.assertTrue(bool(q & QualityFlag.SHADOW))
        self.assertFalse(bool(q & QualityFlag.SNOW_ICE))

        rec = ObservationRecord(
            location=self.valid_loc,
            timestamp=self.timestamp,
            sensor=SensorType.SENTINEL_2,
            variable="ndvi",
            value=0.6,
            uncertainty=0.03,
            quality_flag=q,
            spatial_resolution_m=10.0,
            temporal_resolution_h=120.0,
            source_version="ESA_S2_L2A",
        )
        self.assertFalse(rec.is_valid_cropland_obs())

    def test_batch_validation_report(self):
        """Verify batch validation summary generation."""
        recs = [
            ObservationRecord(
                location=self.valid_loc,
                timestamp=self.timestamp,
                sensor=SensorType.SENTINEL_2,
                variable="nirv",
                value=0.45,
                uncertainty=0.02,
                quality_flag=QualityFlag.VALID,
                spatial_resolution_m=10.0,
                temporal_resolution_h=120.0,
                source_version="ESA_S2_L2A",
            ),
            ObservationRecord(
                location=self.valid_loc,
                timestamp=self.timestamp,
                sensor=SensorType.SENTINEL_1,
                variable="gamma0_vv",
                value=-14.2,
                uncertainty=0.6,
                quality_flag=QualityFlag.VALID,
                spatial_resolution_m=10.0,
                temporal_resolution_h=144.0,
                source_version="ESA_S1_RTC",
            ),
        ]
        report: ValidationReport = ContractValidator.batch_validate(recs, strict=False)
        self.assertEqual(report.total_records, 2)
        self.assertEqual(report.valid_records, 2)
        self.assertEqual(report.error_count, 0)
        self.assertTrue(report.is_clean)


if __name__ == "__main__":
    unittest.main()
