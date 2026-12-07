"""
Earth One — Module 6: Global Agricultural Stress Intelligence
Canonical Data Contract v0.1: Validation Engine
"""

from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime
from typing import List, Tuple, Dict, Any
from .schema import (
    ObservationRecord,
    SensorType,
    QualityFlag,
    CANONICAL_VARIABLES,
    CanonicalVariable,
)


class ContractValidationError(ValueError):
    """Raised when an observation record violates Data Contract v0.1 requirements."""
    pass


@dataclass
class ValidationReport:
    """Summary report of a batch validation run."""
    total_records: int
    valid_records: int
    flagged_records: int
    error_count: int
    errors: List[str]
    variable_counts: Dict[str, int]
    sensor_counts: Dict[str, int]

    @property
    def is_clean(self) -> bool:
        return self.error_count == 0


class ContractValidator:
    """
    Validates observation records against physical bounds, coordinate systems,
    and contract specifications with zero region bias.
    """

    @staticmethod
    def validate_record(record: ObservationRecord, strict: bool = True) -> Tuple[bool, List[str]]:
        """
        Validate a single ObservationRecord.
        
        Args:
            record: ObservationRecord instance
            strict: If True, out-of-physical-range values raise errors;
                    if False, returns error messages in list.
                    
        Returns:
            (is_valid, error_list)
        """
        errors: List[str] = []

        # 1. Location bounds check (WGS84)
        lat, lon = record.location
        if not (-90.0 <= lat <= 90.0):
            errors.append(f"Latitude {lat} out of range [-90, 90]")
        if not (-180.0 <= lon <= 180.0):
            errors.append(f"Longitude {lon} out of range [-180, 180]")

        # 2. Timestamp check
        if not isinstance(record.timestamp, datetime):
            errors.append(f"Timestamp {record.timestamp} is not a datetime instance")

        # 3. Sensor check
        if not isinstance(record.sensor, SensorType):
            errors.append(f"Sensor '{record.sensor}' is not a valid SensorType enum member")

        # 4. Canonical variable check
        if record.variable not in CANONICAL_VARIABLES:
            errors.append(f"Variable '{record.variable}' not recognized in CANONICAL_VARIABLES")
        else:
            var_spec: CanonicalVariable = CANONICAL_VARIABLES[record.variable]
            # 5. Physical range check
            if record.value < var_spec.valid_min or record.value > var_spec.valid_max:
                errors.append(
                    f"Value {record.value} {var_spec.units} for '{record.variable}' "
                    f"violates physical envelope [{var_spec.valid_min}, {var_spec.valid_max}]"
                )

        # 6. Uncertainty check
        if record.uncertainty < 0.0:
            errors.append(f"Uncertainty {record.uncertainty} must be non-negative")

        # 7. Quality flag check
        if not isinstance(record.quality_flag, (QualityFlag, int)):
            errors.append(f"Quality flag {record.quality_flag} must be QualityFlag instance or integer")

        # 8. Resolution checks
        if record.spatial_resolution_m <= 0.0:
            errors.append(f"Spatial resolution {record.spatial_resolution_m} must be positive")
        if record.temporal_resolution_h < 0.0:
            errors.append(f"Temporal resolution {record.temporal_resolution_h} must be >= 0")

        # 9. Provenance check
        if not record.source_version or not isinstance(record.source_version, str):
            errors.append("source_version must be a non-empty string for provenance auditability")

        if errors and strict:
            raise ContractValidationError(
                f"Data Contract v0.1 violation for {record.sensor.value}:{record.variable} "
                f"at {record.location}: {'; '.join(errors)}"
            )

        return (len(errors) == 0, errors)

    @classmethod
    def batch_validate(cls, records: List[ObservationRecord], strict: bool = False) -> ValidationReport:
        """Validate an entire collection of records and produce a provenance summary."""
        total = len(records)
        valid_cnt = 0
        flagged_cnt = 0
        error_cnt = 0
        all_errors: List[str] = []
        var_counts: Dict[str, int] = {}
        sensor_counts: Dict[str, int] = {}

        for rec in records:
            # Tally distributions
            var_counts[rec.variable] = var_counts.get(rec.variable, 0) + 1
            s_name = rec.sensor.value if isinstance(rec.sensor, SensorType) else str(rec.sensor)
            sensor_counts[s_name] = sensor_counts.get(s_name, 0) + 1

            ok, errs = cls.validate_record(rec, strict=strict)
            if ok:
                valid_cnt += 1
                if not rec.is_valid_cropland_obs():
                    flagged_cnt += 1
            else:
                error_cnt += len(errs)
                all_errors.extend(errs)

        return ValidationReport(
            total_records=total,
            valid_records=valid_cnt,
            flagged_records=flagged_cnt,
            error_count=error_cnt,
            errors=all_errors,
            variable_counts=var_counts,
            sensor_counts=sensor_counts,
        )
