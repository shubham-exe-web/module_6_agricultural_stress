"""
Earth One — Module 6 Sensor Ingestion Adapters
Base Adapter Abstract Class
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Tuple
from datetime import datetime
from ..contract.schema import ObservationRecord, SensorType, QualityFlag
from ..contract.validator import ContractValidator, ValidationReport


class BaseSensorAdapter(ABC):
    """
    Abstract base class for all sensor adapters in Earth One Module 6.
    Every sensor must implement conversion to standardized ObservationRecords.
    """

    def __init__(self, sensor_type: SensorType, default_version: str):
        self.sensor_type = sensor_type
        self.default_version = default_version

    @abstractmethod
    def ingest(self, raw_data: Any, **kwargs) -> List[ObservationRecord]:
        """
        Convert raw sensor data feed into a list of canonical ObservationRecords.
        
        Args:
            raw_data: Raw data payload (dict, table, array, or filepath)
            **kwargs: Adapter-specific options (e.g. cloud threshold, calibration flags)
            
        Returns:
            List of validated ObservationRecord instances
        """
        pass

    def validate(self, records: List[ObservationRecord], strict: bool = False) -> ValidationReport:
        """Run standard Contract v0.1 validation over ingested records."""
        return ContractValidator.batch_validate(records, strict=strict)
