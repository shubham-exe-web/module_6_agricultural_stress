"""
Earth One — Module 6 Sensor Ingestion Adapters
Static Edaphic (SoilGrids 250m) & Dynamic Cropland Context Adapter
"""

from __future__ import annotations
from typing import List, Dict, Any, Tuple
from datetime import datetime
import numpy as np

from .base_adapter import BaseSensorAdapter
from ..contract.schema import ObservationRecord, SensorType, QualityFlag


class ContextAdapter(BaseSensorAdapter):
    """
    Ingests static/climatological context layers:
    - Soil physical properties (ISRIC SoilGrids 250m v2.0): Available Water Capacity (AWC), Clay, Sand
    - Dynamic Cropland Mask (ESA WorldCover 10m / GLAD Cropland Dynamics)
    """

    def __init__(self, default_version: str = "ISRIC_SOILGRIDS_250M_v2.0"):
        super().__init__(SensorType.SOILGRIDS, default_version)
        self.spatial_res_m = 250.0  # Native GASSL match
        self.temporal_res_h = 0.0    # Static edaphic baseline

    def ingest(self, raw_data: Dict[str, Any], **kwargs) -> List[ObservationRecord]:
        """
        Ingest dictionary containing:
          - location: (lat, lon)
          - timestamp: datetime (reference anchor)
          - awc_mm: float (0 to 400 mm)
          - clay_fraction: float (0 to 100 %)
          - sand_fraction: float (0 to 100 %)
          - is_cropland: bool or float (1.0 = cropland, 0.0 = non-cropland)
          - version: optional override
        """
        location: Tuple[float, float] = tuple(raw_data["location"])  # type: ignore
        timestamp: datetime = raw_data["timestamp"]
        version = raw_data.get("version", self.default_version)

        awc = float(np.clip(raw_data.get("awc_mm", 150.0), 0.0, 400.0))
        clay = float(np.clip(raw_data.get("clay_fraction", 25.0), 0.0, 100.0))
        sand = float(np.clip(raw_data.get("sand_fraction", 35.0), 0.0, 100.0))
        is_crop = float(raw_data.get("is_cropland", 1.0))

        quality = QualityFlag.VALID
        if is_crop < 0.5:
            quality |= QualityFlag.NON_CROPLAND

        records: List[ObservationRecord] = [
            ObservationRecord(
                location=location,
                timestamp=timestamp,
                sensor=SensorType.SOILGRIDS,
                variable="awc_mm",
                value=round(awc, 1),
                uncertainty=15.0,
                quality_flag=quality,
                spatial_resolution_m=self.spatial_res_m,
                temporal_resolution_h=self.temporal_res_h,
                source_version=version,
            ),
            ObservationRecord(
                location=location,
                timestamp=timestamp,
                sensor=SensorType.SOILGRIDS,
                variable="clay_fraction",
                value=round(clay, 1),
                uncertainty=3.0,
                quality_flag=quality,
                spatial_resolution_m=self.spatial_res_m,
                temporal_resolution_h=self.temporal_res_h,
                source_version=version,
            ),
            ObservationRecord(
                location=location,
                timestamp=timestamp,
                sensor=SensorType.SOILGRIDS,
                variable="sand_fraction",
                value=round(sand, 1),
                uncertainty=3.0,
                quality_flag=quality,
                spatial_resolution_m=self.spatial_res_m,
                temporal_resolution_h=self.temporal_res_h,
                source_version=version,
            ),
            ObservationRecord(
                location=location,
                timestamp=timestamp,
                sensor=SensorType.CROPMASK,
                variable="cropland_mask",
                value=1.0 if is_crop >= 0.5 else 0.0,
                uncertainty=0.05,
                quality_flag=quality,
                spatial_resolution_m=self.spatial_res_m,
                temporal_resolution_h=8760.0,  # Annual update
                source_version="ESA_WORLDCOVER_10M_v200",
            ),
        ]
        return records
