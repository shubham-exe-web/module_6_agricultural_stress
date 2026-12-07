"""
Earth One — Module 6 Sensor Ingestion Adapters
ERA5-Land Daily Atmospheric & Land-Surface Reanalysis Adapter
"""

from __future__ import annotations
from typing import List, Dict, Any, Tuple
from datetime import datetime
import numpy as np

from .base_adapter import BaseSensorAdapter
from ..contract.schema import ObservationRecord, SensorType, QualityFlag


class ERA5LandAdapter(BaseSensorAdapter):
    """
    Ingests and transforms ECMWF ERA5-Land daily aggregations:
    - Maximum and minimum 2m air temperature (K)
    - Vapor Pressure Deficit (VPD, kPa)
    - Surface solar radiation downwards (MJ/m^2/day)
    - Total precipitation (mm/day)
    - Volumetric root-zone soil water (0-100cm, m^3/m^3)
    Provides continuous daily meteorological driving forcing across all global croplands.
    """

    def __init__(self, default_version: str = "ECMWF_ERA5_LAND_OPERATIONAL"):
        super().__init__(SensorType.ERA5_LAND, default_version)
        self.spatial_res_m = 9000.0  # Native ~9 km (0.1 deg) grid
        self.temporal_res_h = 24.0   # Daily aggregates

    def ingest(self, raw_data: Dict[str, Any], **kwargs) -> List[ObservationRecord]:
        """
        Ingest dictionary containing:
          - location: (lat, lon)
          - timestamp: datetime
          - t2m_max: float (K)
          - t2m_min: float (K)
          - vpd_kpa: float (kPa)
          - solar_radiation_mj: float (MJ/m^2/day)
          - precipitation_mm: float (mm/day)
          - root_zone_soil_moisture: float (m^3/m^3)
          - version: optional override
        """
        location: Tuple[float, float] = tuple(raw_data["location"])  # type: ignore
        timestamp: datetime = raw_data["timestamp"]
        version = raw_data.get("version", self.default_version)
        quality = raw_data.get("quality_flag", QualityFlag.VALID)
        if not isinstance(quality, QualityFlag):
            quality = QualityFlag(int(quality))

        t_max = float(raw_data["t2m_max"])
        t_min = float(raw_data["t2m_min"])
        vpd = float(np.clip(raw_data["vpd_kpa"], 0.0, 12.0))
        rad = float(np.clip(raw_data["solar_radiation_mj"], 0.0, 45.0))
        precip = float(np.clip(raw_data["precipitation_mm"], 0.0, 500.0))
        sm_rz = float(np.clip(raw_data["root_zone_soil_moisture"], 0.0, 0.8))

        records: List[ObservationRecord] = [
            ObservationRecord(
                location=location,
                timestamp=timestamp,
                sensor=self.sensor_type,
                variable="t2m_max",
                value=round(t_max, 2),
                uncertainty=0.5,
                quality_flag=quality,
                spatial_resolution_m=self.spatial_res_m,
                temporal_resolution_h=self.temporal_res_h,
                source_version=version,
            ),
            ObservationRecord(
                location=location,
                timestamp=timestamp,
                sensor=self.sensor_type,
                variable="t2m_min",
                value=round(t_min, 2),
                uncertainty=0.5,
                quality_flag=quality,
                spatial_resolution_m=self.spatial_res_m,
                temporal_resolution_h=self.temporal_res_h,
                source_version=version,
            ),
            ObservationRecord(
                location=location,
                timestamp=timestamp,
                sensor=self.sensor_type,
                variable="vpd_kpa",
                value=round(vpd, 3),
                uncertainty=0.15,
                quality_flag=quality,
                spatial_resolution_m=self.spatial_res_m,
                temporal_resolution_h=self.temporal_res_h,
                source_version=version,
            ),
            ObservationRecord(
                location=location,
                timestamp=timestamp,
                sensor=self.sensor_type,
                variable="solar_radiation_mj",
                value=round(rad, 2),
                uncertainty=1.0,
                quality_flag=quality,
                spatial_resolution_m=self.spatial_res_m,
                temporal_resolution_h=self.temporal_res_h,
                source_version=version,
            ),
            ObservationRecord(
                location=location,
                timestamp=timestamp,
                sensor=self.sensor_type,
                variable="precipitation_mm",
                value=round(precip, 2),
                uncertainty=1.5,
                quality_flag=quality,
                spatial_resolution_m=self.spatial_res_m,
                temporal_resolution_h=self.temporal_res_h,
                source_version=version,
            ),
            ObservationRecord(
                location=location,
                timestamp=timestamp,
                sensor=self.sensor_type,
                variable="root_zone_soil_moisture",
                value=round(sm_rz, 4),
                uncertainty=0.03,
                quality_flag=quality,
                spatial_resolution_m=self.spatial_res_m,
                temporal_resolution_h=self.temporal_res_h,
                source_version=version,
            ),
        ]
        return records
