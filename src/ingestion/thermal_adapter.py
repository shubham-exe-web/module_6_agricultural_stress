"""
Earth One — Module 6 Sensor Ingestion Adapters
Thermal Infrared / Land Surface Temperature (LST) Adapter
"""

from __future__ import annotations
from typing import List, Dict, Any, Tuple
from datetime import datetime
import numpy as np

from .base_adapter import BaseSensorAdapter
from ..contract.schema import ObservationRecord, SensorType, QualityFlag


class ThermalLSTAdapter(BaseSensorAdapter):
    """
    Ingests and transforms thermal Earth observations (MODIS MOD11A1, VIIRS VNP21A1, ECOSTRESS).
    Derives absolute surface temperature and the diagnostic canopy temperature anomaly:
    Delta_T = LST - T_air_2m, which detects transpirational cooling breakdown prior to chlorosis.
    """

    def __init__(self, default_version: str = "NASA_MOD11A1_v061"):
        super().__init__(SensorType.THERMAL_LST, default_version)
        self.spatial_res_m = 1000.0  # Coarse thermal res, downscaled during harmonization
        self.temporal_res_h = 24.0   # Daily pass

    def ingest(self, raw_data: Dict[str, Any], **kwargs) -> List[ObservationRecord]:
        """
        Ingest dictionary containing:
          - location: (lat, lon)
          - timestamp: datetime
          - lst_kelvin: float (220 to 350 K)
          - t2m_air_kelvin: float (co-located 2m air temp from ERA5-Land or meteorological station)
          - is_cloudy: bool (optional cloud flag)
          - version: optional override
        """
        location: Tuple[float, float] = tuple(raw_data["location"])  # type: ignore
        timestamp: datetime = raw_data["timestamp"]
        lst_k = float(raw_data["lst_kelvin"])
        t2m_k = float(raw_data["t2m_air_kelvin"])
        version = raw_data.get("version", self.default_version)

        quality = QualityFlag.VALID
        if raw_data.get("is_cloudy", False):
            quality = QualityFlag.CLOUD

        delta_t = float(np.clip(lst_k - t2m_k, -25.0, 25.0))

        u_lst = 1.2    # Kelvin (typical MODIS/VIIRS LST accuracy)
        u_delta = 1.5  # Combined anomaly uncertainty

        records: List[ObservationRecord] = [
            ObservationRecord(
                location=location,
                timestamp=timestamp,
                sensor=self.sensor_type,
                variable="lst_kelvin",
                value=round(lst_k, 2),
                uncertainty=u_lst,
                quality_flag=quality,
                spatial_resolution_m=self.spatial_res_m,
                temporal_resolution_h=self.temporal_res_h,
                source_version=version,
            ),
            ObservationRecord(
                location=location,
                timestamp=timestamp,
                sensor=self.sensor_type,
                variable="lst_anomaly_delta_t",
                value=round(delta_t, 2),
                uncertainty=u_delta,
                quality_flag=quality,
                spatial_resolution_m=self.spatial_res_m,
                temporal_resolution_h=self.temporal_res_h,
                source_version=version,
            ),
        ]
        return records
