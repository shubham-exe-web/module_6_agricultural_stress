"""
Earth One — Module 6 Sensor Ingestion Adapters
Sentinel-1 C-Band Active SAR Adapter (IW GRD RTC)
"""

from __future__ import annotations
from typing import List, Dict, Any, Tuple
from datetime import datetime
import numpy as np

from .base_adapter import BaseSensorAdapter
from ..contract.schema import ObservationRecord, SensorType, QualityFlag


class Sentinel1SARAdapter(BaseSensorAdapter):
    """
    Ingests and transforms Sentinel-1 IW GRD C-Band SAR observations
    processed to Radiometrically Terrain Corrected (RTC) gamma0 backscatter.
    Derives structural volume backscatter, VH/VV ratio, and Radar Vegetation Index (RVI).
    Cloud-penetrating all-weather sensing stream.
    """

    def __init__(self, default_version: str = "ESA_S1_RTC_v1.3"):
        super().__init__(SensorType.SENTINEL_1, default_version)
        self.spatial_res_m = 10.0
        self.temporal_res_h = 144.0  # 6-day nominal revisit

    def ingest(self, raw_data: Dict[str, Any], **kwargs) -> List[ObservationRecord]:
        """
        Ingest dictionary containing:
          - location: (lat, lon)
          - timestamp: datetime
          - gamma0_vv_db: float (typically -20 to 0 dB)
          - gamma0_vh_db: float (typically -30 to -5 dB)
          - quality_flag: optional QualityFlag or int
          - version: optional override
        """
        location: Tuple[float, float] = tuple(raw_data["location"])  # type: ignore
        timestamp: datetime = raw_data["timestamp"]
        vv_db = float(raw_data["gamma0_vv_db"])
        vh_db = float(raw_data["gamma0_vh_db"])
        quality = raw_data.get("quality_flag", QualityFlag.VALID)
        if not isinstance(quality, QualityFlag):
            quality = QualityFlag(int(quality))
        version = raw_data.get("version", self.default_version)

        # Cross-ratio in dB: VH - VV
        ratio_vh_vv_db = float(vh_db - vv_db)

        # Radar Vegetation Index (RVI) in linear scale
        # RVI = 4 * sigma_vh / (sigma_vv + sigma_vh)
        lin_vv = 10.0 ** (vv_db / 10.0)
        lin_vh = 10.0 ** (vh_db / 10.0)
        eps = 1e-8
        rvi_val = float(np.clip(4.0 * lin_vh / (lin_vv + lin_vh + eps), 0.0, 1.5))

        # Standard SAR uncertainties (calibrated 1-sigma radiometric stability ~ 0.5-0.8 dB)
        u_backscatter = 0.6  # dB
        u_ratio = 0.8        # dB
        u_rvi = 0.08         # unitless

        records: List[ObservationRecord] = [
            ObservationRecord(
                location=location,
                timestamp=timestamp,
                sensor=self.sensor_type,
                variable="gamma0_vv",
                value=round(vv_db, 3),
                uncertainty=u_backscatter,
                quality_flag=quality,
                spatial_resolution_m=self.spatial_res_m,
                temporal_resolution_h=self.temporal_res_h,
                source_version=version,
            ),
            ObservationRecord(
                location=location,
                timestamp=timestamp,
                sensor=self.sensor_type,
                variable="gamma0_vh",
                value=round(vh_db, 3),
                uncertainty=u_backscatter,
                quality_flag=quality,
                spatial_resolution_m=self.spatial_res_m,
                temporal_resolution_h=self.temporal_res_h,
                source_version=version,
            ),
            ObservationRecord(
                location=location,
                timestamp=timestamp,
                sensor=self.sensor_type,
                variable="ratio_vh_vv",
                value=round(ratio_vh_vv_db, 3),
                uncertainty=u_ratio,
                quality_flag=quality,
                spatial_resolution_m=self.spatial_res_m,
                temporal_resolution_h=self.temporal_res_h,
                source_version=version,
            ),
            ObservationRecord(
                location=location,
                timestamp=timestamp,
                sensor=self.sensor_type,
                variable="rvi",
                value=round(rvi_val, 4),
                uncertainty=u_rvi,
                quality_flag=quality,
                spatial_resolution_m=self.spatial_res_m,
                temporal_resolution_h=self.temporal_res_h,
                source_version=version,
            ),
        ]
        return records
