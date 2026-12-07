"""
Earth One — Module 6 Sensor Ingestion Adapters
Sentinel-2 MSI Surface Reflectance Adapter (BOA L2A)
"""

from __future__ import annotations
from typing import List, Dict, Any, Tuple
from datetime import datetime
import numpy as np

from .base_adapter import BaseSensorAdapter
from ..contract.schema import ObservationRecord, SensorType, QualityFlag


class Sentinel2Adapter(BaseSensorAdapter):
    """
    Ingests and transforms Sentinel-2 MSI Level-2A surface reflectance data.
    Derives canonical biophysical indices: NIRv, NDRE, NDWI, NDVI, FVC.
    Applies ESA Scene Classification Layer (SCL) cloud/shadow quality mapping.
    """

    def __init__(self, default_version: str = "ESA_S2_L2A_PB0500"):
        super().__init__(SensorType.SENTINEL_2, default_version)
        self.spatial_res_m = 10.0
        self.temporal_res_h = 120.0  # 5-day nominal revisit at equator

    @staticmethod
    def map_scl_to_quality(scl_val: int) -> QualityFlag:
        """
        Maps ESA Sentinel-2 L2A Scene Classification Layer (SCL) to QualityFlag.
        SCL classes:
          0: NO_DATA
          1: SATURATED_OR_DEFECTIVE
          2: DARK_AREA_PIXELS
          3: CLOUD_SHADOWS
          4: VEGETATION
          5: NOT_VEGETATED
          6: WATER
          7: UNCLASSIFIED
          8: CLOUD_MEDIUM_PROBABILITY
          9: CLOUD_HIGH_PROBABILITY
          10: THIN_CIRRUS
          11: SNOW
        """
        if scl_val in (8, 9, 10):
            return QualityFlag.CLOUD
        elif scl_val == 3:
            return QualityFlag.SHADOW
        elif scl_val == 11:
            return QualityFlag.SNOW_ICE
        elif scl_val == 6:
            return QualityFlag.WATER_BODY
        elif scl_val == 1:
            return QualityFlag.SENSOR_ANOMALY
        elif scl_val == 0:
            return QualityFlag.MISSING
        else:
            return QualityFlag.VALID

    def ingest(self, raw_data: Dict[str, Any], **kwargs) -> List[ObservationRecord]:
        """
        Ingest dictionary containing:
          - location: (lat, lon)
          - timestamp: datetime
          - bands: dict with 'b4' (red), 'b5' (red edge 1), 'b8' (nir), 'b11' (swir1)
                   values in surface reflectance [0.0, 1.0]
          - scl: integer SCL value or QualityFlag
          - version: optional override
        """
        location: Tuple[float, float] = tuple(raw_data["location"])  # type: ignore
        timestamp: datetime = raw_data["timestamp"]
        bands: Dict[str, float] = raw_data["bands"]
        scl_val = raw_data.get("scl", 4)
        version = raw_data.get("version", self.default_version)

        # Map SCL
        if isinstance(scl_val, (QualityFlag, int)) and not isinstance(scl_val, int):
            quality = scl_val
        elif isinstance(scl_val, QualityFlag):
            quality = scl_val
        else:
            quality = self.map_scl_to_quality(int(scl_val))

        b4 = float(bands.get("b4", 0.0))    # Red
        b5 = float(bands.get("b5", 0.0))    # Red Edge 1 (705 nm)
        b8 = float(bands.get("b8", 0.0))    # NIR (842 nm)
        b11 = float(bands.get("b11", 0.0))  # SWIR 1 (1610 nm)

        # Safe index calculation
        eps = 1e-6
        # NDVI = (B8 - B4) / (B8 + B4)
        ndvi_val = float(np.clip((b8 - b4) / (b8 + b4 + eps), -0.2, 1.0))
        # NIRv = NIR * NDVI
        nirv_val = float(np.clip(b8 * ndvi_val, -0.2, 1.0))
        # NDRE = (B8 - B5) / (B8 + B5)
        ndre_val = float(np.clip((b8 - b5) / (b8 + b5 + eps), -0.5, 1.0))
        # NDWI = (B8 - B11) / (B8 + B11)
        ndwi_val = float(np.clip((b8 - b11) / (b8 + b11 + eps), -1.0, 1.0))
        # FVC = ((NDVI - 0.15) / (0.85 - 0.15))^2
        fvc_raw = ((ndvi_val - 0.15) / (0.85 - 0.15 + eps)) ** 2
        fvc_val = float(np.clip(fvc_raw, 0.0, 1.0))

        # Standard optical observation uncertainty estimates (1-sigma)
        u_ndvi = 0.03
        u_nirv = 0.025
        u_ndre = 0.035
        u_ndwi = 0.04
        u_fvc = 0.05

        records: List[ObservationRecord] = [
            ObservationRecord(
                location=location,
                timestamp=timestamp,
                sensor=self.sensor_type,
                variable="ndvi",
                value=round(ndvi_val, 4),
                uncertainty=u_ndvi,
                quality_flag=quality,
                spatial_resolution_m=self.spatial_res_m,
                temporal_resolution_h=self.temporal_res_h,
                source_version=version,
            ),
            ObservationRecord(
                location=location,
                timestamp=timestamp,
                sensor=self.sensor_type,
                variable="nirv",
                value=round(nirv_val, 4),
                uncertainty=u_nirv,
                quality_flag=quality,
                spatial_resolution_m=self.spatial_res_m,
                temporal_resolution_h=self.temporal_res_h,
                source_version=version,
            ),
            ObservationRecord(
                location=location,
                timestamp=timestamp,
                sensor=self.sensor_type,
                variable="ndre",
                value=round(ndre_val, 4),
                uncertainty=u_ndre,
                quality_flag=quality,
                spatial_resolution_m=self.spatial_res_m * 2.0,  # B5 is native 20m
                temporal_resolution_h=self.temporal_res_h,
                source_version=version,
            ),
            ObservationRecord(
                location=location,
                timestamp=timestamp,
                sensor=self.sensor_type,
                variable="ndwi",
                value=round(ndwi_val, 4),
                uncertainty=u_ndwi,
                quality_flag=quality,
                spatial_resolution_m=self.spatial_res_m * 2.0,  # B11 is native 20m
                temporal_resolution_h=self.temporal_res_h,
                source_version=version,
            ),
            ObservationRecord(
                location=location,
                timestamp=timestamp,
                sensor=self.sensor_type,
                variable="fvc",
                value=round(fvc_val, 4),
                uncertainty=u_fvc,
                quality_flag=quality,
                spatial_resolution_m=self.spatial_res_m,
                temporal_resolution_h=self.temporal_res_h,
                source_version=version,
            ),
        ]
        return records
