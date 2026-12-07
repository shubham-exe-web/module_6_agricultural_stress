"""
Earth One — Module 6: Global Agricultural Stress Intelligence
Canonical Data Contract v0.1: Schema Definitions
"""

from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum, IntFlag
from typing import Dict, List, Optional, Tuple, Any
import numpy as np


class SensorType(str, Enum):
    """Supported sensors in the Earth One agricultural observation pipeline."""
    SENTINEL_2 = "SENTINEL_2"
    SENTINEL_1 = "SENTINEL_1"
    THERMAL_LST = "THERMAL_LST"
    ERA5_LAND = "ERA5_LAND"
    SOILGRIDS = "SOILGRIDS"
    CROPMASK = "CROPMASK"
    PHENOLOGY = "PHENOLOGY"
    IN_SITU_FLUX = "IN_SITU_FLUX"


class QualityFlag(IntFlag):
    """
    Standardized 8-bit quality bitmask for agricultural observations.
    Multiple flags can be combined using bitwise OR (|).
    """
    VALID = 0               # Clean, physically sound observation
    CLOUD = 1 << 0          # Optical cloud contamination
    SHADOW = 1 << 1         # Cloud or terrain shadow
    SNOW_ICE = 1 << 2       # Snow or frozen surface
    MISSING = 1 << 3        # No observation available on this day (persistent state)
    INTERPOLATED = 1 << 4   # Temporally or spatially gap-filled value
    WATER_BODY = 1 << 5     # Pixel dominated by surface water/inundation
    NON_CROPLAND = 1 << 6   # Pixel excluded by dynamic cropland mask
    SENSOR_ANOMALY = 1 << 7 # Suspect detector, striping, or out-of-spec calibration


@dataclass(frozen=True)
class CanonicalVariable:
    """Metadata definition for an agricultural biophysical or environmental variable."""
    name: str
    units: str
    valid_min: float
    valid_max: float
    category: str
    description: str


CANONICAL_VARIABLES: Dict[str, CanonicalVariable] = {
    # Optical Variables (Sentinel-2 MSI)
    "nirv": CanonicalVariable(
        name="nirv",
        units="unitless",
        valid_min=-0.2,
        valid_max=1.0,
        category="optical",
        description="Near-Infrared Reflectance of Vegetation (NIR * NDVI), proxy for photosynthetic capacity"
    ),
    "ndre": CanonicalVariable(
        name="ndre",
        units="unitless",
        valid_min=-0.5,
        valid_max=1.0,
        category="optical",
        description="Normalized Difference Red Edge (B8 - B5)/(B8 + B5), sensitive to foliar chlorophyll"
    ),
    "ndwi": CanonicalVariable(
        name="ndwi",
        units="unitless",
        valid_min=-1.0,
        valid_max=1.0,
        category="optical",
        description="Normalized Difference Water Index (B8 - B11)/(B8 + B11), canopy liquid water"
    ),
    "ndvi": CanonicalVariable(
        name="ndvi",
        units="unitless",
        valid_min=-0.2,
        valid_max=1.0,
        category="optical",
        description="Normalized Difference Vegetation Index (B8 - B4)/(B8 + B4)"
    ),
    "fvc": CanonicalVariable(
        name="fvc",
        units="fraction",
        valid_min=0.0,
        valid_max=1.0,
        category="optical",
        description="Fractional Vegetation Cover"
    ),

    # Active Microwave SAR Variables (Sentinel-1 RTC C-Band)
    "gamma0_vv": CanonicalVariable(
        name="gamma0_vv",
        units="dB",
        valid_min=-35.0,
        valid_max=5.0,
        category="sar",
        description="Radiometrically terrain-corrected gamma0 VV backscatter"
    ),
    "gamma0_vh": CanonicalVariable(
        name="gamma0_vh",
        units="dB",
        valid_min=-40.0,
        valid_max=0.0,
        category="sar",
        description="Radiometrically terrain-corrected gamma0 VH backscatter (volume scattering)"
    ),
    "ratio_vh_vv": CanonicalVariable(
        name="ratio_vh_vv",
        units="dB",
        valid_min=-25.0,
        valid_max=5.0,
        category="sar",
        description="Cross-polarization ratio (VH - VV in dB scale), structural vegetation indicator"
    ),
    "rvi": CanonicalVariable(
        name="rvi",
        units="unitless",
        valid_min=0.0,
        valid_max=1.5,
        category="sar",
        description="Radar Vegetation Index (4*VH / (VV + VH)), cloud-penetrating biomass proxy"
    ),

    # Thermal Variables (MODIS / VIIRS / Landsat / ECOSTRESS)
    "lst_kelvin": CanonicalVariable(
        name="lst_kelvin",
        units="K",
        valid_min=220.0,
        valid_max=350.0,
        category="thermal",
        description="Land Surface Temperature in Kelvin"
    ),
    "lst_anomaly_delta_t": CanonicalVariable(
        name="lst_anomaly_delta_t",
        units="K",
        valid_min=-25.0,
        valid_max=25.0,
        category="thermal",
        description="Canopy thermal anomaly (LST - T_air_2m), proxy for stomatal transpirational cooling failure"
    ),

    # Meteorological / Atmospheric Variables (ERA5-Land)
    "t2m_max": CanonicalVariable(
        name="t2m_max",
        units="K",
        valid_min=220.0,
        valid_max=335.0,
        category="meteorology",
        description="Daily maximum 2m air temperature"
    ),
    "t2m_min": CanonicalVariable(
        name="t2m_min",
        units="K",
        valid_min=215.0,
        valid_max=325.0,
        category="meteorology",
        description="Daily minimum 2m air temperature"
    ),
    "vpd_kpa": CanonicalVariable(
        name="vpd_kpa",
        units="kPa",
        valid_min=0.0,
        valid_max=12.0,
        category="meteorology",
        description="Vapor Pressure Deficit, atmospheric evaporative demand"
    ),
    "solar_radiation_mj": CanonicalVariable(
        name="solar_radiation_mj",
        units="MJ/m^2/day",
        valid_min=0.0,
        valid_max=45.0,
        category="meteorology",
        description="Surface downwelling shortwave solar radiation"
    ),
    "precipitation_mm": CanonicalVariable(
        name="precipitation_mm",
        units="mm/day",
        valid_min=0.0,
        valid_max=500.0,
        category="meteorology",
        description="Total daily precipitation"
    ),
    "root_zone_soil_moisture": CanonicalVariable(
        name="root_zone_soil_moisture",
        units="m^3/m^3",
        valid_min=0.0,
        valid_max=0.8,
        category="meteorology",
        description="Volumetric soil water in root zone (0-100 cm depth)"
    ),

    # Static Edaphic & Phenological Context Variables
    "awc_mm": CanonicalVariable(
        name="awc_mm",
        units="mm",
        valid_min=0.0,
        valid_max=400.0,
        category="context",
        description="Soil Available Water Capacity to 100 cm depth (SoilGrids 250m)"
    ),
    "clay_fraction": CanonicalVariable(
        name="clay_fraction",
        units="percent",
        valid_min=0.0,
        valid_max=100.0,
        category="context",
        description="Clay content in topsoil"
    ),
    "sand_fraction": CanonicalVariable(
        name="sand_fraction",
        units="percent",
        valid_min=0.0,
        valid_max=100.0,
        category="context",
        description="Sand content in topsoil"
    ),
    "cropland_mask": CanonicalVariable(
        name="cropland_mask",
        units="binary",
        valid_min=0.0,
        valid_max=1.0,
        category="context",
        description="Binary active cropland flag (1 = cropland, 0 = non-cropland)"
    ),
    "phenology_stage_phi": CanonicalVariable(
        name="phenology_stage_phi",
        units="unitless",
        valid_min=0.0,
        valid_max=1.0,
        category="phenology",
        description="Continuous phenological stage: 0=SOS, 0.5=Peak, 1=EOS"
    ),
}


@dataclass
class ObservationRecord:
    """
    The fundamental canonical observation record conforming to Data Contract v0.1.
    All sensor feeds map strictly to this record before entering the state cube.
    """
    location: Tuple[float, float]       # (latitude, longitude) in WGS84
    timestamp: datetime                 # UTC timestamp
    sensor: SensorType                  # Enum SensorType
    variable: str                       # Must match a CANONICAL_VARIABLES key
    value: float                        # Physically calibrated scalar value
    uncertainty: float                  # 1-sigma uncertainty estimate
    quality_flag: QualityFlag           # Bitmask of QualityFlag
    spatial_resolution_m: float         # Native pixel resolution (e.g. 10.0, 250.0, 9000.0)
    temporal_resolution_h: float        # Native temporal cadence in hours
    source_version: str                 # Dataset / processor baseline version

    def is_valid_cropland_obs(self) -> bool:
        """Returns True if observation is clean, unobstructed, and over active cropland."""
        invalid_bits = (
            QualityFlag.CLOUD
            | QualityFlag.SHADOW
            | QualityFlag.SNOW_ICE
            | QualityFlag.MISSING
            | QualityFlag.WATER_BODY
            | QualityFlag.NON_CROPLAND
            | QualityFlag.SENSOR_ANOMALY
        )
        return (self.quality_flag & invalid_bits) == QualityFlag.VALID


@dataclass
class AgriStateCubeMetadata:
    """Metadata describing a harmonized Common Agricultural State Cube."""
    testbed_id: str
    grid_resolution_m: float            # Nominal GASSL resolution (default 250.0m)
    crs: str                            # e.g., 'EPSG:6933' (Global Equal Area) or 'EPSG:4326'
    bounds: Tuple[float, float, float, float]  # (min_lon, min_lat, max_lon, max_lat)
    grid_shape: Tuple[int, int]         # (num_y, num_x)
    time_steps: List[str]               # ISO-8601 strings for each daily step
    variables: List[str]                # List of canonical variable names included
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
