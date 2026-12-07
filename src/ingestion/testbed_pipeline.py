"""
Earth One — Module 6 Multi-Sensor Pipeline
Unified Ingestion and State Cube Construction Pipeline
Operates with ZERO region-specific branching across any agro-ecological testbed.
"""

from __future__ import annotations
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Dict, Any, List, Tuple
import numpy as np

from ..contract.schema import (
    ObservationRecord,
    SensorType,
    QualityFlag,
    CANONICAL_VARIABLES,
)
from ..contract.validator import ContractValidator, ValidationReport
from .sentinel2_adapter import Sentinel2Adapter
from .sentinel1_adapter import Sentinel1SARAdapter
from .thermal_adapter import ThermalLSTAdapter
from .era5_adapter import ERA5LandAdapter
from .context_adapter import ContextAdapter
from ..phenology.stage import PhenologyNormalizer, CropCalendarPrior
from ..harmonization.grid import GASSLGridDef
from ..harmonization.temporal import DailyTimeline
from ..harmonization.cube import AgriStateCube, AgriStateCubeBuilder


class UnifiedTestbedPipeline:
    """
    Unified, region-agnostic pipeline for ingesting multi-sensor observations
    and assembling the canonical Agricultural State Cube.
    """

    def __init__(self, testbed_id: str, grid: GASSLGridDef, timeline: DailyTimeline):
        self.testbed_id = testbed_id
        self.grid = grid
        self.timeline = timeline

        # Initialize standard adapters
        self.s2_adapter = Sentinel2Adapter()
        self.s1_adapter = Sentinel1SARAdapter()
        self.thermal_adapter = ThermalLSTAdapter()
        self.era5_adapter = ERA5LandAdapter()
        self.context_adapter = ContextAdapter()

    def generate_simulated_stream(
        self,
        center_lat: float,
        center_lon: float,
        calendar: CropCalendarPrior,
        mean_cloud_prob: float = 0.25,
        stress_event_window: Tuple[int, int] = (-1, -1),  # (start_day_idx, end_day_idx)
        optical_lag_days: int = 0,
    ) -> List[ObservationRecord]:
        """
        Generates realistic multi-sensor feeds adhering strictly to physical dynamics:
        - Daily ERA5-Land (air temp, VPD, radiation, precip, soil moisture)
        - 5-day Sentinel-2 passes with realistic cloud gaps
        - 6-day Sentinel-1 SAR passes (unobstructed by clouds)
        - Thermal LST passes with canopy temperature elevation during stress
        - SoilGrids edaphic context and cropland mask
        - Phenology normalization Phi(p, t)
        - optical_lag_days: models the physical lag before foliar chlorosis collapses
        """
        np.random.seed(42)  # Deterministic repeatability
        records: List[ObservationRecord] = []
        loc = (center_lat, center_lon)

        # 1. Ingest static context layers
        context_raw = {
            "location": loc,
            "timestamp": datetime.combine(self.timeline.start_date, datetime.min.time()),
            "awc_mm": 180.0,
            "clay_fraction": 28.0,
            "sand_fraction": 35.0,
            "is_cropland": 1.0,
        }
        records.extend(self.context_adapter.ingest(context_raw))

        # Baseline canopy vigor state
        current_canopy_biomass = 0.1

        for day_idx, cur_date in enumerate(self.timeline.dates):
            cur_dt = datetime.combine(cur_date, datetime.min.time())
            doy = cur_date.timetuple().tm_yday

            # (a) Phenology normalization
            phi_rec = PhenologyNormalizer.create_observation_record(
                location=loc,
                target_date=cur_dt,
                calendar=calendar,
                spatial_res_m=250.0,
            )
            records.append(phi_rec)
            phi = phi_rec.value

            # Check if simulated drought/stress event is active
            in_stress = (stress_event_window[0] <= day_idx <= stress_event_window[1])
            in_optical_stress = (
                stress_event_window[0] + optical_lag_days <= day_idx <= stress_event_window[1]
            )

            # (b) Daily ERA5-Land forcing
            base_temp_k = 295.0 + 10.0 * np.sin(2.0 * np.pi * (doy - 100) / 365.0)
            t_max = base_temp_k + (5.0 if in_stress else 0.0) + np.random.normal(0, 1.5)
            t_min = t_max - 10.0 - np.random.uniform(0, 2.0)
            vpd = (3.2 if in_stress else 1.4) + np.random.uniform(0, 0.4)
            solar_rad = (26.0 if in_stress else 20.0) + np.random.uniform(-2, 2)
            precip = 0.0 if in_stress else (np.random.exponential(4.0) if np.random.rand() < 0.25 else 0.0)
            rz_sm = (0.12 if in_stress else 0.32) + np.random.uniform(-0.02, 0.02)

            era5_raw = {
                "location": loc,
                "timestamp": cur_dt,
                "t2m_max": t_max,
                "t2m_min": t_min,
                "vpd_kpa": vpd,
                "solar_radiation_mj": solar_rad,
                "precipitation_mm": precip,
                "root_zone_soil_moisture": rz_sm,
            }
            records.extend(self.era5_adapter.ingest(era5_raw))

            # Update canopy state based on phenology and stress
            expected_lai = 4.5 * np.sin(np.pi * phi) if (0.0 < phi < 1.0) else 0.2
            if in_optical_stress:
                current_canopy_biomass = max(0.1, expected_lai * 0.55)  # Canopy suppression
            else:
                current_canopy_biomass = expected_lai

            # (c) Sentinel-2 pass (~every 5 days)
            if day_idx % 5 == 0:
                is_cloudy = np.random.rand() < mean_cloud_prob
                scl = 9 if is_cloudy else 4  # Cloud High Prob vs Clear Vegetation
                # Spectral reflectances
                b4_red = 0.12 if in_optical_stress else 0.04
                b8_nir = 0.28 if in_optical_stress else (0.10 + 0.08 * current_canopy_biomass)
                b5_re1 = 0.14 if in_optical_stress else 0.08
                b11_swir = 0.22 if in_optical_stress else 0.11

                s2_raw = {
                    "location": loc,
                    "timestamp": cur_dt,
                    "bands": {"b4": b4_red, "b5": b5_re1, "b8": b8_nir, "b11": b11_swir},
                    "scl": scl,
                }
                records.extend(self.s2_adapter.ingest(s2_raw))

            # (d) Sentinel-1 SAR pass (~every 6 days, all-weather)
            if day_idx % 6 == 0:
                # Volume scattering increases with canopy biomass
                base_vh = -20.0 + 1.8 * current_canopy_biomass
                base_vv = -12.0 + 1.0 * current_canopy_biomass
                if in_stress:
                    base_vh -= 2.5  # Dielectric canopy moisture drop and leaf wilting
                s1_raw = {
                    "location": loc,
                    "timestamp": cur_dt,
                    "gamma0_vv_db": base_vv,
                    "gamma0_vh_db": base_vh,
                }
                records.extend(self.s1_adapter.ingest(s1_raw))

            # (e) Thermal LST pass (~every 2-3 days)
            if day_idx % 2 == 0:
                # Canopy temperature anomaly: higher when stomata close under stress
                delta_t = 4.5 if in_stress else -1.5  # Stomatal shutdown heating vs transpirational cooling
                lst_k = t_max + delta_t
                thermal_raw = {
                    "location": loc,
                    "timestamp": cur_dt,
                    "lst_kelvin": lst_k,
                    "t2m_air_kelvin": t_max,
                    "is_cloudy": (np.random.rand() < mean_cloud_prob),
                }
                records.extend(self.thermal_adapter.ingest(thermal_raw))

        return records

    def run_pipeline(
        self,
        records: List[ObservationRecord],
        strict_validation: bool = True,
    ) -> Tuple[AgriStateCube, ValidationReport]:
        """
        Validates records, verifies Data Contract v0.1 compliance,
        and constructs the harmonized AgriStateCube.
        """
        report = ContractValidator.batch_validate(records, strict=strict_validation)

        builder = AgriStateCubeBuilder(
            testbed_id=self.testbed_id,
            grid=self.grid,
            timeline=self.timeline,
        )
        builder.add_records(records)
        cube = builder.build(forward_persist_asynchronous=True)

        return (cube, report)
