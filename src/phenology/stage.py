"""
Earth One — Module 6 Phenology Package
Continuous Phenological Stage Normalizer Phi(p, t)
"""

from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, date
from typing import Tuple, Optional
import numpy as np

from ..contract.schema import ObservationRecord, SensorType, QualityFlag


@dataclass(frozen=True)
class CropCalendarPrior:
    """
    Agro-ecological crop calendar window in Day of Year (DOY 1-366).
    Handles single seasons and winter/rabi seasons crossing calendar years.
    """
    sos_doy: int   # Start of Season (emergence/planting)
    pos_doy: int   # Peak of Season (maximum canopy / anthesis)
    eos_doy: int   # End of Season (maturity / harvest)
    crop_name: str = "general_crop"

    @property
    def crosses_year_boundary(self) -> bool:
        """True if the growing season wraps over Dec 31 -> Jan 1 (e.g. Winter Wheat / Rabi)."""
        return self.sos_doy > self.eos_doy or self.pos_doy < self.sos_doy


class PhenologyNormalizer:
    """
    Computes continuous phenological stage Phi(p, t) in [0.0, 1.0].
    Phi = 0.0 : Start of Season (Emergence)
    Phi = 0.5 : Peak Canopy (Anthesis / Grain Filling)
    Phi = 1.0 : End of Season (Physiological Maturity)
    Values outside the active season are mapped to 0.0 with inactive season flag.
    """

    @staticmethod
    def _normalize_doy(doy: int, ref_sos: int, crosses: bool) -> int:
        """Aligns DOY along an unbroken growing season axis starting at SOS."""
        if not crosses:
            return doy
        # If season crosses year boundary, DOYs after Jan 1 get +365
        return doy + 365 if doy < ref_sos else doy

    @classmethod
    def compute_phi(cls, target_date: datetime | date, calendar: CropCalendarPrior) -> Tuple[float, bool]:
        """
        Compute continuous phenological stage Phi in [0, 1].
        
        Returns:
            (phi_value, is_in_season)
        """
        doy = target_date.timetuple().tm_yday
        sos = calendar.sos_doy
        pos = calendar.pos_doy
        eos = calendar.eos_doy
        crosses = calendar.crosses_year_boundary

        # Project DOY onto unbroken timeline
        norm_sos = sos
        norm_pos = cls._normalize_doy(pos, sos, crosses)
        norm_eos = cls._normalize_doy(eos, sos, crosses)
        norm_doy = cls._normalize_doy(doy, sos, crosses)

        # Check if currently within active growing season
        if norm_doy < norm_sos or norm_doy > norm_eos:
            # Check secondary window if crossing year
            if crosses and (doy + 365 <= norm_eos):
                norm_doy = doy + 365
            else:
                return (0.0, False)

        # Vegetative phase: SOS -> POS (mapped to 0.0 -> 0.5)
        if norm_doy <= norm_pos:
            denom = max(1, norm_pos - norm_sos)
            phi = 0.5 * ((norm_doy - norm_sos) / denom)
        # Reproductive / Maturation phase: POS -> EOS (mapped to 0.5 -> 1.0)
        else:
            denom = max(1, norm_eos - norm_pos)
            phi = 0.5 + 0.5 * ((norm_doy - norm_pos) / denom)

        return (float(np.clip(phi, 0.0, 1.0)), True)

    @classmethod
    def create_observation_record(
        cls,
        location: Tuple[float, float],
        target_date: datetime,
        calendar: CropCalendarPrior,
        spatial_res_m: float = 250.0,
    ) -> ObservationRecord:
        """Generate a canonical ObservationRecord for phenological stage Phi."""
        phi, in_season = cls.compute_phi(target_date, calendar)
        quality = QualityFlag.VALID if in_season else (QualityFlag.VALID | QualityFlag.NON_CROPLAND)

        return ObservationRecord(
            location=location,
            timestamp=target_date,
            sensor=SensorType.PHENOLOGY,
            variable="phenology_stage_phi",
            value=round(phi, 4),
            uncertainty=0.04,
            quality_flag=quality,
            spatial_resolution_m=spatial_res_m,
            temporal_resolution_h=24.0,
            source_version="EARTH_ONE_PHENOLOGY_HARMONIC_v1.0",
        )
