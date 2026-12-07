"""
Earth One — Module 6 Biophysical Prior Engine
Continuous Crop Coefficient Trajectory Kc(Phi)
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Optional
import numpy as np


@dataclass(frozen=True)
class CropKcParams:
    """Standard FAO-56 crop coefficient parameters."""
    kc_ini: float = 0.30   # Initial stage (bare soil / emergence)
    kc_mid: float = 1.15   # Mid-season peak (full canopy cover, flowering)
    kc_end: float = 0.40   # End-season maturity / senescence
    depletion_fraction_p: float = 0.55  # Fraction of AWC that can be depleted before stress


CROP_KC_PROFILES: Dict[str, CropKcParams] = {
    "general_crop": CropKcParams(kc_ini=0.30, kc_mid=1.15, kc_end=0.40, depletion_fraction_p=0.55),
    "maize": CropKcParams(kc_ini=0.30, kc_mid=1.20, kc_end=0.35, depletion_fraction_p=0.55),
    "soybean": CropKcParams(kc_ini=0.35, kc_mid=1.15, kc_end=0.40, depletion_fraction_p=0.50),
    "wheat": CropKcParams(kc_ini=0.30, kc_mid=1.15, kc_end=0.30, depletion_fraction_p=0.55),
    "rice": CropKcParams(kc_ini=1.05, kc_mid=1.20, kc_end=0.90, depletion_fraction_p=0.20),  # Flooded paddy
}


class CropCoefficientModel:
    """
    Computes potential crop coefficient Kc as a continuous, smooth function
    of the phenological progress stage Phi in [0, 1].
    """

    @staticmethod
    def get_kc(
        phi: float,
        is_in_season: bool = True,
        profile: Optional[CropKcParams] = None,
    ) -> float:
        """
        Compute continuous Kc for given phenology stage Phi.
        
        Args:
            phi: Continuous phenology stage in [0.0, 1.0] (0=SOS, 0.5=Peak, 1=EOS)
            is_in_season: Boolean indicating if crop is currently in active growing season
            profile: Optional CropKcParams; defaults to general crop profile
            
        Returns:
            Scalar Kc value
        """
        if not is_in_season or phi <= 0.0 or phi >= 1.0:
            return 0.15  # Residual bare soil evaporation coefficient

        params = profile if profile is not None else CROP_KC_PROFILES["general_crop"]

        # Vegetative growth phase: SOS (0.0) -> Peak (0.5)
        if phi <= 0.5:
            weight = np.sin(np.pi * phi)  # 0.0 at phi=0, 1.0 at phi=0.5
            kc = params.kc_ini + (params.kc_mid - params.kc_ini) * weight
        # Reproductive / Senescence phase: Peak (0.5) -> Harvest (1.0)
        else:
            weight = np.sin(np.pi * phi)  # 1.0 at phi=0.5, 0.0 at phi=1.0
            kc = params.kc_end + (params.kc_mid - params.kc_end) * weight

        return float(np.clip(kc, 0.10, 1.40))

    @classmethod
    def compute_crop_water_demand(
        cls,
        et0_mm_day: float,
        phi: float,
        is_in_season: bool = True,
        profile: Optional[CropKcParams] = None,
    ) -> float:
        """Potential crop evapotranspiration ETc = Kc(Phi) * ET0 (mm/day)."""
        kc = cls.get_kc(phi, is_in_season=is_in_season, profile=profile)
        return float(round(kc * et0_mm_day, 3))
