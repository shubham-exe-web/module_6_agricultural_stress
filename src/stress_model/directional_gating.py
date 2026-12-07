"""
Earth One — Module 6 Stress Model
Directional Biophysical Gating Layer
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Optional
import numpy as np


@dataclass(frozen=True)
class GatedStressDeficits:
    """Standardized directional stress deficits z_k^-."""
    z_nirv_deficit: float        # Normalized photosynthetic deficit
    z_ndre_deficit: float        # Normalized chlorophyll deficit
    z_ndwi_deficit: float        # Normalized canopy moisture deficit
    z_thermal_excess: float      # Normalized canopy temperature elevation (transpirational shutdown)
    z_sar_vh_deficit: float      # Normalized radar volume scattering drop
    z_soil_water_deficit: float  # Normalized root-zone hydraulic deficit (1 - Ks)

    def to_array(self) -> np.ndarray:
        return np.array([
            self.z_nirv_deficit,
            self.z_ndre_deficit,
            self.z_ndwi_deficit,
            self.z_thermal_excess,
            self.z_sar_vh_deficit,
            self.z_soil_water_deficit,
        ], dtype=np.float32)


class DirectionalBiophysicalGating:
    """
    Applies asymmetric directional rectification to multi-sensor biophysical residuals:
    Deficits in canopy vigor, chlorophyll, water, and SAR backscatter, plus excess canopy
    heating, drive stress evidence.
    Positive vigor departures (surplus rain, early greening) are clipped to zero stress penalty.
    """

    # Reference standard deviations for normalization
    SIGMA_NIRV = 0.08
    SIGMA_NDRE = 0.10
    SIGMA_NDWI = 0.10
    SIGMA_DELTA_T = 2.0  # Kelvin
    SIGMA_SAR_VH = 1.8   # dB
    SIGMA_SOIL_W = 0.35  # fraction

    @classmethod
    def gate_innovations(
        cls,
        nirv_innovation: float,
        ndre_innovation: float,
        ndwi_innovation: float,
        delta_t_innovation: float,
        gamma0_vh_innovation: float,
        ks_stress: float,
        is_cloudy: bool = False,
    ) -> GatedStressDeficits:
        """
        Compute rectified, standardized stress deficits z_k^-.
        
        Args:
            nirv_innovation: Y_obs - Y_exp for NIRv
            ndre_innovation: Y_obs - Y_exp for NDRE
            ndwi_innovation: Y_obs - Y_exp for NDWI
            delta_t_innovation: Y_obs - Y_exp for Delta_T (K)
            gamma0_vh_innovation: Y_obs - Y_exp for SAR VH (dB)
            ks_stress: Physical water stress factor Ks in [0, 1]
            is_cloudy: If True, optical deficits are zeroed out (handled by weight reallocator)
        """
        # 1. Optical deficits (negative innovation indicates stress)
        if not is_cloudy:
            z_nirv = float(max(0.0, -nirv_innovation) / cls.SIGMA_NIRV)
            z_ndre = float(max(0.0, -ndre_innovation) / cls.SIGMA_NDRE)
            z_ndwi = float(max(0.0, -ndwi_innovation) / cls.SIGMA_NDWI)
        else:
            z_nirv = 0.0
            z_ndre = 0.0
            z_ndwi = 0.0

        # 2. Thermal excess (positive innovation indicates canopy heating / transpirational closure)
        z_therm = float(max(0.0, delta_t_innovation) / cls.SIGMA_DELTA_T)

        # 3. SAR backscatter deficit (negative innovation indicates loss of structural biomass/dielectric moisture)
        z_sar = float(max(0.0, -gamma0_vh_innovation) / cls.SIGMA_SAR_VH)

        # 4. Soil water deficit (1 - Ks)
        soil_deficit = max(0.0, 1.0 - ks_stress)
        z_soil = float(soil_deficit / cls.SIGMA_SOIL_W)

        return GatedStressDeficits(
            z_nirv_deficit=round(z_nirv, 4),
            z_ndre_deficit=round(z_ndre, 4),
            z_ndwi_deficit=round(z_ndwi, 4),
            z_thermal_excess=round(z_therm, 4),
            z_sar_vh_deficit=round(z_sar, 4),
            z_soil_water_deficit=round(z_soil, 4),
        )
