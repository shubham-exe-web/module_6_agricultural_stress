"""
Earth One — Module 6: Paper 6.3 Probabilistic Stress Attribution
Biophysical Factor Disentanglement & Anomaly Decomposition
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Any
import numpy as np

from ..stress_model.directional_gating import GatedStressDeficits


@dataclass(frozen=True)
class FactorDecomposition:
    """Relative contribution of each biophysical subsystem to total stress deficit."""
    hydraulic_fraction: float       # Soil moisture depletion & Ks drop
    thermal_fraction: float         # Canopy overheating & Delta T elevation
    optical_chlorosis_fraction: float  # NIRv / NDRE pigment breakdown
    microwave_dielectric_fraction: float  # SAR structural & moisture loss
    total_deficit_magnitude: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "hydraulic_fraction": round(self.hydraulic_fraction, 4),
            "thermal_fraction": round(self.thermal_fraction, 4),
            "optical_chlorosis_fraction": round(self.optical_chlorosis_fraction, 4),
            "microwave_dielectric_fraction": round(self.microwave_dielectric_fraction, 4),
            "total_deficit_magnitude": round(self.total_deficit_magnitude, 4),
        }


class BiophysicalDisentangler:
    """
    Decomposes multi-sensor gated stress deficits into subsystem fractions.
    Provides interpretable diagnostics for agricultural decision-makers.
    """

    @staticmethod
    def decompose(deficits: GatedStressDeficits) -> FactorDecomposition:
        """
        Decompose deficits into four biophysical subsystems:
        1. Hydraulic (Ks deficit)
        2. Thermal (Delta T heating)
        3. Optical (NIRv + NDRE + NDWI)
        4. Microwave (Gamma0 VH drop)
        """
        w_hyd = float(deficits.z_soil_water_deficit)
        w_therm = float(deficits.z_thermal_excess)
        w_opt = float((deficits.z_nirv_deficit + deficits.z_ndre_deficit + deficits.z_ndwi_deficit) / 3.0)
        w_sar = float(deficits.z_sar_vh_deficit)

        total = w_hyd + w_therm + w_opt + w_sar
        if total < 1e-6:
            return FactorDecomposition(
                hydraulic_fraction=0.25,
                thermal_fraction=0.25,
                optical_chlorosis_fraction=0.25,
                microwave_dielectric_fraction=0.25,
                total_deficit_magnitude=0.0,
            )

        return FactorDecomposition(
            hydraulic_fraction=float(w_hyd / total),
            thermal_fraction=float(w_therm / total),
            optical_chlorosis_fraction=float(w_opt / total),
            microwave_dielectric_fraction=float(w_sar / total),
            total_deficit_magnitude=float(total),
        )
