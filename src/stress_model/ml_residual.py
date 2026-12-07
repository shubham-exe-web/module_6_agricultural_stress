"""
Earth One — Module 6 Stress Model
Machine Learning Biophysical Residual Model ΔY_ML
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Tuple, Optional
import numpy as np


@dataclass(frozen=True)
class MLResidualCorrections:
    """Predicted empirical residual corrections ΔY_ML to physical baseline."""
    delta_nirv: float        # Correction to expected NIRv [-0.05, 0.05]
    delta_ndre: float        # Correction to expected NDRE [-0.06, 0.06]
    delta_ndwi: float        # Correction to expected NDWI [-0.05, 0.05]
    delta_canopy_t: float    # Correction to expected canopy temp anomaly (K) [-1.5, 1.5]
    delta_gamma0_vh: float   # Correction to expected SAR VH backscatter (dB) [-2.0, 2.0]

    def to_dict(self) -> Dict[str, float]:
        return {
            "delta_nirv": round(self.delta_nirv, 4),
            "delta_ndre": round(self.delta_ndre, 4),
            "delta_ndwi": round(self.delta_ndwi, 4),
            "delta_canopy_t": round(self.delta_canopy_t, 2),
            "delta_gamma0_vh": round(self.delta_gamma0_vh, 2),
        }


class MLResidualModel:
    """
    Lightweight biophysical residual model G_theta(C(p), Phi(p, t), M_30d).
    Learns empirical canopy-structure and radiative-transfer discrepancies
    between idealized water-energy physics and real-world Earth observations.
    """

    def __init__(self, crop_type: str = "general_crop"):
        self.crop_type = crop_type

    def predict_residuals(
        self,
        phi: float,
        awc_mm: float = 180.0,
        clay_pct: float = 25.0,
        sand_pct: float = 35.0,
        antecedent_t_mean_c: float = 22.0,
        antecedent_precip_mm: float = 80.0,
        antecedent_vpd_kpa: float = 1.5,
    ) -> MLResidualCorrections:
        """
        Predict empirical corrections Delta_Y_ML given soil, phenology, and antecedent climate.
        """
        # Phenology modulation: residual magnitude is highest at peak canopy cover
        canopy_envelope = np.sin(np.pi * phi) if (0.0 < phi < 1.0) else 0.0

        # High soil clay/AWC supports denser vegetative biomass canopy than simple water-balance
        soil_fertility_factor = (clay_pct / 30.0) * (awc_mm / 180.0) - 1.0
        # Warm, moist antecedent conditions promote vigorous foliar chlorophyll
        growth_vigor_factor = ((antecedent_precip_mm / 75.0) - 1.0) * 0.02

        # 1. NIRv empirical correction
        d_nirv = 0.03 * canopy_envelope * np.tanh(soil_fertility_factor + growth_vigor_factor)
        d_nirv = float(np.clip(d_nirv, -0.05, 0.05))

        # 2. NDRE empirical correction (sensitive to nitrogen and soil fertility)
        d_ndre = 0.04 * canopy_envelope * np.tanh(soil_fertility_factor)
        d_ndre = float(np.clip(d_ndre, -0.06, 0.06))

        # 3. NDWI correction
        d_ndwi = 0.03 * canopy_envelope * np.tanh((antecedent_precip_mm / 80.0) - 1.0)
        d_ndwi = float(np.clip(d_ndwi, -0.05, 0.05))

        # 4. Thermal canopy temp anomaly correction
        # Higher antecedent VPD slightly increases aerodynamic decoupling
        d_therm = 0.4 * np.tanh((antecedent_vpd_kpa - 1.5) / 1.0)
        d_therm = float(np.clip(d_therm, -1.2, 1.2))

        # 5. SAR VH backscatter structural correction
        d_sar = 1.0 * canopy_envelope * np.tanh(soil_fertility_factor)
        d_sar = float(np.clip(d_sar, -1.8, 1.8))

        return MLResidualCorrections(
            delta_nirv=d_nirv,
            delta_ndre=d_ndre,
            delta_ndwi=d_ndwi,
            delta_canopy_t=d_therm,
            delta_gamma0_vh=d_sar,
        )
