"""
Earth One — Module 6 Stress Model
Hybrid Biophysical-ML Baseline Engine Ŷ = Y_phys + ΔY_ML
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Tuple, Optional
import numpy as np

from ..biophysical_prior.biophysical_expectation import (
    BiophysicalExpectationEngine,
    BiophysicalExpectationRecord,
    AnomalyInnovationVector,
)
from .ml_residual import MLResidualModel, MLResidualCorrections


@dataclass(frozen=True)
class HybridExpectedState:
    """The complete expected healthy agricultural state Ŷ(p, t)."""
    phi: float
    et0_mm: float
    etc_demand_mm: float
    ks_stress: float
    lai_expected: float
    nirv_expected: float
    ndre_expected: float
    ndwi_expected: float
    delta_t_expected: float
    gamma0_vh_expected: float
    ml_residuals: MLResidualCorrections


class HybridBaselineEngine:
    """
    Integrates the reduced-order physical prior engine with the ML residual
    model to generate the unified expected state Ŷ(p, t) and extract calibrated
    innovations ε(p, t) = Y_obs - Ŷ.
    """

    def __init__(
        self,
        awc_mm: float = 180.0,
        crop_type: str = "general_crop",
        clay_pct: float = 25.0,
        sand_pct: float = 35.0,
    ):
        self.phys_engine = BiophysicalExpectationEngine(awc_mm=awc_mm, crop_type=crop_type)
        self.ml_model = MLResidualModel(crop_type=crop_type)
        self.awc_mm = awc_mm
        self.clay_pct = clay_pct
        self.sand_pct = sand_pct

    def compute_hybrid_expectation(
        self,
        t2m_max_k: float,
        t2m_min_k: float,
        solar_radiation_mj: float,
        vpd_kpa: float,
        precipitation_mm: float,
        phi: float,
        is_in_season: bool = True,
        antecedent_precip_30d: float = 80.0,
        antecedent_t_mean_c: float = 22.0,
    ) -> HybridExpectedState:
        """
        Compute combined expected state Ŷ = Y_phys + ΔY_ML.
        """
        # 1. Physics expectation Y_phys
        phys_exp = self.phys_engine.compute_daily_expectation(
            t2m_max_k=t2m_max_k,
            t2m_min_k=t2m_min_k,
            solar_radiation_mj=solar_radiation_mj,
            vpd_kpa=vpd_kpa,
            precipitation_mm=precipitation_mm,
            phi=phi,
            is_in_season=is_in_season,
        )

        # 2. ML residual correction ΔY_ML
        ml_res = self.ml_model.predict_residuals(
            phi=phi,
            awc_mm=self.awc_mm,
            clay_pct=self.clay_pct,
            sand_pct=self.sand_pct,
            antecedent_t_mean_c=antecedent_t_mean_c,
            antecedent_precip_mm=antecedent_precip_30d,
            antecedent_vpd_kpa=vpd_kpa,
        )

        # 3. Additive fusion with physical bounds clipping
        nirv_hat = float(np.clip(phys_exp.nirv_expected + ml_res.delta_nirv, 0.02, 0.85))
        ndre_hat = float(np.clip(phys_exp.ndre_expected + ml_res.delta_ndre, 0.10, 0.85))
        ndwi_hat = float(np.clip(phys_exp.ndwi_expected + ml_res.delta_ndwi, -0.30, 0.60))
        delta_t_hat = float(phys_exp.delta_t_expected + ml_res.delta_canopy_t)
        sar_vh_hat = float(phys_exp.gamma0_vh_expected + ml_res.delta_gamma0_vh)

        return HybridExpectedState(
            phi=phys_exp.phi,
            et0_mm=phys_exp.et0_mm,
            etc_demand_mm=phys_exp.etc_demand_mm,
            ks_stress=phys_exp.ks_stress,
            lai_expected=phys_exp.lai_expected,
            nirv_expected=round(nirv_hat, 4),
            ndre_expected=round(ndre_hat, 4),
            ndwi_expected=round(ndwi_hat, 4),
            delta_t_expected=round(delta_t_hat, 2),
            gamma0_vh_expected=round(sar_vh_hat, 2),
            ml_residuals=ml_res,
        )

    def extract_innovations(
        self,
        observed_nirv: float,
        observed_ndre: float,
        observed_ndwi: float,
        observed_delta_t: float,
        observed_gamma0_vh: float,
        hybrid_expected: HybridExpectedState,
    ) -> AnomalyInnovationVector:
        """
        Extract innovation vector relative to hybrid expectation:
        epsilon = Y_observed - Ŷ.
        """
        return AnomalyInnovationVector(
            nirv_innovation=round(observed_nirv - hybrid_expected.nirv_expected, 4),
            ndre_innovation=round(observed_ndre - hybrid_expected.ndre_expected, 4),
            ndwi_innovation=round(observed_ndwi - hybrid_expected.ndwi_expected, 4),
            delta_t_innovation=round(observed_delta_t - hybrid_expected.delta_t_expected, 2),
            gamma0_vh_innovation=round(observed_gamma0_vh - hybrid_expected.gamma0_vh_expected, 2),
            ks_stress_driver=hybrid_expected.ks_stress,
        )
