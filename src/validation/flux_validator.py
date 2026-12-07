"""
Earth One — Module 6 Validation Package
Tier-1 Eddy Covariance Flux Validation Engine
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Tuple, List, Optional
import numpy as np
from scipy.stats import pearsonr, spearmanr


@dataclass(frozen=True)
class DailyFluxObservation:
    """Daily eddy covariance tower flux measurement."""
    date_iso: str
    gpp_g_c_m2_day: float       # Gross Primary Productivity (g C / m^2 / day)
    et_actual_mm: float         # Actual Evapotranspiration from Latent Heat (mm/day)
    pet_potential_mm: float     # Potential Evapotranspiration (mm/day)

    @property
    def evaporative_stress_index(self) -> float:
        """ESI = 1.0 - ET / PET in [0.0, 1.0]. Higher values indicate severe drought."""
        if self.pet_potential_mm <= 0:
            return 0.0
        esi = 1.0 - (self.et_actual_mm / self.pet_potential_mm)
        return float(np.clip(esi, 0.0, 1.0))


@dataclass(frozen=True)
class FluxValidationReport:
    """Quantitative validation results against an agricultural eddy covariance tower."""
    tower_site_id: str
    num_days_evaluated: int
    pearson_r_esi: float            # Correlation between GASI and Tower ESI (Target >= 0.70)
    p_value_esi: float
    spearman_rho_esi: float
    pearson_r_gpp_deficit: float    # Correlation between GASI and GPP collapse
    detection_auroc: float          # Discrimination of severe flux drought (ESI >= 0.50)
    target_criterion_met: bool      # True if pearson_r >= 0.70

    def to_dict(self) -> Dict[str, float | str | int | bool]:
        return {
            "tower_site_id": self.tower_site_id,
            "num_days_evaluated": self.num_days_evaluated,
            "pearson_r_esi": round(self.pearson_r_esi, 4),
            "p_value_esi": float(f"{self.p_value_esi:.4e}"),
            "spearman_rho_esi": round(self.spearman_rho_esi, 4),
            "pearson_r_gpp_deficit": round(self.pearson_r_gpp_deficit, 4),
            "detection_auroc": round(self.detection_auroc, 4),
            "target_criterion_met": self.target_criterion_met,
        }


class FluxTowerValidator:
    """
    Validates Earth One satellite-derived GASI against in-situ eddy covariance
    flux tower measurements (AmeriFlux, ICOS, OzFlux).
    """

    def __init__(self, target_r_threshold: float = 0.70):
        self.target_r_threshold = target_r_threshold

    def validate(
        self,
        tower_site_id: str,
        tower_fluxes: List[DailyFluxObservation],
        gasi_predictions: np.ndarray,  # 1D array of daily P(stress) or GASI severity
    ) -> FluxValidationReport:
        """
        Compute quantitative correlation and event detection accuracy.
        """
        N = len(tower_fluxes)
        if N != len(gasi_predictions):
            raise ValueError(f"Mismatch: {N} tower records vs {len(gasi_predictions)} GASI predictions")

        esi_series = np.array([f.evaporative_stress_index for f in tower_fluxes], dtype=float)
        gpp_series = np.array([f.gpp_g_c_m2_day for f in tower_fluxes], dtype=float)
        gasi_arr = np.asarray(gasi_predictions, dtype=float)

        # 1. Pearson and Spearman correlation against Tower ESI
        r_esi, p_esi = pearsonr(gasi_arr, esi_series)
        rho_esi, _ = spearmanr(gasi_arr, esi_series)

        # 2. Correlation against GPP deficit (-GPP)
        # Expected baseline GPP peak ~ 12-14 g C/m^2/day for healthy maize
        max_gpp = max(1.0, np.max(gpp_series))
        gpp_deficit = max_gpp - gpp_series
        r_gpp, _ = pearsonr(gasi_arr, gpp_deficit)

        # 3. AUROC for detecting severe flux drought (ESI >= 0.50)
        from sklearn.metrics import roc_auc_score
        y_true_drought = (esi_series >= 0.50).astype(int)
        if len(np.unique(y_true_drought)) > 1:
            auroc = float(roc_auc_score(y_true_drought, gasi_arr))
        else:
            auroc = 1.0

        met = bool(r_esi >= self.target_r_threshold)

        return FluxValidationReport(
            tower_site_id=tower_site_id,
            num_days_evaluated=N,
            pearson_r_esi=float(r_esi),
            p_value_esi=float(p_esi),
            spearman_rho_esi=float(rho_esi),
            pearson_r_gpp_deficit=float(r_gpp),
            detection_auroc=float(auroc),
            target_criterion_met=met,
        )
