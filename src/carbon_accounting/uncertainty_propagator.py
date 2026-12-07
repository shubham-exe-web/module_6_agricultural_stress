"""
Earth One — Module 6: Paper 6.5 Carbon/GHG Accounting & Ledger Integration
Carbon Uncertainty Propagation Engine (Temporal Autocorrelation & Credible Bounds)
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


@dataclass(frozen=True)
class CarbonUncertaintyBounds:
    """Rigorous uncertainty envelope for agricultural carbon loss estimation."""
    mean_carbon_loss_t_c_ha: float      # Point estimate in tonnes C per hectare
    std_carbon_loss_t_c_ha: float       # Standard error incorporating temporal covariance
    ci_90_lower_t_c_ha: float           # 5th percentile lower bound
    ci_90_upper_t_c_ha: float           # 95th percentile upper bound
    mean_co2e_loss_t_ha: float          # Point estimate in tonnes CO2e per hectare
    ci_90_lower_co2e_t_ha: float        # 5th percentile lower bound CO2e
    ci_90_upper_co2e_t_ha: float        # 95th percentile upper bound CO2e
    relative_uncertainty_pct: float     # (std / mean) * 100

    def to_dict(self) -> Dict[str, float]:
        return {
            "mean_carbon_loss_t_c_ha": round(self.mean_carbon_loss_t_c_ha, 3),
            "std_carbon_loss_t_c_ha": round(self.std_carbon_loss_t_c_ha, 3),
            "ci_90_lower_t_c_ha": round(self.ci_90_lower_t_c_ha, 3),
            "ci_90_upper_t_c_ha": round(self.ci_90_upper_t_c_ha, 3),
            "mean_co2e_loss_t_ha": round(self.mean_co2e_loss_t_ha, 3),
            "ci_90_lower_co2e_t_ha": round(self.ci_90_lower_co2e_t_ha, 3),
            "ci_90_upper_co2e_t_ha": round(self.ci_90_upper_co2e_t_ha, 3),
            "relative_uncertainty_pct": round(self.relative_uncertainty_pct, 1),
        }


class CarbonUncertaintyPropagator:
    """
    Propagates epistemic and aleatoric uncertainties through multi-day stress events.
    Accounts for day-to-day temporal error autocorrelation (rho ~ 0.6) to avoid
    underestimating cumulative variance under the naive i.i.d. assumption.
    """

    C_TO_CO2E = 44.01 / 12.011

    @classmethod
    def propagate_cumulative_loss(
        cls,
        daily_carbon_losses_kg_c_ha: np.ndarray,
        base_fractional_error: float = 0.15,
        temporal_autocorr_rho: float = 0.60,
    ) -> CarbonUncertaintyBounds:
        """
        Compute cumulative carbon loss and its propagated uncertainty bounds.
        """
        losses = np.asarray(daily_carbon_losses_kg_c_ha, dtype=float)
        T = len(losses)

        if T == 0 or np.sum(losses) < 1e-4:
            return CarbonUncertaintyBounds(
                mean_carbon_loss_t_c_ha=0.0,
                std_carbon_loss_t_c_ha=0.0,
                ci_90_lower_t_c_ha=0.0,
                ci_90_upper_t_c_ha=0.0,
                mean_co2e_loss_t_ha=0.0,
                ci_90_lower_co2e_t_ha=0.0,
                ci_90_upper_co2e_t_ha=0.0,
                relative_uncertainty_pct=0.0,
            )

        # Convert daily kg C / ha to tonnes C / ha (1 tonne = 1000 kg)
        daily_tonnes_c = losses / 1000.0
        total_c = float(np.sum(daily_tonnes_c))

        # Daily standard deviations: sigma_t = base_fractional_error * loss_t
        sigmas = np.maximum(0.001, daily_tonnes_c * base_fractional_error)

        # Construct covariance matrix: Cov(i, j) = sigma_i * sigma_j * rho^|i - j|
        cov_matrix = np.zeros((T, T), dtype=float)
        for i in range(T):
            for j in range(T):
                cov_matrix[i, j] = sigmas[i] * sigmas[j] * (temporal_autocorr_rho ** abs(i - j))

        # Total variance: Var(sum) = sum_ij Cov(i, j)
        total_var = float(np.sum(cov_matrix))
        total_std = float(np.sqrt(max(1e-8, total_var)))

        # 90% Credible Interval: z = 1.645
        z_90 = 1.645
        c_lower = float(max(0.0, total_c - z_90 * total_std))
        c_upper = float(total_c + z_90 * total_std)

        # CO2e equivalents
        total_co2e = float(total_c * cls.C_TO_CO2E)
        co2e_lower = float(c_lower * cls.C_TO_CO2E)
        co2e_upper = float(c_upper * cls.C_TO_CO2E)

        rel_unc = float((total_std / total_c) * 100.0) if total_c > 0 else 0.0

        return CarbonUncertaintyBounds(
            mean_carbon_loss_t_c_ha=total_c,
            std_carbon_loss_t_c_ha=total_std,
            ci_90_lower_t_c_ha=c_lower,
            ci_90_upper_t_c_ha=c_upper,
            mean_co2e_loss_t_ha=total_co2e,
            ci_90_lower_co2e_t_ha=co2e_lower,
            ci_90_upper_co2e_t_ha=co2e_upper,
            relative_uncertainty_pct=rel_unc,
        )
