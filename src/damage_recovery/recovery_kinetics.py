"""
Earth One — Module 6: Paper 6.4 Damage & Recovery Dynamics
Recovery Kinetics Modeling (Half-Life t_1/2 and Resilience Classification)
"""

from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Tuple, Optional
import numpy as np


class ResilienceClass(str, Enum):
    """Canopy biophysical recovery capability."""
    RAPID_REBOUND = "rapid_rebound"            # t_1/2 < 4.0 days
    DELAYED_RECOVERY = "delayed_recovery"      # 4.0 <= t_1/2 <= 12.0 days
    CHRONIC_IMPAIRMENT = "chronic_impairment"  # t_1/2 > 12.0 days
    PERMANENT_SENESCENCE = "permanent_senescence"  # Recovery < 50% of expectation


@dataclass(frozen=True)
class RecoveryKineticsResult:
    """Kinetics parameters characterizing post-stress recovery."""
    t_half_life_days: float
    recovery_rate_k: float
    asymptotic_recovery_fraction: float  # y_final / y_pre_stress
    residual_deficit: float             # 1.0 - asymptotic_recovery_fraction
    resilience_class: ResilienceClass
    fit_r2: float

    def to_dict(self) -> Dict[str, float | str]:
        return {
            "t_half_life_days": round(self.t_half_life_days, 2),
            "recovery_rate_k": round(self.recovery_rate_k, 4),
            "asymptotic_recovery_fraction": round(self.asymptotic_recovery_fraction, 4),
            "residual_deficit": round(self.residual_deficit, 4),
            "resilience_class": self.resilience_class.value,
            "fit_r2": round(self.fit_r2, 4),
        }


class RecoveryKineticsModel:
    """
    Fits exponential kinetics to post-stress vegetation recovery trajectories:
    y(t) = y_min + (y_final - y_min) * (1 - exp(-k * t))
    where t is days since environmental stress relief, and t_1/2 = ln(2) / k.
    """

    @staticmethod
    def fit_recovery_trajectory(
        days_since_relief: np.ndarray,
        nirv_trajectory: np.ndarray,
        pre_stress_nirv: float,
    ) -> RecoveryKineticsResult:
        """
        Fit recovery kinetics from time series of NIRv following environmental relief.
        """
        t = np.asarray(days_since_relief, dtype=float)
        y = np.asarray(nirv_trajectory, dtype=float)

        if len(t) < 2 or pre_stress_nirv <= 0:
            return RecoveryKineticsResult(
                t_half_life_days=99.0,
                recovery_rate_k=0.0,
                asymptotic_recovery_fraction=0.0,
                residual_deficit=1.0,
                resilience_class=ResilienceClass.PERMANENT_SENESCENCE,
                fit_r2=0.0,
            )

        y_min = float(y[0])
        y_final = float(y[-1])
        delta_y = y_final - y_min

        recovery_fraction = float(y_final / pre_stress_nirv)
        residual_deficit = float(max(0.0, 1.0 - recovery_fraction))

        # If negligible recovery occurred
        if delta_y <= 0.005 or recovery_fraction < 0.50:
            return RecoveryKineticsResult(
                t_half_life_days=999.0,
                recovery_rate_k=0.001,
                asymptotic_recovery_fraction=recovery_fraction,
                residual_deficit=residual_deficit,
                resilience_class=ResilienceClass.PERMANENT_SENESCENCE,
                fit_r2=1.0 if delta_y <= 0.005 else 0.5,
            )

        # Estimate rate k via linear log-transform:
        # ln((y_final - y(t)) / delta_y) ~ -k * t
        y_normalized = np.clip((y_final - y) / delta_y, 1e-4, 1.0)
        # Exclude t=0 or near-zero points for log
        valid_mask = (t > 0) & (y_normalized < 0.99) & (y_normalized > 0.01)

        if np.sum(valid_mask) >= 1:
            log_ratio = -np.log(y_normalized[valid_mask])
            # k = mean(log_ratio / t)
            k_estimates = log_ratio / t[valid_mask]
            k = float(np.median(k_estimates))
            k = max(0.01, min(1.5, k))
        else:
            # Simple 2-point fallback
            t_total = float(t[-1] - t[0])
            k = float(np.log(2.0) / max(1.0, t_total * 0.5))

        t_half = float(np.log(2.0) / k)

        # Model fit R^2
        y_pred = y_min + delta_y * (1.0 - np.exp(-k * t))
        ss_res = float(np.sum((y - y_pred) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-6 else 1.0
        r2 = max(0.0, min(1.0, r2))

        # Classify resilience
        if recovery_fraction < 0.65:
            resilience = ResilienceClass.PERMANENT_SENESCENCE
        elif t_half < 4.0:
            resilience = ResilienceClass.RAPID_REBOUND
        elif t_half <= 12.0:
            resilience = ResilienceClass.DELAYED_RECOVERY
        else:
            resilience = ResilienceClass.CHRONIC_IMPAIRMENT

        return RecoveryKineticsResult(
            t_half_life_days=t_half,
            recovery_rate_k=k,
            asymptotic_recovery_fraction=recovery_fraction,
            residual_deficit=residual_deficit,
            resilience_class=resilience,
            fit_r2=r2,
        )
