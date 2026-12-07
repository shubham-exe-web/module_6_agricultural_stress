"""
Earth One — Module 6: Paper 6.4 Damage & Recovery Dynamics
Phenology-Conditioned Agricultural Yield Impact Estimation (FAO-33 / FAO-56 Ky Method)
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Optional
import numpy as np


@dataclass(frozen=True)
class YieldLossEstimate:
    """Estimated yield impact resulting from cumulative agricultural stress."""
    relative_yield_loss_pct: float       # Delta Y / Y_0 in percent [0.0, 100.0]
    retained_yield_fraction: float       # Y / Y_0 in [0.0, 1.0]
    critical_stage_multiplier: float     # Ky response factor of primary impacted stage
    dominant_impact_stage: str
    stress_integral_severity_days: float # Cumulative integral of (1 - Ks) * days

    def to_dict(self) -> Dict[str, float | str]:
        return {
            "relative_yield_loss_pct": round(self.relative_yield_loss_pct, 2),
            "retained_yield_fraction": round(self.retained_yield_fraction, 4),
            "critical_stage_multiplier": round(self.critical_stage_multiplier, 3),
            "dominant_impact_stage": self.dominant_impact_stage,
            "stress_integral_severity_days": round(self.stress_integral_severity_days, 2),
        }


class YieldImpactEstimator:
    """
    Computes yield penalty using FAO-33 / FAO-56 crop yield response factors (Ky):
    (1 - Y / Y_0) = Ky * (1 - ET_a / ET_c) = Ky * (1 - Ks)
    Phenological stage sensitivity is heavily weighted around flowering/anthesis.
    """

    # Stage-specific Ky values: [vegetative, flowering, yield_formation, ripening]
    CROP_KY_TABLE: Dict[str, Dict[str, float]] = {
        "maize": {
            "vegetative": 0.40,
            "flowering": 1.50,
            "grain_filling": 0.50,
            "ripening": 0.20,
        },
        "rice": {
            "vegetative": 0.60,
            "flowering": 1.70,
            "grain_filling": 0.50,
            "ripening": 0.20,
        },
        "wheat": {
            "vegetative": 0.40,
            "flowering": 1.40,
            "grain_filling": 0.60,
            "ripening": 0.20,
        },
        "general": {
            "vegetative": 0.50,
            "flowering": 1.50,
            "grain_filling": 0.50,
            "ripening": 0.20,
        },
    }

    @staticmethod
    def map_doy_to_stage(doy: int, sow_doy: int, harvest_doy: int) -> str:
        """Map Day of Year and crop calendar boundaries to phenological stage."""
        cycle_length = max(1, harvest_doy - sow_doy)
        progress = max(0.0, min(1.0, (doy - sow_doy) / cycle_length))

        if progress < 0.40:
            return "vegetative"
        elif progress < 0.65:
            return "flowering"
        elif progress < 0.85:
            return "grain_filling"
        else:
            return "ripening"

    @classmethod
    def estimate_event_yield_loss(
        cls,
        crop_type: str,
        daily_ks_values: np.ndarray,
        daily_doys: np.ndarray,
        sow_doy: int,
        harvest_doy: int,
    ) -> YieldLossEstimate:
        """
        Estimate cumulative yield reduction over a stress event window.
        """
        ks_arr = np.asarray(daily_ks_values, dtype=float)
        doy_arr = np.asarray(daily_doys, dtype=int)

        crop_key = crop_type.lower()
        ky_dict = cls.CROP_KY_TABLE.get(crop_key, cls.CROP_KY_TABLE["general"])

        total_days = len(ks_arr)
        if total_days == 0:
            return YieldLossEstimate(
                relative_yield_loss_pct=0.0,
                retained_yield_fraction=1.0,
                critical_stage_multiplier=1.0,
                dominant_impact_stage="none",
                stress_integral_severity_days=0.0,
            )

        # Track stage impacts
        stage_loss_contributions: Dict[str, float] = {
            "vegetative": 0.0,
            "flowering": 0.0,
            "grain_filling": 0.0,
            "ripening": 0.0,
        }
        stress_integral = 0.0

        for t in range(total_days):
            ks = float(np.clip(ks_arr[t], 0.0, 1.0))
            doy = int(doy_arr[t])
            stage = cls.map_doy_to_stage(doy, sow_doy, harvest_doy)
            ky = ky_dict.get(stage, 0.8)

            evap_deficit = max(0.0, 1.0 - ks)
            stress_integral += evap_deficit

            # Daily fractional yield penalty: (Ky / cycle_days) * (1 - Ks)
            cycle_days = max(60, harvest_doy - sow_doy)
            daily_loss = (ky / cycle_days) * evap_deficit
            stage_loss_contributions[stage] += daily_loss

        total_loss_fraction = min(1.0, sum(stage_loss_contributions.values()))
        loss_pct = float(total_loss_fraction * 100.0)
        retained = float(1.0 - total_loss_fraction)

        # Dominant stage
        dom_stage = max(stage_loss_contributions, key=stage_loss_contributions.get)
        dom_ky = ky_dict.get(dom_stage, 1.0)

        return YieldLossEstimate(
            relative_yield_loss_pct=loss_pct,
            retained_yield_fraction=retained,
            critical_stage_multiplier=dom_ky,
            dominant_impact_stage=dom_stage,
            stress_integral_severity_days=stress_integral,
        )
