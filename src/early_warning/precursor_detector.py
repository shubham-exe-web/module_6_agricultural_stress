"""
Earth One — Module 6: Paper 6.2 Early Warning System
Precursor Detector (Leading Indicators before Optical Chlorosis)
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import numpy as np


@dataclass(frozen=True)
class PrecursorAlert:
    """Precursor stress signature detected before visible optical collapse."""
    is_precursor_active: bool
    atmospheric_demand_surge: bool   # VPD elevated significantly above expected
    hydraulic_depletion: bool        # Ks dropping below threshold (W < RAW)
    thermal_decoupling: bool         # Canopy heating up (stomatal closure)
    sar_dielectric_drop: bool        # Microwave backscatter drop before foliar yellowing
    precursor_score: float           # Aggregated precursor intensity in [0.0, 1.0]

    def to_dict(self) -> Dict[str, bool | float]:
        return {
            "is_precursor_active": self.is_precursor_active,
            "atmospheric_demand_surge": self.atmospheric_demand_surge,
            "hydraulic_depletion": self.hydraulic_depletion,
            "thermal_decoupling": self.thermal_decoupling,
            "sar_dielectric_drop": self.sar_dielectric_drop,
            "precursor_score": round(self.precursor_score, 4),
        }


class PrecursorDetector:
    """
    Detects early biophysical stress precursors that lead optical greenness collapse.
    Evaluates atmospheric vapor pressure deficit, root-zone soil water depletion,
    canopy thermal heating, and microwave dielectric backscatter.
    """

    def __init__(
        self,
        vpd_threshold_kpa: float = 2.0,
        ks_depletion_threshold: float = 0.75,
        thermal_excess_threshold_k: float = 1.0,
        sar_drop_threshold_db: float = 1.2,
    ):
        self.vpd_threshold = vpd_threshold_kpa
        self.ks_threshold = ks_depletion_threshold
        self.thermal_threshold = thermal_excess_threshold_k
        self.sar_drop_threshold = sar_drop_threshold_db

    def evaluate(
        self,
        current_vpd_kpa: float,
        ks_stress: float,
        delta_t_innovation: float,
        gamma0_vh_innovation: float,
        optical_nirv_innovation: float,
    ) -> PrecursorAlert:
        """
        Evaluate if pixel is in PRECURSOR phase:
        Leading indicators are active, but optical canopy (NIRv) is still non-collapsed (>= -0.10).
        """
        # Leading indicator triggers
        atm_surge = bool(current_vpd_kpa >= self.vpd_threshold)
        hyd_deplete = bool(ks_stress <= self.ks_threshold)
        therm_decouple = bool(delta_t_innovation >= self.thermal_threshold)
        sar_drop = bool(gamma0_vh_innovation <= -self.sar_drop_threshold)

        # Optical greenness still appears largely intact / non-collapsed
        optical_not_yet_collapsed = bool(optical_nirv_innovation >= -0.10)

        # Precursor score aggregates the leading physical evidence
        score = 0.0
        if atm_surge:
            score += 0.25 * min(1.0, (current_vpd_kpa - 1.5) / 1.5)
        if hyd_deplete:
            score += 0.35 * (1.0 - ks_stress)
        if therm_decouple:
            score += 0.25 * min(1.0, delta_t_innovation / 3.0)
        if sar_drop:
            score += 0.15 * min(1.0, -gamma0_vh_innovation / 3.0)

        score = float(np.clip(score, 0.0, 1.0))

        # Precursor is active if at least two leading drivers are active while optical remains uncollapsed
        active_count = sum([atm_surge, hyd_deplete, therm_decouple, sar_drop])
        is_active = bool((active_count >= 2 or score >= 0.40) and optical_not_yet_collapsed)

        return PrecursorAlert(
            is_precursor_active=is_active,
            atmospheric_demand_surge=atm_surge,
            hydraulic_depletion=hyd_deplete,
            thermal_decoupling=therm_decouple,
            sar_dielectric_drop=sar_drop,
            precursor_score=score,
        )
