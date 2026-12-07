"""
Earth One — Module 6: Paper 6.3 Probabilistic Stress Attribution
Probabilistic Attribution Engine
Disentangling Water Deficit, Heat Stress, Compound Extreme, Waterlogging, and Radiation Deficit
"""

from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Tuple, Optional
import numpy as np

from ..stress_model.gasi_estimator import GASITuple


class StressDriver(str, Enum):
    """Mechanistic physical stress driver categories."""
    NONE = "none"
    WATER_DEFICIT = "water_deficit"
    HEAT_STRESS = "heat_stress"
    COMPOUND_HEAT_WATER = "compound_heat_water"
    WATERLOGGING = "waterlogging"
    RADIATION_DEFICIT = "radiation_deficit"
    BIOTIC_OR_NUTRIENT = "biotic_or_nutrient"


@dataclass(frozen=True)
class AttributionVector:
    """Calibrated posterior probability distribution across physical stress mechanisms."""
    p_water: float
    p_heat: float
    p_compound: float
    p_excess_water: float
    p_radiation: float
    p_biotic_nutrient: float
    primary_driver: StressDriver
    driver_confidence: float

    @property
    def driver_probabilities(self) -> Dict[str, float]:
        return {
            StressDriver.WATER_DEFICIT.value: round(self.p_water, 4),
            StressDriver.HEAT_STRESS.value: round(self.p_heat, 4),
            StressDriver.COMPOUND_HEAT_WATER.value: round(self.p_compound, 4),
            StressDriver.WATERLOGGING.value: round(self.p_excess_water, 4),
            StressDriver.RADIATION_DEFICIT.value: round(self.p_radiation, 4),
            StressDriver.BIOTIC_OR_NUTRIENT.value: round(self.p_biotic_nutrient, 4),
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "primary_driver": self.primary_driver.value,
            "driver_confidence": round(self.driver_confidence, 4),
            "probabilities": self.driver_probabilities,
        }


class ProbabilisticAttributionEngine:
    """
    Evaluates multi-sensor meteorological, hydraulic, and canopy observations
    to attribute observed agricultural distress to specific biophysical mechanisms.
    """

    # Thermal critical temperature thresholds (°C) by crop type
    CROP_T_CRIT: Dict[str, float] = {
        "maize": 35.0,
        "corn": 35.0,
        "rice": 38.0,
        "wheat": 32.0,
        "soybean": 36.0,
        "general": 35.0,
    }

    def __init__(
        self,
        t_crit_c: Optional[float] = None,
        vpd_stress_threshold_kpa: float = 2.2,
        ks_stress_threshold: float = 0.70,
        low_radiation_threshold_mj: float = 12.0,
    ):
        self.default_t_crit = t_crit_c
        self.vpd_stress_threshold = vpd_stress_threshold_kpa
        self.ks_stress_threshold = ks_stress_threshold
        self.low_rad_threshold = low_radiation_threshold_mj

    def get_crop_t_crit(self, crop_type: str) -> float:
        if self.default_t_crit is not None:
            return self.default_t_crit
        return self.CROP_T_CRIT.get(crop_type.lower(), 35.0)

    def attribute_pixel(
        self,
        gasi: GASITuple,
        t_max_c: float,
        t_mean_c: float,
        solar_rad_mj: float,
        precip_mm: float,
        ks_stress: float,
        root_zone_storage_mm: float,
        awc_mm: float,
        vpd_kpa: float,
        delta_t_innovation: float,
        gamma0_vh_innovation: float,
        nirv_innovation: float,
        crop_type: str = "general",
    ) -> AttributionVector:
        """
        Disentangle biophysical drivers into a normalized probability simplex.
        If pixel is in normal unstressed regime (P(stress) < 0.25), returns NONE.
        """
        if gasi.p_stress < 0.25:
            return AttributionVector(
                p_water=0.0,
                p_heat=0.0,
                p_compound=0.0,
                p_excess_water=0.0,
                p_radiation=0.0,
                p_biotic_nutrient=0.0,
                primary_driver=StressDriver.NONE,
                driver_confidence=gasi.c_confidence,
            )

        t_crit = self.get_crop_t_crit(crop_type)

        # -------------------------------------------------------------
        # 1. Unnormalized Evidence Likelihoods
        # -------------------------------------------------------------

        # Water Deficit Likelihood:
        # Ks drops below threshold, storage is low, atmospheric VPD is high
        ks_deficit = max(0.0, (self.ks_stress_threshold - ks_stress) / self.ks_stress_threshold)
        storage_deficit = max(0.0, (0.50 * awc_mm - root_zone_storage_mm) / (0.50 * awc_mm)) if awc_mm > 0 else 0.0
        vpd_factor = max(0.0, min(1.0, (vpd_kpa - 1.5) / 2.0))
        l_water_raw = 0.50 * ks_deficit + 0.30 * storage_deficit + 0.20 * vpd_factor

        # Heat Stress Likelihood:
        # Tmax exceeds Tcrit, canopy thermal decoupling (Delta T > 1.5 K)
        t_excess = max(0.0, (t_max_c - t_crit) / 4.0)
        thermal_excess = max(0.0, min(1.0, delta_t_innovation / 4.0)) if delta_t_innovation > 0 else 0.0
        l_heat_raw = 0.60 * t_excess + 0.40 * thermal_excess

        # Compound Heat + Water Stress Likelihood:
        # Synergistic interaction when both thermal and hydraulic limits are breached
        if ks_deficit > 0.15 and t_excess > 0.10:
            l_compound_raw = 1.60 * np.sqrt(ks_deficit * t_excess) + 0.30 * thermal_excess
        else:
            l_compound_raw = 0.0

        # Excess Water / Waterlogging Likelihood:
        # High storage (near/above AWC), significant precipitation, low/negative Delta T
        storage_excess = max(0.0, (root_zone_storage_mm - 0.90 * awc_mm) / (0.20 * awc_mm)) if awc_mm > 0 else 0.0
        precip_excess = max(0.0, min(1.0, precip_mm / 40.0))
        cool_canopy = 1.0 if delta_t_innovation <= 0.5 else 0.0
        l_excess_water_raw = 0.50 * storage_excess + 0.30 * precip_excess + 0.20 * cool_canopy
        if storage_excess < 0.1 and precip_excess < 0.1:
            l_excess_water_raw = 0.0

        # Radiation Deficit Likelihood:
        # Prolonged cloudiness/dimming: low solar radiation while water and temperature are adequate
        rad_deficit = max(0.0, (self.low_rad_threshold - solar_rad_mj) / self.low_rad_threshold)
        if ks_stress > 0.75 and t_max_c < t_crit:
            l_rad_raw = rad_deficit
        else:
            l_rad_raw = 0.20 * rad_deficit

        # Biotic / Nutrient Stress Likelihood:
        # Foliar chlorosis (NIRv drop) or radar anomaly that cannot be explained by abiotic drivers
        max_abiotic = max(l_water_raw, l_heat_raw, l_compound_raw, l_excess_water_raw, l_rad_raw)
        nirv_deficit = max(0.0, -nirv_innovation)
        if nirv_deficit > 0.10 and max_abiotic < 0.20:
            l_biotic_raw = min(1.0, nirv_deficit * 2.0)
        else:
            l_biotic_raw = 0.05 * nirv_deficit

        # -------------------------------------------------------------
        # 2. Probability Normalization (Simplex Projection)
        # -------------------------------------------------------------
        raw_vector = np.array([
            l_water_raw,
            l_heat_raw,
            l_compound_raw,
            l_excess_water_raw,
            l_rad_raw,
            l_biotic_raw,
        ], dtype=float)

        total_evidence = float(np.sum(raw_vector))
        if total_evidence > 1e-6:
            probs = raw_vector / total_evidence
        else:
            # If distress is detected but evidence is weak, default to equal prior on abiotic factors
            probs = np.array([0.4, 0.3, 0.1, 0.1, 0.05, 0.05], dtype=float)

        p_water, p_heat, p_compound, p_excess_water, p_rad, p_biotic = (float(x) for x in probs)

        # -------------------------------------------------------------
        # 3. Determine Primary Physical Driver
        # -------------------------------------------------------------
        drivers = [
            StressDriver.WATER_DEFICIT,
            StressDriver.HEAT_STRESS,
            StressDriver.COMPOUND_HEAT_WATER,
            StressDriver.WATERLOGGING,
            StressDriver.RADIATION_DEFICIT,
            StressDriver.BIOTIC_OR_NUTRIENT,
        ]
        best_idx = int(np.argmax(probs))
        primary_driver = drivers[best_idx]
        confidence = float(probs[best_idx] * gasi.c_confidence)

        return AttributionVector(
            p_water=p_water,
            p_heat=p_heat,
            p_compound=p_compound,
            p_excess_water=p_excess_water,
            p_radiation=p_rad,
            p_biotic_nutrient=p_biotic,
            primary_driver=primary_driver,
            driver_confidence=confidence,
        )
