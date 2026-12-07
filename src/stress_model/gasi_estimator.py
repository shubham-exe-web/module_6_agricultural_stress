"""
Earth One — Module 6 Stress Model
Probabilistic GASI Estimator (P, S, D, C)
"""

from __future__ import annotations
from dataclasses import dataclass
from enum import IntEnum
from typing import Dict, Tuple, Optional
import numpy as np

from .directional_gating import GatedStressDeficits, DirectionalBiophysicalGating


class GASIStressClass(IntEnum):
    """Standardized GASSL stress classification."""
    NON_CROPLAND = 0
    NORMAL = 1            # P < 0.35
    WATCH = 2             # 0.35 <= P < 0.65
    MODERATE_STRESS = 3   # 0.65 <= P < 0.85
    SEVERE_STRESS = 4     # P >= 0.85


@dataclass(frozen=True)
class GASITuple:
    """The complete calibrated 4-tuple output of the Earth One Agricultural Stress Engine."""
    p_stress: float          # Probability of physiological distress in [0.0, 1.0]
    s_severity: float        # Normalized stress magnitude in [0.0, 1.0]
    d_duration_days: int     # Consecutive days under distress
    c_confidence: float      # Observation/temporal confidence in [0.0, 1.0]
    stress_class: GASIStressClass

    def to_dict(self) -> Dict[str, float | int | str]:
        return {
            "p_stress": round(self.p_stress, 4),
            "s_severity": round(self.s_severity, 4),
            "d_duration_days": self.d_duration_days,
            "c_confidence": round(self.c_confidence, 4),
            "stress_class": self.stress_class.name,
        }


class GASIEstimator:
    """
    Computes the calibrated Probabilistic GASI 4-tuple from gated biophysical deficits.
    Incorporates dynamic sensor weight reallocation under optical cloud occlusion.
    """

    # Baseline sensor weights under unobstructed, all-clear observation conditions
    DEFAULT_WEIGHTS = {
        "nirv": 0.25,
        "ndre": 0.20,
        "ndwi": 0.15,
        "thermal": 0.15,
        "sar_vh": 0.15,
        "soil_water": 0.10,
    }

    def __init__(
        self,
        biome_beta: float = 0.0,
        p_threshold_logit: float = 1.0,
        steepness: float = 1.6,
        stress_prob_threshold: float = 0.50,
    ):
        self.biome_beta = biome_beta
        self.p_threshold_logit = p_threshold_logit
        self.steepness = steepness
        self.stress_prob_threshold = stress_prob_threshold

    def get_dynamic_weights(
        self,
        is_cloudy: bool = False,
        thermal_available: bool = True,
    ) -> Dict[str, float]:
        """
        Dynamically adjusts sensor weights when optical or thermal streams are occluded.
        """
        w = dict(self.DEFAULT_WEIGHTS)
        if is_cloudy:
            # Optical bands cannot penetrate clouds -> zero out and reallocate to SAR, thermal, and soil
            w["nirv"] = 0.0
            w["ndre"] = 0.0
            w["ndwi"] = 0.0
            w["sar_vh"] = 0.45
            w["soil_water"] = 0.35
            w["thermal"] = 0.20 if thermal_available else 0.0
        elif not thermal_available:
            w["thermal"] = 0.0

        total = sum(w.values())
        if total > 0:
            return {k: v / total for k, v in w.items()}
        return {k: 1.0 / len(w) for k in w}

    def estimate(
        self,
        deficits: GatedStressDeficits,
        previous_duration: int = 0,
        obs_age_days: int = 0,
        is_cloudy: bool = False,
        thermal_available: bool = True,
        is_cropland: bool = True,
        lambda_decay_days: float = 7.0,
    ) -> GASITuple:
        """
        Compute calibrated GASI 4-tuple for a single pixel and time step.
        """
        if not is_cropland:
            return GASITuple(
                p_stress=0.0,
                s_severity=0.0,
                d_duration_days=0,
                c_confidence=1.0,
                stress_class=GASIStressClass.NON_CROPLAND,
            )

        weights = self.get_dynamic_weights(is_cloudy=is_cloudy, thermal_available=thermal_available)

        # 1. Weighted linear evidence aggregation
        deficit_vector = [
            deficits.z_nirv_deficit,
            deficits.z_ndre_deficit,
            deficits.z_ndwi_deficit,
            deficits.z_thermal_excess,
            deficits.z_sar_vh_deficit,
            deficits.z_soil_water_deficit,
        ]
        weight_keys = ["nirv", "ndre", "ndwi", "thermal", "sar_vh", "soil_water"]
        weight_vector = [weights[k] for k in weight_keys]

        aggregated_evidence = sum(w * d for w, d in zip(weight_vector, deficit_vector))

        # 2. Calibrated Stress Probability P(stress)
        logit = aggregated_evidence - self.p_threshold_logit - self.biome_beta
        p_stress = float(1.0 / (1.0 + np.exp(-self.steepness * logit)))
        p_stress = float(np.clip(p_stress, 0.0, 1.0))

        # 3. Normalized Stress Severity S(severity)
        # Severity scales relative to 2.5 standard deviations of biophysical deficit
        s_raw = aggregated_evidence / 2.5
        s_severity = float(np.clip(s_raw, 0.0, 1.0))

        # 4. Stress Duration D(duration)
        if p_stress >= self.stress_prob_threshold:
            d_duration = previous_duration + 1
        else:
            d_duration = 0

        # 5. Observation Confidence C(confidence)
        temporal_decay = float(np.exp(-obs_age_days / lambda_decay_days))
        cloud_penalty = 0.25 if is_cloudy else 0.0
        c_confidence = float(np.clip(temporal_decay * (1.0 - cloud_penalty), 0.05, 1.0))

        # 6. Classification
        if p_stress < 0.35:
            s_class = GASIStressClass.NORMAL
        elif p_stress < 0.65:
            s_class = GASIStressClass.WATCH
        elif p_stress < 0.85:
            s_class = GASIStressClass.MODERATE_STRESS
        else:
            s_class = GASIStressClass.SEVERE_STRESS

        return GASITuple(
            p_stress=round(p_stress, 4),
            s_severity=round(s_severity, 4),
            d_duration_days=d_duration,
            c_confidence=round(c_confidence, 4),
            stress_class=s_class,
        )
