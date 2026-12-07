"""
Earth One — Module 6 Stress Model
GASSL 250m Raster Ledger Generator
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import numpy as np

from ..contract.schema import QualityFlag
from ..harmonization.cube import AgriStateCube
from ..biophysical_prior.biophysical_expectation import BiophysicalExpectationEngine
from .directional_gating import DirectionalBiophysicalGating, GatedStressDeficits
from .gasi_estimator import GASIEstimator, GASITuple, GASIStressClass


@dataclass
class GASSLRasterCube:
    """
    Standardized multi-band GASSL 250m Raster Ledger.
    Dimensions: [Time, Y (rows), X (cols)]
    """
    testbed_id: str
    timeline_iso: List[str]
    grid_shape: Tuple[int, int]
    p_stress: np.ndarray        # float32 [0.0, 1.0]
    s_severity: np.ndarray      # float32 [0.0, 1.0]
    d_duration_days: np.ndarray # uint16 consecutive days
    c_confidence: np.ndarray    # float32 [0.0, 1.0]
    stress_class: np.ndarray    # uint8 (0=Non-Cropland, 1=Normal, 2=Watch, 3=Moderate, 4=Severe)

    def get_day_rasters(self, day_idx: int) -> Dict[str, np.ndarray]:
        """Extract all 5 GASSL raster bands for a single date index."""
        return {
            "GASI_Prob": self.p_stress[day_idx],
            "GASI_Severity": self.s_severity[day_idx],
            "GASI_Duration": self.d_duration_days[day_idx],
            "GASI_Confidence": self.c_confidence[day_idx],
            "GASI_Class": self.stress_class[day_idx],
        }

    def summary_stress_fractions(self, day_idx: int) -> Dict[str, float]:
        """Compute fraction of active cropland in each stress tier for given day."""
        classes = self.stress_class[day_idx]
        cropland_mask = (classes != GASIStressClass.NON_CROPLAND)
        total_cropland = max(1, np.sum(cropland_mask))

        return {
            "fraction_normal": float(np.sum(classes == GASIStressClass.NORMAL) / total_cropland),
            "fraction_watch": float(np.sum(classes == GASIStressClass.WATCH) / total_cropland),
            "fraction_moderate": float(np.sum(classes == GASIStressClass.MODERATE_STRESS) / total_cropland),
            "fraction_severe": float(np.sum(classes == GASIStressClass.SEVERE_STRESS) / total_cropland),
            "total_cropland_pixels": int(total_cropland),
        }


class GASSLLayerGenerator:
    """
    Transforms an AgriStateCube and BiophysicalExpectationEngine into the
    canonical 250m GASSL raster ledger.
    """

    def __init__(self, estimator: Optional[GASIEstimator] = None):
        self.estimator = estimator if estimator is not None else GASIEstimator()

    def generate(
        self,
        cube: AgriStateCube,
        expectation_engine: BiophysicalExpectationEngine,
    ) -> GASSLRasterCube:
        """
        Process the entire multi-band 4D AgriStateCube and assemble the GASSL raster cube.
        """
        T = cube.timeline.num_days
        H, W = cube.grid.shape

        p_arr = np.zeros((T, H, W), dtype=np.float32)
        s_arr = np.zeros((T, H, W), dtype=np.float32)
        d_arr = np.zeros((T, H, W), dtype=np.uint16)
        c_arr = np.zeros((T, H, W), dtype=np.float32)
        class_arr = np.zeros((T, H, W), dtype=np.uint8)

        v_nirv = cube.get_var_index("nirv")
        v_crop = cube.get_var_index("cropland_mask")

        # Iterate through pixels
        for r in range(H):
            for c in range(W):
                # Check if cropland
                is_cropland = bool(cube.data[0, v_crop, r, c] >= 0.5)
                if not is_cropland:
                    class_arr[:, r, c] = GASIStressClass.NON_CROPLAND
                    c_arr[:, r, c] = 1.0
                    continue

                expectations, innovations = expectation_engine.process_state_cube_pixel(cube, r, c)
                running_duration = 0

                for t in range(T):
                    inn = innovations[t]
                    exp = expectations[t]
                    quality_nirv = cube.quality[t, v_nirv, r, c]
                    is_cloudy = bool(quality_nirv & QualityFlag.CLOUD)
                    obs_age = int(cube.obs_age[t, v_nirv, r, c])

                    # 1. Gate innovations
                    deficits: GatedStressDeficits = DirectionalBiophysicalGating.gate_innovations(
                        nirv_innovation=inn.nirv_innovation,
                        ndre_innovation=inn.ndre_innovation,
                        ndwi_innovation=inn.ndwi_innovation,
                        delta_t_innovation=inn.delta_t_innovation,
                        gamma0_vh_innovation=inn.gamma0_vh_innovation,
                        ks_stress=exp.ks_stress,
                        is_cloudy=is_cloudy,
                    )

                    # 2. Estimate calibrated 4-tuple
                    gasi_tuple: GASITuple = self.estimator.estimate(
                        deficits=deficits,
                        previous_duration=running_duration,
                        obs_age_days=obs_age,
                        is_cloudy=is_cloudy,
                        thermal_available=True,
                        is_cropland=True,
                    )

                    running_duration = gasi_tuple.d_duration_days
                    p_arr[t, r, c] = gasi_tuple.p_stress
                    s_arr[t, r, c] = gasi_tuple.s_severity
                    d_arr[t, r, c] = gasi_tuple.d_duration_days
                    c_arr[t, r, c] = gasi_tuple.c_confidence
                    class_arr[t, r, c] = int(gasi_tuple.stress_class)

        return GASSLRasterCube(
            testbed_id=cube.metadata.testbed_id,
            timeline_iso=cube.timeline.iso_dates,
            grid_shape=(H, W),
            p_stress=p_arr,
            s_severity=s_arr,
            d_duration_days=d_arr,
            c_confidence=c_arr,
            stress_class=class_arr,
        )
