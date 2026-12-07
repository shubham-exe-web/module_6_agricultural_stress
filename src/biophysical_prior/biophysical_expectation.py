"""
Earth One — Module 6 Biophysical Prior Engine
Biophysical State Expectation Y_phys(p, t) & Innovation Generator
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import numpy as np

from .penman_monteith import FAO56PenmanMonteith, PenmanMonteithResult
from .crop_coefficients import CropCoefficientModel, CropKcParams, CROP_KC_PROFILES
from .water_balance import DailyRootZoneWaterBalance, SoilWaterState
from ..harmonization.cube import AgriStateCube


@dataclass(frozen=True)
class BiophysicalExpectationRecord:
    """Expected biophysical state values under reference conditions."""
    phi: float
    et0_mm: float
    etc_demand_mm: float
    ks_stress: float
    lai_expected: float
    nirv_expected: float
    ndre_expected: float
    ndwi_expected: float
    delta_t_expected: float      # Expected canopy temperature anomaly (K)
    gamma0_vh_expected: float    # Expected SAR volume backscatter (dB)


@dataclass
class AnomalyInnovationVector:
    """
    Multimodal Innovation Vector epsilon(p, t) = Y_observed - Y_phys.
    Positive values in optical/SAR indicate higher vigor than expected.
    Negative values indicate physiological shortfall / distress.
    In delta_t, positive values indicate abnormal canopy heating (stomatal closure).
    """
    nirv_innovation: float
    ndre_innovation: float
    ndwi_innovation: float
    delta_t_innovation: float
    gamma0_vh_innovation: float
    ks_stress_driver: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "nirv_innovation": self.nirv_innovation,
            "ndre_innovation": self.ndre_innovation,
            "ndwi_innovation": self.ndwi_innovation,
            "delta_t_innovation": self.delta_t_innovation,
            "gamma0_vh_innovation": self.gamma0_vh_innovation,
            "ks_stress_driver": self.ks_stress_driver,
        }


class BiophysicalExpectationEngine:
    """
    Computes the expected physical crop trajectory Y_phys(p, t) driven by
    meteorological forcing (ERA5-Land), edaphic storage (SoilGrids), and phenology.
    """

    def __init__(
        self,
        awc_mm: float = 180.0,
        crop_type: str = "general_crop",
        lai_max: float = 4.5,
        nirv_soil: float = 0.04,
        nirv_max: float = 0.45,
        ndre_soil: float = 0.15,
        ndre_max: float = 0.65,
        sar_vh_soil_db: float = -22.0,
    ):
        self.crop_type = crop_type
        self.kc_profile = CROP_KC_PROFILES.get(crop_type, CROP_KC_PROFILES["general_crop"])
        self.water_balance = DailyRootZoneWaterBalance(
            awc_mm=awc_mm,
            root_depth_m=1.0,
            depletion_fraction_p=self.kc_profile.depletion_fraction_p,
            initial_saturation=0.75,
        )
        self.lai_max = lai_max
        self.nirv_soil = nirv_soil
        self.nirv_max = nirv_max
        self.ndre_soil = ndre_soil
        self.ndre_max = ndre_max
        self.sar_vh_soil_db = sar_vh_soil_db

    def compute_daily_expectation(
        self,
        t2m_max_k: float,
        t2m_min_k: float,
        solar_radiation_mj: float,
        vpd_kpa: float,
        precipitation_mm: float,
        phi: float,
        is_in_season: bool = True,
        irrigation_mm: float = 0.0,
    ) -> BiophysicalExpectationRecord:
        """
        Compute expected physical biophysical state for a single day.
        """
        # 1. Atmospheric evaporative demand ET0
        pm_res: PenmanMonteithResult = FAO56PenmanMonteith.compute_et0(
            t2m_max_k=t2m_max_k,
            t2m_min_k=t2m_min_k,
            solar_radiation_mj=solar_radiation_mj,
            vpd_kpa=vpd_kpa,
        )
        et0 = pm_res.et0_mm_day

        # 2. Potential crop demand ETc
        etc = CropCoefficientModel.compute_crop_water_demand(
            et0_mm_day=et0,
            phi=phi,
            is_in_season=is_in_season,
            profile=self.kc_profile,
        )

        # 3. Step soil water balance and obtain Ks
        sw_state: SoilWaterState = self.water_balance.step(
            precipitation_mm=precipitation_mm,
            et_potential_mm=etc,
            irrigation_mm=irrigation_mm,
        )
        ks = sw_state.ks_stress_coefficient

        # 4. Derive physical canopy trajectory
        # Phenology envelope (bell-shaped over growing season)
        canopy_factor = np.sin(np.pi * phi) if (is_in_season and 0.0 < phi < 1.0) else 0.05
        # Expected LAI scaled by water availability Ks
        lai_exp = float(np.clip(self.lai_max * canopy_factor * ks, 0.05, self.lai_max))

        # Optical reflectance expectations (Beer-Lambert light extinction k=0.65)
        k_ext = 0.65
        f_veg = float(1.0 - np.exp(-k_ext * lai_exp))
        nirv_exp = float(self.nirv_soil + (self.nirv_max - self.nirv_soil) * f_veg)
        ndre_exp = float(self.ndre_soil + (self.ndre_max - self.ndre_soil) * np.sqrt(f_veg) * np.sqrt(ks))
        ndwi_exp = float(-0.20 + 0.50 * f_veg * ks)

        # Thermal canopy temperature anomaly expectation:
        # Unstressed full transpiration: Delta_T ~ -1.5 K
        # Transpirational breakdown under water stress: Delta_T up to +4.0 K
        delta_t_exp = float(-1.5 + (1.0 - ks) * 5.0)

        # SAR C-Band VH volume backscatter expectation:
        # Increases with canopy volume
        sar_vh_exp = float(self.sar_vh_soil_db + 8.0 * (f_veg ** 0.8) * np.sqrt(ks))

        return BiophysicalExpectationRecord(
            phi=round(phi, 4),
            et0_mm=round(et0, 2),
            etc_demand_mm=round(etc, 2),
            ks_stress=round(ks, 4),
            lai_expected=round(lai_exp, 3),
            nirv_expected=round(nirv_exp, 4),
            ndre_expected=round(ndre_exp, 4),
            ndwi_expected=round(ndwi_exp, 4),
            delta_t_expected=round(delta_t_exp, 2),
            gamma0_vh_expected=round(sar_vh_exp, 2),
        )

    def extract_innovations(
        self,
        observed_nirv: float,
        observed_ndre: float,
        observed_ndwi: float,
        observed_delta_t: float,
        observed_gamma0_vh: float,
        expectation: BiophysicalExpectationRecord,
    ) -> AnomalyInnovationVector:
        """
        Extract the directional innovation vector epsilon(p, t) = Y_obs - Y_exp.
        """
        return AnomalyInnovationVector(
            nirv_innovation=round(observed_nirv - expectation.nirv_expected, 4),
            ndre_innovation=round(observed_ndre - expectation.ndre_expected, 4),
            ndwi_innovation=round(observed_ndwi - expectation.ndwi_expected, 4),
            delta_t_innovation=round(observed_delta_t - expectation.delta_t_expected, 2),
            gamma0_vh_innovation=round(observed_gamma0_vh - expectation.gamma0_vh_expected, 2),
            ks_stress_driver=expectation.ks_stress,
        )

    def process_state_cube_pixel(
        self,
        cube: AgriStateCube,
        row: int,
        col: int,
    ) -> Tuple[List[BiophysicalExpectationRecord], List[AnomalyInnovationVector]]:
        """
        Processes a full time-series sequence for a single pixel from the AgriStateCube.
        """
        self.water_balance.reset(saturation=0.75)
        expectations: List[BiophysicalExpectationRecord] = []
        innovations: List[AnomalyInnovationVector] = []

        _, t_max_arr = cube.get_pixel_series(row, col, "t2m_max")
        _, t_min_arr = cube.get_pixel_series(row, col, "t2m_min")
        _, vpd_arr = cube.get_pixel_series(row, col, "vpd_kpa")
        _, rad_arr = cube.get_pixel_series(row, col, "solar_radiation_mj")
        _, precip_arr = cube.get_pixel_series(row, col, "precipitation_mm")
        _, phi_arr = cube.get_pixel_series(row, col, "phenology_stage_phi")

        _, obs_nirv = cube.get_pixel_series(row, col, "nirv")
        _, obs_ndre = cube.get_pixel_series(row, col, "ndre")
        _, obs_ndwi = cube.get_pixel_series(row, col, "ndwi")
        _, obs_delta_t = cube.get_pixel_series(row, col, "lst_anomaly_delta_t")
        _, obs_vh = cube.get_pixel_series(row, col, "gamma0_vh")

        num_days = len(cube.timeline.dates)
        for t in range(num_days):
            phi = float(phi_arr[t])
            in_season = (0.0 < phi < 1.0)

            exp_rec = self.compute_daily_expectation(
                t2m_max_k=float(t_max_arr[t]),
                t2m_min_k=float(t_min_arr[t]),
                solar_radiation_mj=float(rad_arr[t]),
                vpd_kpa=float(vpd_arr[t]),
                precipitation_mm=float(precip_arr[t]),
                phi=phi,
                is_in_season=in_season,
            )
            expectations.append(exp_rec)

            inn = self.extract_innovations(
                observed_nirv=float(obs_nirv[t]),
                observed_ndre=float(obs_ndre[t]),
                observed_ndwi=float(obs_ndwi[t]),
                observed_delta_t=float(obs_delta_t[t]),
                observed_gamma0_vh=float(obs_vh[t]),
                expectation=exp_rec,
            )
            innovations.append(inn)

        return (expectations, innovations)
