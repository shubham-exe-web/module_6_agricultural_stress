"""
Earth One — Module 6: Paper 6.5 Carbon/GHG Accounting & Ledger Integration
Biophysical Light-Use Efficiency (LUE) GPP and Carbon Deficit Model
"""

from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional
import numpy as np


class CropPhotosyntheticType(str, Enum):
    """Photosynthetic carbon fixation pathway."""
    C3 = "c3"  # Rice, wheat, soybean
    C4 = "c4"  # Maize, sorghum, sugarcane


@dataclass(frozen=True)
class DailyGPPResult:
    """Daily canopy gross primary productivity and carbon deficit."""
    gpp_potential_g_c_m2: float       # Expected unconstrained carbon assimilation
    gpp_actual_g_c_m2: float          # Realized carbon assimilation under stress
    delta_gpp_deficit_g_c_m2: float   # Net daily carbon uptake penalty
    carbon_deficit_kg_c_ha: float     # Deficit in kg C per hectare (1 g/m2 = 10 kg/ha)
    co2e_loss_kg_ha: float            # Atmospheric CO2e sequestration loss (kg CO2e/ha)

    def to_dict(self) -> Dict[str, float]:
        return {
            "gpp_potential_g_c_m2": round(self.gpp_potential_g_c_m2, 3),
            "gpp_actual_g_c_m2": round(self.gpp_actual_g_c_m2, 3),
            "delta_gpp_deficit_g_c_m2": round(self.delta_gpp_deficit_g_c_m2, 3),
            "carbon_deficit_kg_c_ha": round(self.carbon_deficit_kg_c_ha, 2),
            "co2e_loss_kg_ha": round(self.co2e_loss_kg_ha, 2),
        }


class BiophysicalGPPModel:
    """
    Monteith Light-Use Efficiency (LUE) Model:
    GPP_pot = epsilon_max * f(T) * f(VPD) * fAPAR * PAR
    GPP_actual = GPP_pot * Ks * (1 - S_thermal)
    Delta_GPP = max(0, GPP_pot - GPP_actual)
    """

    # Stoichiometric conversion: C -> CO2 = 44.01 / 12.011 = 3.664
    C_TO_CO2E = 44.01 / 12.011

    # Max Light Use Efficiency (g C / MJ PAR)
    EPSILON_MAX_TABLE: Dict[CropPhotosyntheticType, float] = {
        CropPhotosyntheticType.C4: 3.2,
        CropPhotosyntheticType.C3: 2.1,
    }

    def __init__(
        self,
        pathway: CropPhotosyntheticType = CropPhotosyntheticType.C4,
        t_opt_c: float = 28.0,
        vpd_half_kpa: float = 2.5,
    ):
        self.pathway = pathway
        self.epsilon_max = self.EPSILON_MAX_TABLE.get(pathway, 2.5)
        self.t_opt = t_opt_c
        self.vpd_half = vpd_half_kpa

    @classmethod
    def from_crop_name(cls, crop_name: str) -> BiophysicalGPPModel:
        c = crop_name.lower()
        if c in ["maize", "corn", "sorghum", "sugarcane"]:
            return cls(pathway=CropPhotosyntheticType.C4, t_opt_c=28.0)
        else:
            return cls(pathway=CropPhotosyntheticType.C3, t_opt_c=24.0)

    def compute_daily_gpp(
        self,
        solar_rad_mj: float,
        t_mean_c: float,
        vpd_kpa: float,
        ks_stress: float,
        nirv_obs: float,
        stress_severity: float = 0.0,
    ) -> DailyGPPResult:
        """
        Compute daily GPP potential, actual GPP, and atmospheric CO2 deficit.
        """
        # PAR is ~48% of total solar shortwave radiation
        par_mj = max(0.0, 0.48 * solar_rad_mj)

        # fAPAR estimation from canopy NIRv: fAPAR ~ 1.25 * NIRv (bounded in [0.05, 0.95])
        fapar = float(np.clip(1.25 * nirv_obs, 0.05, 0.95))

        # Temperature response function f(T)
        t_diff = t_mean_c - self.t_opt
        f_temp = float(np.exp(-0.5 * (t_diff / 8.0) ** 2))

        # Atmospheric VPD constraint f(VPD)
        f_vpd = float(1.0 / (1.0 + (max(0.0, vpd_kpa - 0.5) / self.vpd_half) ** 2))

        # Unconstrained Potential GPP (healthy unstressed baseline)
        gpp_pot = float(self.epsilon_max * f_temp * f_vpd * fapar * par_mj)

        # Stress attenuation: hydraulic Ks limitation and severe stress depression
        ks_factor = float(np.clip(ks_stress, 0.0, 1.0))
        stress_depress = float(np.clip(1.0 - 0.60 * stress_severity, 0.10, 1.0))

        gpp_actual = float(gpp_pot * ks_factor * stress_depress)
        delta_gpp = float(max(0.0, gpp_pot - gpp_actual))

        # Convert g C / m^2 to kg C / ha: 1 g/m^2 = 10 kg/ha
        deficit_kg_c_ha = float(delta_gpp * 10.0)
        co2e_loss_kg_ha = float(deficit_kg_c_ha * self.C_TO_CO2E)

        return DailyGPPResult(
            gpp_potential_g_c_m2=gpp_pot,
            gpp_actual_g_c_m2=gpp_actual,
            delta_gpp_deficit_g_c_m2=delta_gpp,
            carbon_deficit_kg_c_ha=deficit_kg_c_ha,
            co2e_loss_kg_ha=co2e_loss_kg_ha,
        )
