"""
Earth One — Module 6 Biophysical Prior Engine
FAO-56 Penman-Monteith Reference Crop Evapotranspiration (ET0)
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass(frozen=True)
class PenmanMonteithResult:
    """Diagnostic outputs from Penman-Monteith ET0 calculation."""
    et0_mm_day: float              # Reference evapotranspiration (mm/day)
    rn_net_radiation_mj: float     # Net radiation (MJ/m^2/day)
    delta_slope_kpa: float         # Slope of vapor pressure curve (kPa/°C)
    gamma_psychrometric: float     # Psychrometric constant (kPa/°C)


class FAO56PenmanMonteith:
    """
    Standard FAO-56 Penman-Monteith formulation for reference crop evapotranspiration (ET0).
    Represents potential atmospheric water demand over an extensive surface of green,
    well-watered grass reference crop.
    Reference: Allen et al. (1998) FAO Irrigation and Drainage Paper No. 56.
    """

    STEFAN_BOLTZMANN = 4.903e-9  # MJ / (K^4 * m^2 * day)
    ALBEDO_REFERENCE = 0.23      # Standard green canopy albedo

    @classmethod
    def atmospheric_pressure(cls, elevation_m: float = 200.0) -> float:
        """Estimate atmospheric pressure P (kPa) from elevation z (m)."""
        return 101.3 * (((293.0 - 0.0065 * elevation_m) / 293.0) ** 5.26)

    @classmethod
    def psychrometric_constant(cls, elevation_m: float = 200.0) -> float:
        """Calculate psychrometric constant gamma (kPa/°C)."""
        p_atm = cls.atmospheric_pressure(elevation_m)
        return 0.000665 * p_atm

    @classmethod
    def saturation_vapor_pressure(cls, t_celsius: float) -> float:
        """Saturation vapor pressure e_sat (kPa) at temperature T (°C)."""
        return 0.6108 * np.exp((17.27 * t_celsius) / (t_celsius + 237.3))

    @classmethod
    def vapor_pressure_slope(cls, t_celsius: float) -> float:
        """Slope of saturation vapor pressure curve Delta (kPa/°C)."""
        num = 4098.0 * cls.saturation_vapor_pressure(t_celsius)
        denom = (t_celsius + 237.3) ** 2
        return num / denom

    @classmethod
    def compute_et0(
        cls,
        t2m_max_k: float,
        t2m_min_k: float,
        solar_radiation_mj: float,
        vpd_kpa: float,
        wind_speed_2m: float = 2.0,
        elevation_m: float = 200.0,
    ) -> PenmanMonteithResult:
        """
        Compute daily reference evapotranspiration ET0 (mm/day).
        
        Args:
            t2m_max_k: Daily max 2m temperature (Kelvin)
            t2m_min_k: Daily min 2m temperature (Kelvin)
            solar_radiation_mj: Surface downwelling solar radiation Rs (MJ/m^2/day)
            vpd_kpa: Vapor Pressure Deficit (kPa)
            wind_speed_2m: Mean 2m wind speed u2 (m/s, default 2.0 m/s standard)
            elevation_m: Site elevation above sea level (m)
            
        Returns:
            PenmanMonteithResult
        """
        t_max_c = t2m_max_k - 273.15
        t_min_c = t2m_min_k - 273.15
        t_mean_c = 0.5 * (t_max_c + t_min_c)

        # 1. Slope of saturation vapor pressure curve (Delta)
        delta = cls.vapor_pressure_slope(t_mean_c)

        # 2. Psychrometric constant (gamma)
        gamma = cls.psychrometric_constant(elevation_m)

        # 3. Net Solar Radiation (Rns)
        r_ns = (1.0 - cls.ALBEDO_REFERENCE) * solar_radiation_mj

        # 4. Net Longwave Radiation (Rnl)
        e_sat_mean = 0.5 * (cls.saturation_vapor_pressure(t_max_c) + cls.saturation_vapor_pressure(t_min_c))
        e_actual = max(0.01, e_sat_mean - vpd_kpa)
        # Empirical cloudiness factor based on incoming shortwave
        cloudiness = min(1.0, max(0.2, solar_radiation_mj / 30.0))
        r_nl = (
            cls.STEFAN_BOLTZMANN
            * (0.5 * (t2m_max_k ** 4 + t2m_min_k ** 4))
            * (0.34 - 0.14 * np.sqrt(e_actual))
            * (1.35 * cloudiness - 0.35)
        )
        r_net = max(0.0, r_ns - r_nl)

        # 5. Soil heat flux G is negligible over daily time scales (G = 0)
        g_soil = 0.0

        # 6. FAO-56 Penman-Monteith equation
        numerator = (
            0.408 * delta * (r_net - g_soil)
            + gamma * (900.0 / (t_mean_c + 273.15)) * wind_speed_2m * vpd_kpa
        )
        denominator = delta + gamma * (1.0 + 0.34 * wind_speed_2m)

        et0 = max(0.0, float(numerator / denominator))

        return PenmanMonteithResult(
            et0_mm_day=round(et0, 3),
            rn_net_radiation_mj=round(float(r_net), 3),
            delta_slope_kpa=round(float(delta), 4),
            gamma_psychrometric=round(float(gamma), 4),
        )
