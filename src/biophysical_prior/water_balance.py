"""
Earth One — Module 6 Biophysical Prior Engine
Daily Root-Zone Soil Water Balance & Transpiration Stress Scaling (Ks)
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple, List, Optional
import numpy as np


@dataclass
class SoilWaterState:
    """Daily snapshot of root-zone soil water status."""
    water_content_mm: float       # Current available water in root zone (mm)
    capacity_mm: float            # Maximum Available Water Capacity (W_cap, mm)
    relative_saturation: float    # W / W_cap in [0.0, 1.0]
    ks_stress_coefficient: float  # Transpiration reduction factor Ks in [0.0, 1.0]
    et_actual_mm: float           # Actual evapotranspiration ETa (mm/day)
    et_potential_mm: float        # Potential crop demand ETc (mm/day)
    deep_percolation_mm: float    # Excess water lost to runoff/drainage (mm)
    water_deficit_mm: float       # Depletion Dr = W_cap - W (mm)


class DailyRootZoneWaterBalance:
    """
    Simulates daily soil water dynamics and hydraulic stress in the crop root zone.
    Implements standard FAO-56 dual-reservoir mass balance:
    W(t) = min(W_cap, W(t-1) + P(t) + I(t) - ETa(t-1))
    Derives the physically grounded transpiration stress scaling factor Ks in [0, 1].
    """

    def __init__(
        self,
        awc_mm: float = 180.0,
        root_depth_m: float = 1.0,
        depletion_fraction_p: float = 0.55,
        initial_saturation: float = 0.75,
    ):
        self.capacity_mm = max(10.0, awc_mm * root_depth_m)
        self.p_depletion = float(np.clip(depletion_fraction_p, 0.1, 0.8))
        self.current_water_mm = float(np.clip(initial_saturation * self.capacity_mm, 0.0, self.capacity_mm))

    def step(
        self,
        precipitation_mm: float,
        et_potential_mm: float,
        irrigation_mm: float = 0.0,
    ) -> SoilWaterState:
        """
        Advance water balance by one daily time step.
        
        Args:
            precipitation_mm: Daily precipitation (mm)
            et_potential_mm: Daily potential crop water demand ETc (mm)
            irrigation_mm: Optional daily irrigation input (mm)
            
        Returns:
            SoilWaterState with updated Ks and water pools.
        """
        # 1. Infiltration and drainage
        inflow = max(0.0, precipitation_mm) + max(0.0, irrigation_mm)
        water_unconstrained = self.current_water_mm + inflow

        # Water in excess of capacity is lost to runoff or deep drainage
        if water_unconstrained > self.capacity_mm:
            deep_percolation = water_unconstrained - self.capacity_mm
            w_avail = self.capacity_mm
        else:
            deep_percolation = 0.0
            w_avail = water_unconstrained

        # 2. Compute transpiration reduction coefficient Ks
        # Critical moisture threshold below which stomatal regulation limits transpiration
        w_crit = (1.0 - self.p_depletion) * self.capacity_mm

        if w_avail >= w_crit:
            # Soil moisture is above critical stress threshold -> no transpiration deficit
            ks = 1.0
        elif w_avail > 0.0 and w_crit > 0.0:
            # Soil moisture is within stress deficit zone -> linear transpirational reduction
            ks = float(np.clip(w_avail / w_crit, 0.0, 1.0))
        else:
            # Wilting point reached -> stomatal shutdown
            ks = 0.0

        # 3. Actual evapotranspiration ETa
        et_actual = min(w_avail, ks * max(0.0, et_potential_mm))

        # 4. Update state pool for tomorrow
        self.current_water_mm = max(0.0, w_avail - et_actual)

        rel_sat = float(self.current_water_mm / self.capacity_mm)
        deficit = float(self.capacity_mm - self.current_water_mm)

        return SoilWaterState(
            water_content_mm=round(self.current_water_mm, 2),
            capacity_mm=round(self.capacity_mm, 2),
            relative_saturation=round(rel_sat, 4),
            ks_stress_coefficient=round(ks, 4),
            et_actual_mm=round(et_actual, 3),
            et_potential_mm=round(et_potential_mm, 3),
            deep_percolation_mm=round(deep_percolation, 3),
            water_deficit_mm=round(deficit, 2),
        )

    def reset(self, saturation: float = 0.75):
        """Reset water content to a specified relative saturation."""
        self.current_water_mm = float(np.clip(saturation * self.capacity_mm, 0.0, self.capacity_mm))
