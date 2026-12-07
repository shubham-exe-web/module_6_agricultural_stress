"""
Earth One — Module 6 Refinement Package
Field-Scale Parcel Segmenter & Edge Artifact Filter
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Tuple, List, Optional
import numpy as np

from .asrl_extractor import ASRLHighResGrid


@dataclass(frozen=True)
class FieldParcelReport:
    """Field-scale refined analytics report for an agricultural parcel."""
    hotspot_id: str
    date_iso: str
    total_parcel_area_ha: float
    affected_stress_area_ha: float
    mean_p_stress_10m: float
    p10_p_stress: float
    p50_median_p_stress: float
    p90_p_stress: float
    within_field_variance: float
    is_spatially_homogeneous: bool  # True if variance < 0.04 (uniform drought), False if patchy
    edge_pixels_filtered: int

    def to_dict(self) -> Dict[str, float | int | str | bool]:
        return {
            "hotspot_id": self.hotspot_id,
            "date_iso": self.date_iso,
            "total_parcel_area_ha": round(self.total_parcel_area_ha, 2),
            "affected_stress_area_ha": round(self.affected_stress_area_ha, 2),
            "mean_p_stress_10m": round(self.mean_p_stress_10m, 4),
            "p10_p_stress": round(self.p10_p_stress, 4),
            "p50_median_p_stress": round(self.p50_median_p_stress, 4),
            "p90_p_stress": round(self.p90_p_stress, 4),
            "within_field_variance": round(self.within_field_variance, 6),
            "is_spatially_homogeneous": self.is_spatially_homogeneous,
            "edge_pixels_filtered": self.edge_pixels_filtered,
        }


class ParcelSegmenter:
    """
    Performs field-level refinement on Tier-2 ASRL 10m grids:
    Filters boundary mixed-pixel artifacts and resolves within-field stress heterogeneity.
    """

    def __init__(self, filter_boundary_ring: bool = True):
        self.filter_boundary_ring = filter_boundary_ring
        # 10m x 10m pixel = 0.01 ha (100 m^2)
        self.ha_per_10m_pixel = 0.01

    def segment_and_analyze(self, asrl_grid: ASRLHighResGrid) -> FieldParcelReport:
        """
        Processes high-resolution 10m raster, filters edge artifacts,
        and computes within-parcel statistics.
        """
        stress_grid = asrl_grid.stress_prob_10m
        n_rows, n_cols = stress_grid.shape

        # 1. Edge artifact mask (strip outer 1-pixel border to eliminate road/ditch mixed pixels)
        valid_mask = np.ones((n_rows, n_cols), dtype=bool)
        if self.filter_boundary_ring and n_rows > 2 and n_cols > 2:
            valid_mask[0, :] = False
            valid_mask[-1, :] = False
            valid_mask[:, 0] = False
            valid_mask[:, -1] = False

        edge_pixels_filtered = int(np.sum(~valid_mask))
        valid_stress = stress_grid[valid_mask]

        # 2. Field-scale quantiles and variance
        total_ha = float(np.sum(valid_mask) * self.ha_per_10m_pixel)
        stressed_pixels = np.sum(valid_stress >= 0.65)
        affected_ha = float(stressed_pixels * self.ha_per_10m_pixel)

        p_mean = float(np.mean(valid_stress))
        p10 = float(np.percentile(valid_stress, 10))
        p50 = float(np.percentile(valid_stress, 50))
        p90 = float(np.percentile(valid_stress, 90))
        var = float(np.var(valid_stress))

        # Homogeneity flag: low variance indicates uniform regional climatic drought;
        # high variance indicates patchy soil differences or localized lodging/ponding
        is_homogeneous = bool(var < 0.04)

        return FieldParcelReport(
            hotspot_id=asrl_grid.hotspot_id,
            date_iso=asrl_grid.date_iso,
            total_parcel_area_ha=total_ha,
            affected_stress_area_ha=affected_ha,
            mean_p_stress_10m=p_mean,
            p10_p_stress=p10,
            p50_median_p_stress=p50,
            p90_p_stress=p90,
            within_field_variance=var,
            is_spatially_homogeneous=is_homogeneous,
            edge_pixels_filtered=edge_pixels_filtered,
        )
