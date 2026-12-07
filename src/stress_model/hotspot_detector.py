"""
Earth One — Module 6 Stress Model
Hotspot Cluster Detector (Tier-1 GASSL -> Tier-2 ASRL Trigger)
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
import numpy as np
from scipy.ndimage import label

from .gassl_layer import GASSLRasterCube
from .gasi_estimator import GASIStressClass
from ..harmonization.grid import GASSLGridDef


@dataclass(frozen=True)
class HotspotCluster:
    """Represents a contiguous cluster of severe/moderate agricultural distress."""
    hotspot_id: str
    date_iso: str
    pixel_count: int
    affected_cropland_ha: float
    centroid_coord: Tuple[float, float]     # (lat, lon)
    bounding_box: Tuple[float, float, float, float]  # (min_lat, min_lon, max_lat, max_lon)
    mean_p_stress: float
    mean_severity: float
    peak_severity: float
    mean_duration_days: float
    asrl_refinement_triggered: bool

    def to_dict(self) -> Dict[str, float | int | str | bool | Tuple[float, float]]:
        return {
            "hotspot_id": self.hotspot_id,
            "date_iso": self.date_iso,
            "pixel_count": self.pixel_count,
            "affected_cropland_ha": round(self.affected_cropland_ha, 1),
            "centroid_coord": (round(self.centroid_coord[0], 4), round(self.centroid_coord[1], 4)),
            "mean_p_stress": round(self.mean_p_stress, 4),
            "mean_severity": round(self.mean_severity, 4),
            "peak_severity": round(self.peak_severity, 4),
            "mean_duration_days": round(self.mean_duration_days, 1),
            "asrl_refinement_triggered": self.asrl_refinement_triggered,
        }


class HotspotDetector:
    """
    Scans the 250m GASSL raster grids and identifies coherent spatial stress clusters
    qualifying for Tier-2 (10-20m) Agricultural Stress Refinement Layer (ASRL) dispatch.
    """

    def __init__(
        self,
        min_p_stress: float = 0.65,      # Moderate or Severe stress probability
        min_severity: float = 0.35,      # Moderate severity threshold
        min_duration_days: int = 4,      # Persistence criterion
        min_pixel_cluster: int = 4,      # ~25 ha at 250m cell size
        pixel_area_ha: float = 6.25,     # 250m x 250m = 6.25 hectares
    ):
        self.min_p_stress = min_p_stress
        self.min_severity = min_severity
        self.min_duration_days = min_duration_days
        self.min_pixel_cluster = min_pixel_cluster
        self.pixel_area_ha = pixel_area_ha

    def detect_daily_hotspots(
        self,
        gassl_cube: GASSLRasterCube,
        day_idx: int,
        grid_def: GASSLGridDef,
    ) -> List[HotspotCluster]:
        """
        Identify connected clusters of stressed agricultural pixels on a given day.
        """
        p_day = gassl_cube.p_stress[day_idx]
        s_day = gassl_cube.s_severity[day_idx]
        d_day = gassl_cube.d_duration_days[day_idx]
        date_str = gassl_cube.timeline_iso[day_idx]

        # Binary candidate mask: high probability + severity + persistent duration
        candidate_mask = (
            (p_day >= self.min_p_stress)
            & (s_day >= self.min_severity)
            & (d_day >= self.min_duration_days)
        )

        if not np.any(candidate_mask):
            return []

        # 8-connectivity neighborhood labeling
        structure = np.ones((3, 3), dtype=int)
        labeled_arr, num_features = label(candidate_mask, structure=structure)

        clusters: List[HotspotCluster] = []

        for f_idx in range(1, num_features + 1):
            mask_feat = (labeled_arr == f_idx)
            count = int(np.sum(mask_feat))

            if count < self.min_pixel_cluster:
                continue

            rows, cols = np.where(mask_feat)
            affected_ha = count * self.pixel_area_ha

            # Centroid in pixel and lat/lon coordinates
            r_mean = float(np.mean(rows))
            c_mean = float(np.mean(cols))
            lat_mean = grid_def.max_lat - (r_mean + 0.5) * grid_def.pixel_size_deg
            lon_mean = grid_def.min_lon + (c_mean + 0.5) * grid_def.pixel_size_deg

            # Bounding box
            lat_min = grid_def.max_lat - (np.max(rows) + 1) * grid_def.pixel_size_deg
            lat_max = grid_def.max_lat - np.min(rows) * grid_def.pixel_size_deg
            lon_min = grid_def.min_lon + np.min(cols) * grid_def.pixel_size_deg
            lon_max = grid_def.min_lon + (np.max(cols) + 1) * grid_def.pixel_size_deg

            cluster_p = float(np.mean(p_day[mask_feat]))
            cluster_s = float(np.mean(s_day[mask_feat]))
            peak_s = float(np.max(s_day[mask_feat]))
            cluster_d = float(np.mean(d_day[mask_feat]))

            hotspot_id = f"HOTSPOT_{gassl_cube.testbed_id}_{date_str}_{f_idx:03d}"

            # Meets criteria for high-resolution 10-20m ASRL refinement
            asrl_trigger = bool(affected_ha >= 25.0 and cluster_d >= 4)

            clusters.append(
                HotspotCluster(
                    hotspot_id=hotspot_id,
                    date_iso=date_str,
                    pixel_count=count,
                    affected_cropland_ha=affected_ha,
                    centroid_coord=(lat_mean, lon_mean),
                    bounding_box=(lat_min, lon_min, lat_max, lon_max),
                    mean_p_stress=cluster_p,
                    mean_severity=cluster_s,
                    peak_severity=peak_s,
                    mean_duration_days=cluster_d,
                    asrl_refinement_triggered=asrl_trigger,
                )
            )

        return clusters
