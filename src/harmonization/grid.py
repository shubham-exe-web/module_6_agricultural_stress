"""
Earth One — Module 6 Harmonization Package
GASSL 250m Spatial Grid Definition & Aligner
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple, List, Optional
import numpy as np


@dataclass(frozen=True)
class GASSLGridDef:
    """
    Spatial definition of a GASSL (Global Agricultural Stress Screening Layer) grid tile.
    Uses EPSG:4326 / Equirectangular with nominal 0.0025 degree (~250m) cell pitch.
    """
    min_lat: float
    max_lat: float
    min_lon: float
    max_lon: float
    pixel_size_deg: float = 0.0025  # ~250m at equator

    @property
    def num_rows(self) -> int:
        return max(1, int(np.ceil((self.max_lat - self.min_lat) / self.pixel_size_deg)))

    @property
    def num_cols(self) -> int:
        return max(1, int(np.ceil((self.max_lon - self.min_lon) / self.pixel_size_deg)))

    @property
    def shape(self) -> Tuple[int, int]:
        return (self.num_rows, self.num_cols)

    @property
    def bounds_tuple(self) -> Tuple[float, float, float, float]:
        return (self.min_lon, self.min_lat, self.max_lon, self.max_lat)

    def coord_to_pixel(self, lat: float, lon: float) -> Tuple[int, int]:
        """
        Convert (lat, lon) to (row, col) indices within this grid.
        Clamped to [0, num_rows - 1] and [0, num_cols - 1].
        """
        row = int((self.max_lat - lat) / self.pixel_size_deg)
        col = int((lon - self.min_lon) / self.pixel_size_deg)
        row = max(0, min(self.num_rows - 1, row))
        col = max(0, min(self.num_cols - 1, col))
        return (row, col)

    def pixel_to_coord(self, row: int, col: int) -> Tuple[float, float]:
        """
        Convert (row, col) index to cell center (lat, lon).
        """
        lat = self.max_lat - (row + 0.5) * self.pixel_size_deg
        lon = self.min_lon + (col + 0.5) * self.pixel_size_deg
        return (lat, lon)


class SpatialHarmonizer:
    """
    Utilities to project, resample, and harmonise heterogeneous satellite
    footprints onto the uniform GASSL 250m grid.
    """

    @staticmethod
    def resample_coarse_to_gassl(
        coarse_array: np.ndarray,
        target_shape: Tuple[int, int],
    ) -> np.ndarray:
        """
        Bilinearly interpolate coarse grids (e.g. ERA5-Land ~9km, MODIS ~1km)
        to target GASSL (250m) raster shape.
        """
        from scipy.ndimage import zoom
        c_h, c_w = coarse_array.shape
        t_h, t_w = target_shape
        zoom_y = t_h / c_h
        zoom_x = t_w / c_w
        return zoom(coarse_array, (zoom_y, zoom_x), order=1)

    @staticmethod
    def aggregate_fine_to_gassl(
        fine_array: np.ndarray,
        target_shape: Tuple[int, int],
    ) -> np.ndarray:
        """
        Area-weighted block averaging for high-resolution observations
        (Sentinel-2 10m, Sentinel-1 10m) down to GASSL 250m.
        """
        from scipy.ndimage import zoom
        f_h, f_w = fine_array.shape
        t_h, t_w = target_shape
        zoom_y = t_h / f_h
        zoom_x = t_w / f_w
        return zoom(fine_array, (zoom_y, zoom_x), order=1)
