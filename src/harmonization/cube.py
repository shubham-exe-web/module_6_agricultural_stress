"""
Earth One — Module 6 Harmonization Package
Common Agricultural State Cube & State Cube Builder
"""

from __future__ import annotations
from dataclasses import dataclass
from datetime import date, datetime
from typing import List, Dict, Tuple, Optional, Any
import numpy as np

from ..contract.schema import (
    ObservationRecord,
    QualityFlag,
    AgriStateCubeMetadata,
    CANONICAL_VARIABLES,
)
from .grid import GASSLGridDef
from .temporal import DailyTimeline, TemporalHarmonizer


@dataclass
class AgriStateCube:
    """
    Unified 4D Common Agricultural State Cube.
    Dimensions: [Time, Variable, Y (rows), X (cols)]
    """
    metadata: AgriStateCubeMetadata
    grid: GASSLGridDef
    timeline: DailyTimeline
    variables: List[str]
    data: np.ndarray      # Shape: (T, V, H, W), float32
    quality: np.ndarray   # Shape: (T, V, H, W), uint8 QualityFlag bitmask
    obs_age: np.ndarray   # Shape: (T, V, H, W), uint16 days since fresh physical observation

    @property
    def shape(self) -> Tuple[int, int, int, int]:
        return self.data.shape

    def get_var_index(self, var_name: str) -> int:
        if var_name not in self.variables:
            raise KeyError(f"Variable '{var_name}' not in State Cube. Available: {self.variables}")
        return self.variables.index(var_name)

    def get_day_slice(self, target_date: date | datetime, var_name: str) -> np.ndarray:
        """Returns 2D grid (H, W) for specified date and canonical variable."""
        t_idx = self.timeline.date_to_index(target_date)
        v_idx = self.get_var_index(var_name)
        return self.data[t_idx, v_idx]

    def get_pixel_series(self, row: int, col: int, var_name: str) -> Tuple[List[date], np.ndarray]:
        """Returns 1D array of values over time for a specific pixel."""
        v_idx = self.get_var_index(var_name)
        return (self.timeline.dates, self.data[:, v_idx, row, col])

    def summary_stats(self) -> Dict[str, Dict[str, float]]:
        """Compute mean, min, max, std per variable across valid cropland pixels."""
        stats = {}
        for var in self.variables:
            v_idx = self.get_var_index(var)
            arr = self.data[:, v_idx]
            q_arr = self.quality[:, v_idx]
            valid_mask = ((q_arr & QualityFlag.NON_CROPLAND) == 0) & ((q_arr & QualityFlag.MISSING) == 0)
            if np.any(valid_mask):
                valid_vals = arr[valid_mask]
                stats[var] = {
                    "mean": float(np.nanmean(valid_vals)),
                    "min": float(np.nanmin(valid_vals)),
                    "max": float(np.nanmax(valid_vals)),
                    "std": float(np.nanstd(valid_vals)),
                }
            else:
                stats[var] = {"mean": 0.0, "min": 0.0, "max": 0.0, "std": 0.0}
        return stats


class AgriStateCubeBuilder:
    """
    Assembles heterogeneous multi-sensor ObservationRecords into a unified,
    harmonized AgriStateCube.
    """

    def __init__(
        self,
        testbed_id: str,
        grid: GASSLGridDef,
        timeline: DailyTimeline,
        variables: Optional[List[str]] = None,
        crs: str = "EPSG:4326",
    ):
        self.testbed_id = testbed_id
        self.grid = grid
        self.timeline = timeline
        self.crs = crs

        if variables is None:
            self.variables = list(CANONICAL_VARIABLES.keys())
        else:
            self.variables = variables

        self.num_t = self.timeline.num_days
        self.num_v = len(self.variables)
        self.num_rows, self.num_cols = self.grid.shape

        # Initialize core arrays
        self.data = np.zeros((self.num_t, self.num_v, self.num_rows, self.num_cols), dtype=np.float32)
        self.quality = np.zeros((self.num_t, self.num_v, self.num_rows, self.num_cols), dtype=np.uint8)
        self.quality[:] = QualityFlag.MISSING  # Default to missing until populated
        self.fresh_obs_mask = np.zeros((self.num_t, self.num_v, self.num_rows, self.num_cols), dtype=bool)

    def add_records(self, records: List[ObservationRecord]) -> int:
        """
        Populates the cube with a collection of ObservationRecords.
        Returns the count of successfully ingested records.
        """
        ingested = 0
        for rec in records:
            if rec.variable not in self.variables:
                continue

            v_idx = self.variables.index(rec.variable)
            rec_date = rec.timestamp.date() if isinstance(rec.timestamp, datetime) else rec.timestamp

            try:
                t_idx = self.timeline.date_to_index(rec_date)
            except IndexError:
                continue  # Outside timeline window

            row, col = self.grid.coord_to_pixel(rec.location[0], rec.location[1])

            self.data[t_idx, v_idx, row, col] = rec.value
            self.quality[t_idx, v_idx, row, col] = int(rec.quality_flag)
            self.fresh_obs_mask[t_idx, v_idx, row, col] = True
            ingested += 1

        return ingested

    def build(self, forward_persist_asynchronous: bool = True) -> AgriStateCube:
        """
        Finalizes the cube by forward-propagating persistent observation states
        on days with no satellite overpass, updating age counters and quality flags.
        """
        t_harm = TemporalHarmonizer(lambda_decay_days=7.0)

        obs_age = np.zeros_like(self.data, dtype=np.uint16)

        for v_idx in range(self.num_v):
            obs_mask_v = self.fresh_obs_mask[:, v_idx]
            age_v = t_harm.compute_observation_age_matrix(obs_mask_v)
            obs_age[:, v_idx] = age_v

            if forward_persist_asynchronous:
                # Forward-fill optical/SAR/thermal state across non-observation days
                for t in range(1, self.num_t):
                    missing_today = ~obs_mask_v[t]
                    # Retain yesterday's value where today is missing
                    self.data[t, v_idx] = np.where(
                        missing_today,
                        self.data[t - 1, v_idx],
                        self.data[t, v_idx]
                    )
                    # Mark quality as interpolated/persisted
                    persisted_flags = self.quality[t - 1, v_idx] | QualityFlag.INTERPOLATED
                    self.quality[t, v_idx] = np.where(
                        missing_today,
                        persisted_flags,
                        self.quality[t, v_idx]
                    )

        meta = AgriStateCubeMetadata(
            testbed_id=self.testbed_id,
            grid_resolution_m=250.0,
            crs=self.crs,
            bounds=self.grid.bounds_tuple,
            grid_shape=self.grid.shape,
            time_steps=self.timeline.iso_dates,
            variables=self.variables,
        )

        return AgriStateCube(
            metadata=meta,
            grid=self.grid,
            timeline=self.timeline,
            variables=self.variables,
            data=self.data,
            quality=self.quality,
            obs_age=obs_age,
        )
