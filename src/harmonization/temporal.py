"""
Earth One — Module 6 Harmonization Package
Daily Rolling Timeline & Temporal Harmonizer
"""

from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, date, timedelta
from typing import List, Dict, Optional, Tuple
import numpy as np


@dataclass(frozen=True)
class DailyTimeline:
    """Represents a continuous sequence of daily operational steps."""
    start_date: date
    end_date: date

    @property
    def num_days(self) -> int:
        return (self.end_date - self.start_date).days + 1

    @property
    def dates(self) -> List[date]:
        return [self.start_date + timedelta(days=i) for i in range(self.num_days)]

    @property
    def iso_dates(self) -> List[str]:
        return [d.isoformat() for d in self.dates]

    def date_to_index(self, target_date: date | datetime) -> int:
        if isinstance(target_date, datetime):
            target_date = target_date.date()
        idx = (target_date - self.start_date).days
        if idx < 0 or idx >= self.num_days:
            raise IndexError(f"Date {target_date} outside timeline [{self.start_date}, {self.end_date}]")
        return idx


class TemporalHarmonizer:
    """
    Harmonizes asynchronous satellite observation arrivals onto continuous
    daily rolling agricultural states with observation age tracking.
    """

    def __init__(self, lambda_decay_days: float = 7.0):
        self.lambda_decay_days = lambda_decay_days

    def compute_observation_age_matrix(
        self,
        observation_mask: np.ndarray,  # shape (T, H, W) bool: True where fresh observation arrived
    ) -> np.ndarray:
        """
        Computes the running observation age in days since last physical acquisition.
        Output shape: (T, H, W) of uint16.
        """
        T, H, W = observation_mask.shape
        age_matrix = np.zeros((T, H, W), dtype=np.uint16)

        current_age = np.zeros((H, W), dtype=np.uint16) + 30  # Default 30-day prior age

        for t in range(T):
            obs_today = observation_mask[t]
            # Reset age to 0 where observed today, increment elsewhere
            current_age = np.where(obs_today, 0, current_age + 1)
            age_matrix[t] = np.clip(current_age, 0, 65535)

        return age_matrix

    def compute_temporal_confidence(self, age_matrix: np.ndarray) -> np.ndarray:
        """
        Calculates information-theoretic observation confidence based on age:
        Confidence = exp(-age / lambda_decay).
        """
        return np.exp(-age_matrix.astype(np.float32) / self.lambda_decay_days)
