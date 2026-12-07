"""
Earth One — Module 6: Paper 6.2 Early Warning System
Pixel State Machine (Normal -> Precursor -> Emerging -> Severe)
"""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Dict, List, Tuple, Optional
import numpy as np

from .precursor_detector import PrecursorAlert, PrecursorDetector
from ..stress_model.gasi_estimator import GASITuple


class EarlyWarningState(IntEnum):
    """Four sequential agricultural stress operational states."""
    NORMAL = 0
    PRECURSOR = 1
    EMERGING_STRESS = 2
    SEVERE_STRESS = 3


@dataclass
class PixelStateHistory:
    """Historical timeline of state transitions for a single pixel."""
    daily_states: List[EarlyWarningState] = field(default_factory=list)
    precursor_onset_idx: Optional[int] = None
    emerging_onset_idx: Optional[int] = None
    severe_onset_idx: Optional[int] = None
    optical_collapse_idx: Optional[int] = None

    @property
    def warning_lead_time_days(self) -> Optional[int]:
        """Lead time in days between precursor alert and optical/severe/emerging collapse."""
        if self.precursor_onset_idx is not None and self.severe_onset_idx is not None:
            return max(0, self.severe_onset_idx - self.precursor_onset_idx)
        elif self.precursor_onset_idx is not None and self.optical_collapse_idx is not None:
            return max(0, self.optical_collapse_idx - self.precursor_onset_idx)
        elif self.precursor_onset_idx is not None and self.emerging_onset_idx is not None:
            return max(0, self.emerging_onset_idx - self.precursor_onset_idx)
        return None


class PixelStateMachine:
    """
    Autonomous finite state machine tracking the progression of every agricultural pixel
    through Normal -> Precursor -> Emerging Stress -> Severe Stress.
    """

    def __init__(self, precursor_detector: Optional[PrecursorDetector] = None):
        self.precursor_detector = precursor_detector if precursor_detector is not None else PrecursorDetector()

    def update_state(
        self,
        current_state: EarlyWarningState,
        gasi: GASITuple,
        precursor: PrecursorAlert,
        optical_nirv_innovation: float,
    ) -> EarlyWarningState:
        """
        Transition logic:
        1. Normal -> Precursor: Leading environmental/thermal drivers active, canopy still green.
        2. Precursor -> Emerging: P(stress) climbs into [0.40, 0.70), initial canopy deficit.
        3. Emerging -> Severe: P(stress) >= 0.70 and persistent duration.
        4. Recovery: Resets back to Normal if P(stress) < 0.30 and precursor clears.
        """
        # Severe Stress condition
        if gasi.p_stress >= 0.70 and gasi.d_duration_days >= 2:
            return EarlyWarningState.SEVERE_STRESS

        # Emerging Stress condition
        if gasi.p_stress >= 0.40 or (precursor.is_precursor_active and optical_nirv_innovation < -0.10):
            return EarlyWarningState.EMERGING_STRESS

        # Precursor condition
        if precursor.is_precursor_active:
            return EarlyWarningState.PRECURSOR

        # Recovery condition
        if gasi.p_stress < 0.30 and not precursor.is_precursor_active:
            return EarlyWarningState.NORMAL

        # Default retain current state
        return current_state
