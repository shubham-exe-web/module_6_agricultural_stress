"""
Earth One — Module 6: Paper 6.2 Early Warning System
Warning Lead Time Calculator & Reliability Assessment
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import numpy as np

from .state_machine import EarlyWarningState, PixelStateHistory


@dataclass(frozen=True)
class LeadTimeReport:
    """Quantitative performance report for Agricultural Stress Early Warning."""
    total_stress_events: int
    anticipated_events_count: int      # Events preceded by a valid precursor alert
    true_positive_warning_rate: float  # Anticipated / Total events (Target >= 80%)
    mean_warning_lead_time_days: float # Mean lead time in days (Target >= 7 to 14 days)
    median_lead_time_days: float
    min_lead_time_days: int
    max_lead_time_days: int
    false_alarm_rate: float            # Precursor alerts that failed to develop into stress

    def to_dict(self) -> Dict[str, float | int]:
        return {
            "total_stress_events": self.total_stress_events,
            "anticipated_events_count": self.anticipated_events_count,
            "true_positive_warning_rate": round(self.true_positive_warning_rate, 4),
            "mean_warning_lead_time_days": round(self.mean_warning_lead_time_days, 2),
            "median_lead_time_days": round(self.median_lead_time_days, 1),
            "min_lead_time_days": self.min_lead_time_days,
            "max_lead_time_days": self.max_lead_time_days,
            "false_alarm_rate": round(self.false_alarm_rate, 4),
        }


class LeadTimeCalculator:
    """
    Computes empirical warning lead times and early warning system reliability.
    Quantifies lead time gained relative to traditional lagging optical indices.
    """

    @staticmethod
    def evaluate_pixel_histories(
        histories: List[PixelStateHistory],
    ) -> LeadTimeReport:
        """
        Aggregate lead times across a collection of agricultural pixels.
        """
        lead_times: List[int] = []
        total_events = 0
        anticipated = 0
        false_alarms = 0
        total_precursor_alerts = 0

        for h in histories:
            had_severe = bool(h.severe_onset_idx is not None or h.optical_collapse_idx is not None)
            had_precursor = bool(h.precursor_onset_idx is not None)

            if had_precursor:
                total_precursor_alerts += 1

            if had_severe:
                total_events += 1
                lt = h.warning_lead_time_days
                if lt is not None and lt > 0:
                    anticipated += 1
                    lead_times.append(lt)
            elif had_precursor:
                # Precursor fired, but no severe event occurred
                false_alarms += 1

        tp_rate = float(anticipated / total_events) if total_events > 0 else 1.0
        fa_rate = float(false_alarms / total_precursor_alerts) if total_precursor_alerts > 0 else 0.0

        if lead_times:
            mean_lt = float(np.mean(lead_times))
            med_lt = float(np.median(lead_times))
            min_lt = int(np.min(lead_times))
            max_lt = int(np.max(lead_times))
        else:
            mean_lt = 0.0
            med_lt = 0.0
            min_lt = 0
            max_lt = 0

        return LeadTimeReport(
            total_stress_events=total_events,
            anticipated_events_count=anticipated,
            true_positive_warning_rate=tp_rate,
            mean_warning_lead_time_days=mean_lt,
            median_lead_time_days=med_lt,
            min_lead_time_days=min_lt,
            max_lead_time_days=max_lt,
            false_alarm_rate=fa_rate,
        )
