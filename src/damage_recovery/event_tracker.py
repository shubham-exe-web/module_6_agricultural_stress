"""
Earth One — Module 6: Paper 6.4 Damage & Recovery Dynamics
Agricultural Stress Event Lifecycle Tracker
Tracking: Quiescent -> Onset -> Peak -> Relieving -> Recovered / Permanent Loss
"""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional
import numpy as np

from .recovery_kinetics import RecoveryKineticsModel, RecoveryKineticsResult, ResilienceClass
from .yield_impact import YieldImpactEstimator, YieldLossEstimate
from ..stress_model.gasi_estimator import GASITuple


class StressEventStage(str, Enum):
    """Lifecycle stage of an individual agricultural stress event."""
    QUIESCENT = "quiescent"
    ONSET = "onset"
    PEAK = "peak"
    RELIEVING = "relieving"
    RECOVERED = "recovered"
    PERMANENT_LOSS = "permanent_loss"


@dataclass
class StressEventRecord:
    """Complete multi-temporal audit ledger of an agricultural stress event."""
    event_id: str
    stage: StressEventStage = StressEventStage.QUIESCENT
    onset_day: Optional[int] = None
    peak_day: Optional[int] = None
    relief_day: Optional[int] = None
    recovery_day: Optional[int] = None
    peak_severity: float = 0.0
    cumulative_stress_integral: float = 0.0
    recovery_half_life_days: Optional[float] = None
    residual_biomass_deficit: float = 0.0
    yield_loss_pct: float = 0.0
    resilience_class: Optional[ResilienceClass] = None

    # Internal tracking buffers
    daily_severities: List[float] = field(default_factory=list)
    daily_ks: List[float] = field(default_factory=list)
    daily_doys: List[int] = field(default_factory=list)
    post_relief_nirv: List[float] = field(default_factory=list)
    post_relief_days: List[int] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_id": self.event_id,
            "stage": self.stage.value,
            "onset_day": self.onset_day,
            "peak_day": self.peak_day,
            "relief_day": self.relief_day,
            "recovery_day": self.recovery_day,
            "peak_severity": round(self.peak_severity, 4),
            "cumulative_stress_integral": round(self.cumulative_stress_integral, 4),
            "recovery_half_life_days": round(self.recovery_half_life_days, 2) if self.recovery_half_life_days is not None else None,
            "residual_biomass_deficit": round(self.residual_biomass_deficit, 4),
            "yield_loss_pct": round(self.yield_loss_pct, 2),
            "resilience_class": self.resilience_class.value if self.resilience_class is not None else None,
        }


class TrajectoryTracker:
    """
    Stateful tracker evaluating pixel-level stress events through their complete trajectory:
    Quiescent -> Onset -> Peak -> Relieving -> Recovered / Permanent Loss
    """

    def __init__(
        self,
        crop_type: str = "general",
        sow_doy: int = 120,
        harvest_doy: int = 285,
        pre_stress_nirv: float = 0.35,
    ):
        self.crop_type = crop_type
        self.sow_doy = sow_doy
        self.harvest_doy = harvest_doy
        self.pre_stress_nirv = pre_stress_nirv

        self.current_event: Optional[StressEventRecord] = None
        self.completed_events: List[StressEventRecord] = []
        self._event_counter = 0

    def step(
        self,
        day_idx: int,
        doy: int,
        gasi: GASITuple,
        ks_stress: float,
        nirv_obs: float,
        nirv_expected: float,
    ) -> StressEventRecord:
        """
        Process a single daily observation and advance the event lifecycle.
        """
        is_stress_active = bool(gasi.p_stress >= 0.40)
        is_environmental_relief = bool(ks_stress >= 0.75 and gasi.p_stress < 0.35)

        # 1. If no event is currently open and stress begins: ONSET
        if self.current_event is None:
            if is_stress_active:
                self._event_counter += 1
                self.current_event = StressEventRecord(
                    event_id=f"EVT-{self._event_counter:04d}",
                    stage=StressEventStage.ONSET,
                    onset_day=day_idx,
                    peak_day=day_idx,
                    peak_severity=gasi.s_severity,
                )
                self.current_event.daily_severities.append(gasi.s_severity)
                self.current_event.daily_ks.append(ks_stress)
                self.current_event.daily_doys.append(doy)
            return self.current_event or StressEventRecord(
                event_id="QUIESCENT",
                stage=StressEventStage.QUIESCENT,
            )

        evt = self.current_event
        evt.daily_severities.append(gasi.s_severity)
        evt.daily_ks.append(ks_stress)
        evt.daily_doys.append(doy)

        # Update peak severity
        if gasi.s_severity > evt.peak_severity:
            evt.peak_severity = gasi.s_severity
            evt.peak_day = day_idx

        # 2. Transition from ONSET to PEAK if stress persists and is severe
        if evt.stage == StressEventStage.ONSET:
            if gasi.p_stress >= 0.70 or gasi.d_duration_days >= 3:
                evt.stage = StressEventStage.PEAK

        # 3. Transition from ONSET or PEAK to RELIEVING when environmental forcing abates
        if evt.stage in [StressEventStage.ONSET, StressEventStage.PEAK]:
            if is_environmental_relief:
                evt.stage = StressEventStage.RELIEVING
                evt.relief_day = day_idx
                # Calculate yield impact up to relief
                yield_loss_res: YieldLossEstimate = YieldImpactEstimator.estimate_event_yield_loss(
                    crop_type=self.crop_type,
                    daily_ks_values=np.array(evt.daily_ks),
                    daily_doys=np.array(evt.daily_doys),
                    sow_doy=self.sow_doy,
                    harvest_doy=self.harvest_doy,
                )
                evt.yield_loss_pct = yield_loss_res.relative_yield_loss_pct
                evt.cumulative_stress_integral = yield_loss_res.stress_integral_severity_days

        # 4. In RELIEVING stage, track canopy recovery trajectory
        if evt.stage == StressEventStage.RELIEVING:
            evt.post_relief_days.append(day_idx - (evt.relief_day or day_idx))
            evt.post_relief_nirv.append(nirv_obs)

            # Fit recovery kinetics
            if len(evt.post_relief_days) >= 2:
                kinetics: RecoveryKineticsResult = RecoveryKineticsModel.fit_recovery_trajectory(
                    days_since_relief=np.array(evt.post_relief_days),
                    nirv_trajectory=np.array(evt.post_relief_nirv),
                    pre_stress_nirv=self.pre_stress_nirv,
                )
                evt.recovery_half_life_days = kinetics.t_half_life_days
                evt.residual_biomass_deficit = kinetics.residual_deficit
                evt.resilience_class = kinetics.resilience_class

            # Recovery criteria: NIRv restored to >= 90% of expectation
            if nirv_obs >= 0.90 * nirv_expected:
                evt.stage = StressEventStage.RECOVERED
                evt.recovery_day = day_idx
                self.completed_events.append(evt)
                self.current_event = None
                return evt
            # Permanent loss criteria: sustained failure to rebound (> 10 days post-relief and NIRv < 75%)
            elif len(evt.post_relief_days) >= 10 and nirv_obs < 0.75 * nirv_expected:
                evt.stage = StressEventStage.PERMANENT_LOSS
                self.completed_events.append(evt)
                self.current_event = None
                return evt

        return evt
