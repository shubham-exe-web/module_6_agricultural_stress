"""
Tests for Earth One Module 6 — Paper 6.4 Damage & Recovery Dynamics
"""

import unittest
import numpy as np
from src.stress_model.gasi_estimator import GASITuple, GASIStressClass
from src.damage_recovery.recovery_kinetics import (
    RecoveryKineticsModel,
    RecoveryKineticsResult,
    ResilienceClass,
)
from src.damage_recovery.yield_impact import (
    YieldImpactEstimator,
    YieldLossEstimate,
)
from src.damage_recovery.event_tracker import (
    TrajectoryTracker,
    StressEventStage,
    StressEventRecord,
)


class TestDamageAndRecovery(unittest.TestCase):

    def test_recovery_kinetics_rapid_rebound(self):
        # Days 0, 1, 2, 4, 6
        days = np.array([0, 1, 2, 4, 6])
        # Rapidly rising from 0.18 to 0.34 (near 0.35 pre-stress)
        nirv = np.array([0.18, 0.28, 0.32, 0.34, 0.34])
        pre_stress = 0.35

        res = RecoveryKineticsModel.fit_recovery_trajectory(days, nirv, pre_stress)
        self.assertLess(res.t_half_life_days, 4.0)
        self.assertEqual(res.resilience_class, ResilienceClass.RAPID_REBOUND)
        self.assertGreaterEqual(res.asymptotic_recovery_fraction, 0.90)

    def test_recovery_kinetics_permanent_senescence(self):
        # Flat failure to recover
        days = np.array([0, 2, 4, 6, 8])
        nirv = np.array([0.12, 0.12, 0.13, 0.12, 0.13])
        pre_stress = 0.35

        res = RecoveryKineticsModel.fit_recovery_trajectory(days, nirv, pre_stress)
        self.assertEqual(res.resilience_class, ResilienceClass.PERMANENT_SENESCENCE)
        self.assertGreater(res.residual_deficit, 0.50)

    def test_yield_impact_phenology_sensitivity(self):
        # Compare 10 days of severe drought (Ks=0.20) during flowering vs during ripening
        # Maize: sow=120, harvest=285
        # Flowering ~ DOY 180-210
        doys_flowering = np.arange(190, 200)
        ks_severe = np.full(10, 0.20)

        res_flowering = YieldImpactEstimator.estimate_event_yield_loss(
            crop_type="maize",
            daily_ks_values=ks_severe,
            daily_doys=doys_flowering,
            sow_doy=120,
            harvest_doy=285,
        )

        # Ripening ~ DOY 265-275
        doys_ripening = np.arange(265, 275)
        res_ripening = YieldImpactEstimator.estimate_event_yield_loss(
            crop_type="maize",
            daily_ks_values=ks_severe,
            daily_doys=doys_ripening,
            sow_doy=120,
            harvest_doy=285,
        )

        # Flowering should have significantly higher yield loss penalty than ripening
        self.assertGreater(
            res_flowering.relative_yield_loss_pct,
            res_ripening.relative_yield_loss_pct * 3.0,
        )
        self.assertEqual(res_flowering.dominant_impact_stage, "flowering")
        self.assertEqual(res_ripening.dominant_impact_stage, "ripening")

    def test_trajectory_tracker_full_lifecycle(self):
        tracker = TrajectoryTracker(
            crop_type="maize",
            sow_doy=120,
            harvest_doy=285,
            pre_stress_nirv=0.35,
        )

        # Days 0-4: Normal healthy
        for d in range(5):
            gasi_normal = GASITuple(p_stress=0.1, s_severity=0.05, d_duration_days=0, c_confidence=0.9, stress_class=GASIStressClass.NORMAL)
            evt = tracker.step(day_idx=d, doy=180 + d, gasi=gasi_normal, ks_stress=1.0, nirv_obs=0.35, nirv_expected=0.35)
            self.assertEqual(evt.stage, StressEventStage.QUIESCENT)

        # Day 5: Onset
        gasi_onset = GASITuple(p_stress=0.55, s_severity=0.45, d_duration_days=1, c_confidence=0.9, stress_class=GASIStressClass.MODERATE_STRESS)
        evt = tracker.step(day_idx=5, doy=185, gasi=gasi_onset, ks_stress=0.5, nirv_obs=0.32, nirv_expected=0.35)
        self.assertEqual(evt.stage, StressEventStage.ONSET)

        # Days 6-9: Peak
        for d in range(6, 10):
            gasi_peak = GASITuple(p_stress=0.85, s_severity=0.80, d_duration_days=d - 5, c_confidence=0.9, stress_class=GASIStressClass.SEVERE_STRESS)
            evt = tracker.step(day_idx=d, doy=180 + d, gasi=gasi_peak, ks_stress=0.2, nirv_obs=0.20, nirv_expected=0.35)
        self.assertEqual(evt.stage, StressEventStage.PEAK)
        self.assertAlmostEqual(evt.peak_severity, 0.80)

        # Day 10: Environmental relief (Ks returns to 0.9, P(stress) drops)
        gasi_relieved = GASITuple(p_stress=0.25, s_severity=0.20, d_duration_days=0, c_confidence=0.9, stress_class=GASIStressClass.NORMAL)
        evt = tracker.step(day_idx=10, doy=190, gasi=gasi_relieved, ks_stress=0.95, nirv_obs=0.22, nirv_expected=0.35)
        self.assertEqual(evt.stage, StressEventStage.RELIEVING)
        self.assertEqual(evt.relief_day, 10)
        self.assertGreater(evt.yield_loss_pct, 0.0)

        # Days 11-13: Rapid canopy recovery
        tracker.step(day_idx=11, doy=191, gasi=gasi_relieved, ks_stress=1.0, nirv_obs=0.28, nirv_expected=0.35)
        tracker.step(day_idx=12, doy=192, gasi=gasi_relieved, ks_stress=1.0, nirv_obs=0.31, nirv_expected=0.35)
        # Day 13: Rebounds to >= 90% of 0.35 (0.33 >= 0.315)
        evt = tracker.step(day_idx=13, doy=193, gasi=gasi_relieved, ks_stress=1.0, nirv_obs=0.33, nirv_expected=0.35)
        self.assertEqual(evt.stage, StressEventStage.RECOVERED)
        self.assertEqual(len(tracker.completed_events), 1)
        self.assertEqual(tracker.completed_events[0].recovery_day, 13)


if __name__ == "__main__":
    unittest.main()
