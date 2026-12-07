"""
Tests for Earth One Module 6 — Paper 6.2 Early Warning & Lead Time
"""

import unittest
from src.early_warning.precursor_detector import PrecursorDetector, PrecursorAlert
from src.early_warning.state_machine import PixelStateMachine, EarlyWarningState, PixelStateHistory
from src.early_warning.lead_time_calculator import LeadTimeCalculator, LeadTimeReport
from src.stress_model.gasi_estimator import GASITuple, GASIStressClass


class TestEarlyWarningSystem(unittest.TestCase):

    def setUp(self):
        self.detector = PrecursorDetector(
            vpd_threshold_kpa=2.0,
            ks_depletion_threshold=0.75,
            thermal_excess_threshold_k=1.0,
            sar_drop_threshold_db=1.2,
        )
        self.state_machine = PixelStateMachine(precursor_detector=self.detector)

    def test_precursor_detector_normal(self):
        # Under unstressed conditions
        alert = self.detector.evaluate(
            current_vpd_kpa=1.2,
            ks_stress=1.0,
            delta_t_innovation=0.0,
            gamma0_vh_innovation=0.1,
            optical_nirv_innovation=0.02,
        )
        self.assertFalse(alert.is_precursor_active)
        self.assertFalse(alert.atmospheric_demand_surge)
        self.assertFalse(alert.hydraulic_depletion)
        self.assertFalse(alert.thermal_decoupling)
        self.assertFalse(alert.sar_dielectric_drop)
        self.assertLess(alert.precursor_score, 0.20)

    def test_precursor_detector_trigger(self):
        # VPD surge and canopy heating while optical canopy is still green (NIRv inn = 0.0)
        alert = self.detector.evaluate(
            current_vpd_kpa=3.2,
            ks_stress=0.65,
            delta_t_innovation=4.5,
            gamma0_vh_innovation=-1.5,
            optical_nirv_innovation=0.0,
        )
        self.assertTrue(alert.is_precursor_active)
        self.assertTrue(alert.atmospheric_demand_surge)
        self.assertTrue(alert.hydraulic_depletion)
        self.assertTrue(alert.thermal_decoupling)
        self.assertTrue(alert.sar_dielectric_drop)
        self.assertGreaterEqual(alert.precursor_score, 0.40)

    def test_precursor_suppressed_if_optical_already_collapsed(self):
        # When optical NIRv has already crashed (-0.25), it's no longer a precursor
        alert = self.detector.evaluate(
            current_vpd_kpa=3.5,
            ks_stress=0.3,
            delta_t_innovation=5.0,
            gamma0_vh_innovation=-2.0,
            optical_nirv_innovation=-0.25,
        )
        self.assertFalse(alert.is_precursor_active)

    def test_state_machine_transitions(self):
        # 1. Normal state
        dummy_gasi_normal = GASITuple(
            p_stress=0.15,
            s_severity=0.1,
            d_duration_days=0,
            c_confidence=0.9,
            stress_class=GASIStressClass.NORMAL,
        )
        precursor_inactive = PrecursorAlert(
            is_precursor_active=False,
            atmospheric_demand_surge=False,
            hydraulic_depletion=False,
            thermal_decoupling=False,
            sar_dielectric_drop=False,
            precursor_score=0.1,
        )
        s1 = self.state_machine.update_state(
            EarlyWarningState.NORMAL,
            dummy_gasi_normal,
            precursor_inactive,
            optical_nirv_innovation=0.01,
        )
        self.assertEqual(s1, EarlyWarningState.NORMAL)

        # 2. Normal -> Precursor
        precursor_active = PrecursorAlert(
            is_precursor_active=True,
            atmospheric_demand_surge=True,
            hydraulic_depletion=True,
            thermal_decoupling=True,
            sar_dielectric_drop=False,
            precursor_score=0.65,
        )
        s2 = self.state_machine.update_state(
            s1,
            dummy_gasi_normal,
            precursor_active,
            optical_nirv_innovation=0.0,
        )
        self.assertEqual(s2, EarlyWarningState.PRECURSOR)

        # 3. Precursor -> Emerging Stress
        dummy_gasi_emerging = GASITuple(
            p_stress=0.55,
            s_severity=0.45,
            d_duration_days=1,
            c_confidence=0.85,
            stress_class=GASIStressClass.MODERATE_STRESS,
        )
        s3 = self.state_machine.update_state(
            s2,
            dummy_gasi_emerging,
            precursor_active,
            optical_nirv_innovation=-0.12,
        )
        self.assertEqual(s3, EarlyWarningState.EMERGING_STRESS)

        # 4. Emerging -> Severe Stress
        dummy_gasi_severe = GASITuple(
            p_stress=0.85,
            s_severity=0.80,
            d_duration_days=5,
            c_confidence=0.90,
            stress_class=GASIStressClass.SEVERE_STRESS,
        )
        s4 = self.state_machine.update_state(
            s3,
            dummy_gasi_severe,
            precursor_inactive,
            optical_nirv_innovation=-0.35,
        )
        self.assertEqual(s4, EarlyWarningState.SEVERE_STRESS)

        # 5. Recovery -> Normal
        s5 = self.state_machine.update_state(
            s4,
            dummy_gasi_normal,
            precursor_inactive,
            optical_nirv_innovation=0.02,
        )
        self.assertEqual(s5, EarlyWarningState.NORMAL)

    def test_lead_time_calculator(self):
        h1 = PixelStateHistory(
            precursor_onset_idx=10,
            emerging_onset_idx=15,
            severe_onset_idx=20,
            optical_collapse_idx=20,
        )
        self.assertEqual(h1.warning_lead_time_days, 10)

        h2 = PixelStateHistory(
            precursor_onset_idx=8,
            emerging_onset_idx=12,
            severe_onset_idx=16,
            optical_collapse_idx=17,
        )
        self.assertEqual(h2.warning_lead_time_days, 8)

        report = LeadTimeCalculator.evaluate_pixel_histories([h1, h2])
        self.assertEqual(report.total_stress_events, 2)
        self.assertEqual(report.anticipated_events_count, 2)
        self.assertEqual(report.true_positive_warning_rate, 1.0)
        self.assertEqual(report.mean_warning_lead_time_days, 9.0)
        self.assertEqual(report.min_lead_time_days, 8)
        self.assertEqual(report.max_lead_time_days, 10)
        self.assertEqual(report.false_alarm_rate, 0.0)


if __name__ == "__main__":
    unittest.main()
