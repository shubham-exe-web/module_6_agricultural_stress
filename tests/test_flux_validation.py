"""
Earth One — Module 6 Automated Test Suite
Unit Tests: Tier-1 Eddy Covariance Flux Validation Engine
"""

import unittest
import numpy as np
from src.validation.flux_validator import (
    DailyFluxObservation,
    FluxTowerValidator,
    FluxValidationReport,
)


class TestFluxValidation(unittest.TestCase):

    def test_flux_tower_validation_correlation(self):
        """Verify correlation against in-situ tower evaporative stress index (ESI)."""
        np.random.seed(42)
        days = 30
        tower_obs = []
        gasi_series = np.zeros(days)

        for d in range(days):
            # Normal days (0-14): GPP ~ 12 gC/m^2/day, ET ~ 5.5 mm, PET ~ 6.0 mm -> ESI ~ 0.08
            if d < 15 or d > 25:
                gpp = 12.0 + np.random.normal(0, 0.5)
                et = 5.2 + np.random.normal(0, 0.2)
                pet = 5.8 + np.random.normal(0, 0.2)
                gasi = 0.20 + np.random.normal(0, 0.04)
            # Severe drought event (15-25): GPP drops to 3 gC, ET drops to 1.5 mm, PET rises to 8 mm -> ESI ~ 0.81
            else:
                gpp = 3.5 + np.random.normal(0, 0.5)
                et = 1.4 + np.random.normal(0, 0.2)
                pet = 7.8 + np.random.normal(0, 0.3)
                gasi = 0.82 + np.random.normal(0, 0.05)

            tower_obs.append(
                DailyFluxObservation(
                    date_iso=f"2025-07-{d+1:02d}",
                    gpp_g_c_m2_day=float(gpp),
                    et_actual_mm=float(et),
                    pet_potential_mm=float(pet),
                )
            )
            gasi_series[d] = float(np.clip(gasi, 0.0, 1.0))

        validator = FluxTowerValidator(target_r_threshold=0.70)
        report: FluxValidationReport = validator.validate(
            tower_site_id="US-Ne1",
            tower_fluxes=tower_obs,
            gasi_predictions=gasi_series,
        )

        self.assertEqual(report.tower_site_id, "US-Ne1")
        self.assertEqual(report.num_days_evaluated, 30)
        self.assertGreater(report.pearson_r_esi, 0.85)       # Strong correlation with ESI
        self.assertLess(report.p_value_esi, 0.001)
        self.assertGreater(report.pearson_r_gpp_deficit, 0.85)  # Correlates with GPP collapse
        self.assertGreater(report.detection_auroc, 0.95)
        self.assertTrue(report.target_criterion_met)


if __name__ == "__main__":
    unittest.main()
