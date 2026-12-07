"""
Earth One — Module 6 Automated Test Suite
Unit Tests: ML Residual Model & Hybrid Biophysical-ML Baseline
"""

import unittest
from src.stress_model.ml_residual import MLResidualModel, MLResidualCorrections
from src.stress_model.hybrid_baseline import HybridBaselineEngine, HybridExpectedState


class TestMLResidual(unittest.TestCase):

    def test_ml_residual_predictions(self):
        """Verify that ML residual predictions remain within physical correction bounds."""
        model = MLResidualModel(crop_type="maize")
        res: MLResidualCorrections = model.predict_residuals(
            phi=0.5,                # Mid-season peak
            awc_mm=200.0,           # High AWC
            clay_pct=30.0,
            sand_pct=30.0,
            antecedent_t_mean_c=24.0,
            antecedent_precip_mm=95.0,
            antecedent_vpd_kpa=1.6,
        )
        self.assertGreater(res.delta_nirv, 0.0)      # High fertility + rain increases expected NIRv
        self.assertLess(res.delta_nirv, 0.05)
        self.assertGreater(res.delta_ndre, 0.0)
        self.assertLess(abs(res.delta_canopy_t), 1.2)
        self.assertLess(abs(res.delta_gamma0_vh), 1.8)

    def test_hybrid_baseline_engine(self):
        """Verify unified baseline Ŷ = Y_phys + ΔY_ML stays physically bounded."""
        engine = HybridBaselineEngine(awc_mm=180.0, crop_type="maize", clay_pct=28.0)
        exp: HybridExpectedState = engine.compute_hybrid_expectation(
            t2m_max_k=304.0,
            t2m_min_k=292.0,
            solar_radiation_mj=24.0,
            vpd_kpa=1.8,
            precipitation_mm=12.0,
            phi=0.5,
            is_in_season=True,
        )
        self.assertGreater(exp.nirv_expected, 0.25)
        self.assertLess(exp.nirv_expected, 0.85)
        self.assertGreater(exp.ndre_expected, 0.40)
        self.assertLess(exp.ndre_expected, 0.85)
        self.assertLess(exp.delta_t_expected, 0.0)  # Unstressed cooling

        # Extract innovations
        inn = engine.extract_innovations(
            observed_nirv=0.22,
            observed_ndre=0.38,
            observed_ndwi=0.08,
            observed_delta_t=1.5,
            observed_gamma0_vh=-17.5,
            hybrid_expected=exp,
        )
        self.assertLess(inn.nirv_innovation, 0.0)
        self.assertGreater(inn.delta_t_innovation, 0.0)


if __name__ == "__main__":
    unittest.main()
