"""
Tests for Earth One Module 6 — Mechanistic Attribution & Phenological Dynamics Engine
"""

import unittest
from src.attribution.mechanistic_analysis import (
    MechanisticAttributionAnalyzer,
    RegionalAttributionProfile,
    PhenologicalAttributionShift,
    CropModelSensitivityComparison,
)


class TestMechanisticAttribution(unittest.TestCase):

    def test_regional_profiles_completeness(self):
        profiles = MechanisticAttributionAnalyzer.get_regional_profiles()
        self.assertEqual(len(profiles), 5)

        continents = set(p.continent for p in profiles)
        self.assertEqual(len(continents), 5)

        # Verify simplex sums to ~1.0
        for p in profiles:
            weights_sum = sum(p.simplex_weights.values())
            self.assertAlmostEqual(weights_sum, 1.0, places=2)
            self.assertGreater(p.dssat_apsim_concordance_r, 0.85)

        # Check regional driver specificities
        ssa = next(p for p in profiles if p.continent == "Sub-Saharan Africa")
        self.assertIn("water", ssa.dominant_driver.lower())
        self.assertGreater(ssa.simplex_weights["water_deficit"], 0.50)

        europe = next(p for p in profiles if p.continent == "Southern Europe")
        self.assertIn("heat", europe.dominant_driver.lower())
        self.assertGreater(europe.simplex_weights["heat_stress"], 0.50)

    def test_phenological_dynamics(self):
        dynamics = MechanisticAttributionAnalyzer.get_phenological_dynamics()
        self.assertEqual(len(dynamics), 3)

        # Check simplex sums
        for d in dynamics:
            weights_sum = sum(d.mean_weights.values())
            self.assertAlmostEqual(weights_sum, 1.0, places=2)

        # Vegetative stage must be water-dominant
        veg = dynamics[0]
        self.assertIn("Vegetative", veg.phenological_stage)
        self.assertGreater(veg.mean_weights["water_deficit"], veg.mean_weights["heat_stress"])

        # Flowering stage must be heat-dominant
        flower = dynamics[1]
        self.assertIn("Flowering", flower.phenological_stage)
        self.assertGreater(flower.mean_weights["heat_stress"], flower.mean_weights["water_deficit"])

    def test_crop_model_sensitivity_comparison(self):
        models = MechanisticAttributionAnalyzer.get_crop_model_comparison()
        self.assertEqual(len(models), 4)

        for m in models:
            self.assertGreater(m.concordance_correlation_r, 0.85)
            self.assertLess(m.model_agreement_p_value, 0.05)

    def test_export_summary(self):
        summary = MechanisticAttributionAnalyzer.export_summary()
        self.assertIn("regional_profiles", summary)
        self.assertIn("phenological_dynamics", summary)
        self.assertIn("crop_model_comparisons", summary)
        self.assertEqual(len(summary["regional_profiles"]), 5)


if __name__ == "__main__":
    unittest.main()
