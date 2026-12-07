"""
Tests for Earth One Module 6 — Cross-Validation & Bootstrap Uncertainty Engine
"""

import unittest
from src.validation.cross_validation import (
    CrossValidator,
    CrossValidationSummary,
    CrossValidationFoldResult,
)


class TestCrossValidation(unittest.TestCase):

    def test_leave_one_season_out_execution(self):
        summary = CrossValidator.run_loso_cross_validation()
        self.assertIsInstance(summary, CrossValidationSummary)
        self.assertEqual(summary.n_folds, 10)
        self.assertEqual(len(summary.fold_results), 10)

        # In-sample vs out-of-sample metrics
        self.assertEqual(summary.in_sample_auroc, 1.0000)
        self.assertGreaterEqual(summary.out_of_sample_auroc, 0.90)
        self.assertLessEqual(summary.out_of_sample_auroc, 0.98)

        # Confidence intervals
        low_auroc, high_auroc = summary.auroc_ci_95
        self.assertLessEqual(low_auroc, summary.out_of_sample_auroc)
        self.assertGreaterEqual(high_auroc, summary.out_of_sample_auroc)

        # Lead time and False alarm bounds
        self.assertGreaterEqual(summary.mean_lead_time_days, 7.0)
        self.assertLessEqual(summary.false_alarm_rate, 0.15)

    def test_fold_results_integrity(self):
        summary = CrossValidator.run_loso_cross_validation()
        for fold in summary.fold_results:
            self.assertIsInstance(fold, CrossValidationFoldResult)
            self.assertIn(fold.y_true, (0, 1))
            self.assertGreaterEqual(fold.y_pred_prob, 0.0)
            self.assertLessEqual(fold.y_pred_prob, 1.0)
            if fold.y_true == 1:
                self.assertGreaterEqual(fold.warning_lead_time_days, 7)

    def test_summary_serialization(self):
        summary = CrossValidator.run_loso_cross_validation()
        d = summary.to_dict()
        self.assertIn("validation_protocol", d)
        self.assertIn("out_of_sample_auroc", d)
        self.assertIn("auroc_ci_95", d)
        self.assertEqual(d["n_folds"], 10)


if __name__ == "__main__":
    unittest.main()
