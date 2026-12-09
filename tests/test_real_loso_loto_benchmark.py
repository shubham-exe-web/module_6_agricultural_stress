"""Unit tests directly verifying the real NASA POWER + MODIS MOD13Q1 5-testbed LOSO/LOTO pipeline."""

import hashlib
import json
import os
import sys
import unittest

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(BASE_DIR, "scripts"))

import run_real_loso_loto_benchmark as rlb


class TestRealLOSOLOTOBenchmark(unittest.TestCase):
    def test_registry_and_raw_files_present(self):
        reg_path = os.path.join(BASE_DIR, "configs", "testbed_season_registry.json")
        self.assertTrue(os.path.exists(reg_path))
        with open(reg_path, encoding="utf-8") as f:
            reg = json.load(f)
        self.assertEqual(len(reg["testbeds"]), 5)
        for tb in reg["testbeds"]:
            p_file = os.path.join(BASE_DIR, "data", "raw", "testbeds", f"{tb['testbed_id']}_{tb['slug']}_nasa_power_2005_2023.json")
            m_file = os.path.join(BASE_DIR, "data", "raw", "testbeds", f"{tb['testbed_id']}_{tb['slug']}_modis_mod13q1_ndvi.json")
            self.assertTrue(os.path.exists(p_file), f"Missing {p_file}")
            self.assertTrue(os.path.exists(m_file), f"Missing {m_file}")

    def test_real_loso_loto_runs_end_to_end(self):
        panel = rlb.build_real_testbed_panel()
        self.assertGreater(len(panel["rows"]), 1200)
        res = rlb.evaluate_real_loso_loto(panel)
        self.assertEqual(res["benchmark_version"], "2.1.8")
        self.assertEqual(len(res["events"]), 10)
        self.assertIn("P30_Anom", res["model_metrics"])
        self.assertIn("Multimodal_LOSO", res["model_metrics"])
        self.assertIn("Multimodal_LOTO", res["model_metrics"])
        # Verify unified persistence rule and missed events recorded as None (not 0.0)
        for ev in res["events"]:
            if ev["loso_status"] == "Miss (FN)":
                self.assertIsNone(ev["loso_lead_days_if_detected"])
            if ev["loto_status"] == "Miss (FN)":
                self.assertIsNone(ev["loto_lead_days_if_detected"])
        # Verify genuine fitted LOSO weights are saved (used for Fig. S4)
        self.assertEqual(len(res["loso_fitted_weights"]), 5)
        # Verify Nebraska 2012 VPD-dominated precursor diagnostic is explicitly computed
        diag = res["nebraska_2012_vpd_precursor_diagnostic"]
        self.assertIsNotNone(diag)
        self.assertEqual(diag["onset_doy"], 135)
        self.assertEqual(diag["real_modis_vci_onset_doy"], 193)
        self.assertEqual(diag["lead_days_vs_modis_vci"], 58)

    def test_provenance_manifest_checksums_100pct(self):
        manifest_path = os.path.join(BASE_DIR, "data", "data_provenance_manifest.json")
        self.assertTrue(os.path.exists(manifest_path))
        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)
        checksums = manifest.get("artifact_checksums", {})
        self.assertGreater(len(checksums), 20)
        for rel_path, meta in checksums.items():
            full_path = os.path.join(BASE_DIR, rel_path)
            self.assertTrue(os.path.exists(full_path), f"Missing manifest artifact: {rel_path}")
            with open(full_path, "rb") as af:
                actual = hashlib.sha256(af.read()).hexdigest()
            self.assertEqual(actual, meta["sha256"], f"SHA-256 mismatch for {rel_path}")


if __name__ == "__main__":
    unittest.main()
