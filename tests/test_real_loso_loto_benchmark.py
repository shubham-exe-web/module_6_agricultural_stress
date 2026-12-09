"""Unit tests directly verifying the real NASA POWER + MODIS MOD13Q1 5-testbed LOSO/LOTO pipeline."""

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
        reg = json.load(open(reg_path, encoding="utf-8"))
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
        self.assertEqual(res["benchmark_version"], "2.1.1")
        self.assertEqual(len(res["events"]), 10)
        self.assertIn("P30_Anom", res["model_metrics"])
        self.assertIn("Multimodal_LOSO", res["model_metrics"])
        self.assertIn("Multimodal_LOTO", res["model_metrics"])
        # Verify Nebraska 2012 standalone diagnostic is explicitly computed and recorded
        diag = res["nebraska_2012_standalone_precursor_diagnostic"]
        self.assertIsNotNone(diag)
        self.assertEqual(diag["standalone_precursor_onset_doy"], 135)
        self.assertEqual(diag["real_modis_vci_onset_doy"], 193)
        self.assertEqual(diag["standalone_precursor_lead_days"], 58)


if __name__ == "__main__":
    unittest.main()
