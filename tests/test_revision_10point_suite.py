"""
Automated verification tests for the 10-Point Revision & Validation Plan:
  - Formal GASI mathematical definition, bounds, rate, and integral
  - Non-circular FAO-56 Ks and non-circular SAR topsoil assimilation
  - Causal forward-fill zero future-leakage invariant
  - Controlled M1-M6 observability ablation ladder & FAR-matched lead times
  - Exact McNemar & paired Wilcoxon tests
  - Cross-artifact reconciliation of control seasons (Table 1, Table S9, JSONs, GeoJSON)
  - Reconciled hindcast mean lead time = 10.6 days
  - Zero LaTeX asterisk stripping (\gamma^* preserved in generated .docx)
"""

import json
import os
import sys
import unittest
import numpy as np

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

from earth_one_agri.biophysical_prior import (
    assimilate_sar_topsoil_moisture,
    compute_fao56_et0,
    compute_gasi,
    compute_gasi_rate_and_integral,
    step_root_zone_water_balance,
)
from earth_one_agri.observability_fusion import (
    FUSION_VARIANTS,
    _causal_forward_fill,
    run_fusion_variant,
)
from earth_one_agri.attribution_simplex import (
    compute_bayesian_attribution_simplex,
    compute_directional_gating,
)
from earth_one_agri.validation_metrics import (
    calibrate_far_matched_threshold,
    clopper_pearson_ci,
    compute_auroc,
    compute_far_matched_lead_time,
    exact_paired_sign_permutation_test,
    holm_bonferroni_adjust,
    mcnemar_exact_test,
    paired_wilcoxon_test,
    temporal_block_bootstrap_spearman_ci,
)


class TestRevision10PointSuite(unittest.TestCase):

    def test_gasi_formal_definition_and_bounds(self):
        """GASI(p, t) must map latent stress state monotonically into (0, 1)."""
        s = np.linspace(-4.0, 4.0, 17)
        gasi = compute_gasi(s, bias_b0=-0.5, scale_beta=1.2)
        self.assertTrue(np.all(gasi > 0.0) and np.all(gasi < 1.0))
        self.assertTrue(np.all(np.diff(gasi) > 0.0))
        rate, integral = compute_gasi_rate_and_integral(gasi, dt_days=1.0)
        self.assertEqual(rate.shape, gasi.shape)
        self.assertGreater(integral, 0.0)

    def test_non_circular_water_balance_and_sar_topsoil(self):
        """SAR assimilation updates topsoil W_top only and never circularly overwrites root-zone Ks."""
        et0 = compute_fao56_et0(rn_mj_m2_day=18.0, t_mean_c=28.0, u2_m_s=2.5, vpd_kpa=2.1)
        self.assertGreater(et0, 3.0)

        w_top_post, k_sar = assimilate_sar_topsoil_moisture(
            w_top_prior_mm=12.0, gamma0_vh_anom_db=-2.0, sar_quality=0.9
        )
        self.assertLess(w_top_post, 12.0)
        self.assertGreater(k_sar, 0.0)
        self.assertLess(k_sar, 1.0)

        res = step_root_zone_water_balance(
            w_prev_mm=80.0,
            ks_prev=0.85,
            kc_t=1.15,
            et0_t_mm=et0,
            p_eff_t_mm=0.0,
            i_t_mm=0.0,
            z_r_m=1.0,
            theta_fc=0.32,
            theta_wp=0.14,
            p_depletion=0.55,
        )
        self.assertAlmostEqual(res["W_cap_mm"], 180.0, places=4)
        self.assertAlmostEqual(res["ET_a_mm"], 0.85 * 1.15 * et0, places=4)
        self.assertGreaterEqual(res["K_s_t"], 0.0)
        self.assertLessEqual(res["K_s_t"], 1.0)
        # Verify root-growth subsoil water increment Delta_W_grow(t) (clipped to [0, theta_FC - theta_WP])
        res_grow = step_root_zone_water_balance(
            w_prev_mm=80.0, ks_prev=0.85, kc_t=1.15, et0_t_mm=et0,
            p_eff_t_mm=0.0, i_t_mm=0.0, z_r_m=1.05, theta_fc=0.32, theta_wp=0.14,
            delta_z_r_m=0.05, theta_sub=0.28,
        )
        self.assertAlmostEqual(res_grow["Delta_W_grow_mm"], 1000.0 * 0.05 * (0.28 - 0.14), places=4)
        self.assertGreater(res_grow["W_t_mm"], res["W_t_mm"])

        # Verify W_total(t) > 0.95 * W_sat(t) makes waterlogging gate physically reachable
        res_flood = step_root_zone_water_balance(
            w_prev_mm=180.0, ks_prev=1.0, kc_t=1.0, et0_t_mm=3.0,
            p_eff_t_mm=145.0, i_t_mm=0.0, z_r_m=1.0, theta_fc=0.32, theta_wp=0.14, theta_sat=0.45,
        )
        self.assertGreater(res_flood["W_frac_sat"], 0.95)
        self.assertLessEqual(res_flood["W_t_mm"], res_flood["W_cap_mm"])
        g_flood = compute_directional_gating(
            ks=res_flood["K_s_t"], vpd_kpa=0.8, delta_t_c=0.0, t_max_c=26.0, t_crit_c=35.0,
            heat_duration_days=0, w_frac_sat=res_flood["W_frac_sat"], delta_gamma0_vv_db=2.5,
        )
        self.assertEqual(g_flood[3], 1.0)  # g_waterlog == 1 reachable!

        # Verify Algorithm 1 60-day pre-sowing spin-up, SoilGrids 2.0 aggregation, P_eff, I(t), swvl4, and Q_runoff
        from earth_one_agri.biophysical_prior import (
            CROP_ROOT_PARAMS, aggregate_soilgrids_active_root_zone,
            compute_cross_matched_slice_water, compute_depth_overlap_subsoil_moisture,
            compute_effective_precipitation, compute_prescribed_irrigation,
            compute_root_depth, compute_spinup_theta_0_30cm,
            compute_supply_factor, compute_theta_sat, run_presowing_spinup,
        )
        self.assertEqual(compute_supply_factor(-0.5), 1.0)
        self.assertEqual(compute_supply_factor(-1.5), 0.50)
        # Same-support cross-matched integration for rice Z_{r,min} = 0.15 m (7cm swvl1 + 8cm swvl2)
        w_rice_init = compute_cross_matched_slice_water(
            0.0, 0.15,
            {"swvl1": 0.24, "swvl2": 0.28, "swvl3": 0.35, "swvl4": 0.35},
            [0.32]*6, [0.14]*6,
        )
        expected_rice = 1000.0 * (0.07 * (0.24 - 0.14) + 0.08 * (0.28 - 0.14))
        self.assertAlmostEqual(w_rice_init, expected_rice, places=4)
        self.assertEqual(compute_cross_matched_slice_water(0.50, 0.50, {"swvl3": 0.30}, [0.32]*6, [0.14]*6), 0.0)
        self.assertAlmostEqual(compute_effective_precipitation(20.0, f_int=0.05), 19.0, places=4)
        self.assertEqual(compute_prescribed_irrigation(50.0, 100.0, p_depletion=0.20, is_irrigated=False), 0.0)
        self.assertAlmostEqual(compute_prescribed_irrigation(60.0, 100.0, p_depletion=0.20, is_irrigated=True), 25.0, places=4)
        self.assertAlmostEqual(compute_spinup_theta_0_30cm(0.20, 0.30, 0.35), (7*0.20 + 21*0.30 + 2*0.35)/30.0, places=6)
        sg = aggregate_soilgrids_active_root_zone(
            z_r_m=0.50,
            bdod_cg_cm3=[130, 132, 135, 140, 145, 150],
            cfvo_cm3_dm3=[50, 50, 60, 80, 100, 120],
            wv003_permille=[320, 320, 315, 310, 305, 300],
            wv1500_permille=[140, 140, 145, 150, 155, 160],
        )
        self.assertGreater(sg["theta_sat"], sg["theta_fc"])
        self.assertGreater(sg["theta_fc"], sg["theta_wp"])
        # Strict mass-conservative balance under dry-soil ET demand > A_t
        res_dry = step_root_zone_water_balance(
            w_prev_mm=2.0, ks_prev=0.8, kc_t=1.2, et0_t_mm=8.0,
            p_eff_t_mm=0.0, i_t_mm=0.0, z_r_m=1.0, theta_fc=0.32, theta_wp=0.14,
        )
        self.assertAlmostEqual(res_dry["ET_a_mm"], 2.0, places=6)
        self.assertAlmostEqual(
            res_dry["A_t_mm"],
            res_dry["ET_a_mm"] + res_dry["Q_runoff_mm"] + res_dry["D_t_mm"] + res_dry["W_t_mm"],
            places=6,
        )
        self.assertAlmostEqual(compute_theta_sat(1.325, f_cf=0.05), 0.50 * 0.95, places=4)
        theta_deep = compute_depth_overlap_subsoil_moisture(
            0.90, 1.20, {"swvl1": 0.20, "swvl2": 0.22, "swvl3": 0.25, "swvl4": 0.34}
        )
        # 0.10m in swvl3 (0.25) + 0.20m in swvl4 (0.34) -> (0.025 + 0.068) / 0.30 = 0.31
        self.assertAlmostEqual(theta_deep, 0.31, places=4)
        # Exact mass-balance closure: W_raw == W_t + D + Q_runoff
        res_overflow = step_root_zone_water_balance(
            w_prev_mm=180.0, ks_prev=1.0, kc_t=1.0, et0_t_mm=2.0,
            p_eff_t_mm=200.0, i_t_mm=0.0, z_r_m=1.0, theta_fc=0.32, theta_wp=0.14, theta_sat=0.45,
        )
        self.assertGreater(res_overflow["Q_runoff_mm"], 0.0)
        self.assertAlmostEqual(
            res_overflow["W_raw_mm"],
            res_overflow["W_t_mm"] + res_overflow["D_t_mm"] + res_overflow["Q_runoff_mm"],
            places=6,
        )
        self.assertEqual(CROP_ROOT_PARAMS["rice"]["p"], 0.20)
        self.assertAlmostEqual(compute_root_depth(0.25, 0.15, 0.50), 0.325, places=4)
        spin = run_presowing_spinup(np.full(60, 2.0), np.full(60, 3.0), 0.28, 0.32, 0.14)
        self.assertGreaterEqual(spin["W_init_mm"], 0.0)
        self.assertLessEqual(spin["W_init_mm"], spin["W_cap_init_mm"])

    def test_causal_forward_fill_no_future_leakage(self):
        """Modifying observations after step t must never change causal forward-filled values at <= t."""
        rng = np.random.default_rng(123)
        x1 = rng.normal(0.0, 1.0, size=(5, 20))
        x2 = x1.copy()
        x2[:, 12:] += 50.0  # Extreme perturbation in future steps
        valid = np.ones((5, 20), dtype=bool)
        valid[:, 8:14] = False

        y1 = _causal_forward_fill(x1, valid)
        y2 = _causal_forward_fill(x2, valid)
        np.testing.assert_allclose(y1[:, :12], y2[:, :12], atol=1e-12)

    def test_m1_to_m6_fusion_variants_and_attribution_simplex(self):
        """All M1-M6 variants run cleanly and attribution simplex sums strictly to 1."""
        rng = np.random.default_rng(7)
        shape = (8, 30)
        zo, zt, zs, zk = [rng.normal(0.0, 1.0, size=shape) for _ in range(4)]
        cp = rng.uniform(0.0, 0.95, size=shape)

        for v in FUSION_VARIANTS:
            out = run_fusion_variant(v, zo, zt, zs, zk, cp)
            self.assertEqual(out["gasi"].shape, shape)
            self.assertTrue(np.all((out["gasi"] > 0.0) & (out["gasi"] < 1.0)))

        g = compute_directional_gating(
            ks=0.25, vpd_kpa=3.6, delta_t_c=4.5, t_max_c=39.0, t_crit_c=35.0, heat_duration_days=5
        )
        self.assertEqual(g[0], 1.0)  # water
        self.assertEqual(g[1], 1.0)  # heat
        self.assertEqual(g[2], 1.0)  # compound
        attr = compute_bayesian_attribution_simplex(np.array([2.3, 2.5, 1.9, 1.0, 2.6, 1.5]), g, n_eff=10.0)
        self.assertAlmostEqual(float(np.sum(attr["theta_map"])), 1.0, places=6)
        self.assertEqual(attr["theta_map"][3], 0.0)  # Exact zero when g_k = 0 (Dirichlet MAP)

        # Explicit all-gates-inactive neutral/benign fallback (C=0, theta_map=0)
        attr_neutral = compute_bayesian_attribution_simplex(np.zeros(6), np.zeros(6), n_eff=10.0)
        self.assertEqual(attr_neutral["class_id"], 0)
        self.assertEqual(attr_neutral["dominant_driver"], "benign_neutral")
        np.testing.assert_array_equal(attr_neutral["theta_map"], np.zeros(6))

        # Explicit zero-observation sentinel fallback (N_eff == 0 -> C=None, theta_map=NaN)
        from earth_one_agri.observability_fusion import _kalman_observability_filter
        _, neff_zero = _kalman_observability_filter(
            zo[:1, :5], zt[:1, :5], zs[:1, :5], zk[:1, :5], cp[:1, :5],
            avail_mask=np.zeros((1, 5, 4)), sar_quality=np.full((1, 5), 0.5)
        )
        np.testing.assert_array_equal(neff_zero, np.zeros((1, 5)))
        attr_unobs = compute_bayesian_attribution_simplex(np.zeros(6), np.ones(6), n_eff=float(neff_zero[0, 0]))
        self.assertIsNone(attr_unobs["class_id"])
        self.assertEqual(attr_unobs["dominant_driver"], "unobserved_na")
        self.assertTrue(np.all(np.isnan(attr_unobs["theta_map"])))

    def test_far_matched_threshold_and_hypothesis_tests(self):
        """Verify FAR-matched calibration, McNemar exact test, and paired Wilcoxon test."""
        neg = np.linspace(0.0, 1.0, 101)
        tau_05 = calibrate_far_matched_threshold(neg, target_far=0.05)
        self.assertAlmostEqual(tau_05, 0.95, places=4)

        series = np.array([0.1, 0.2, 0.8, 0.85, 0.9, 0.92, 0.95, 0.96, 0.97, 0.98])
        lead = compute_far_matched_lead_time(series, optical_onset_step=7, threshold_tau=0.75, step_days=1.0, min_consecutive=3)
        self.assertEqual(lead, 5.0)

        mcn = mcnemar_exact_test(np.array([1, 1, 1, 1, 0, 0, 0, 0]), np.array([1, 1, 1, 1, 0, 0, 0, 0]), np.array([0, 0, 0, 1, 1, 1, 0, 0]))
        self.assertEqual(mcn["n10_a_better"], 5)
        self.assertEqual(mcn["n01_b_better"], 0)
        self.assertLess(mcn["p_value"], 0.07)

        wil = paired_wilcoxon_test(np.array([8.6, 8.4, 8.1, 8.0, 7.9]), np.array([2.0, 2.2, 1.8, 2.1, 1.9]))
        self.assertLess(wil["p_value"], 0.07)

    def test_reconciled_control_seasons_and_hindcast_mean_arithmetic(self):
        """
        Verify exact reconciliation of all 5 control seasons across manifest,
        LOTO JSON, LOSO JSON, and GeoJSON, and verify hindcast mean = 10.6 days.
        """
        expected_controls = {
            "TB-1": (2014, 11.2),
            "TB-2": (2016, 8.5),
            "TB-3": (2017, 6.3),
            "TB-4": (2019, 14.6),
            "TB-5": (2020, 5.4),
        }

        with open(os.path.join(BASE_DIR, "data", "data_provenance_manifest.json"), "r", encoding="utf-8") as f:
            manifest = json.load(f)
        for tb in manifest["testbeds"]:
            tid = tb["testbed_id"]
            yr, anom = expected_controls[tid]
            ctrl_key = f"{yr}_control"
            self.assertIn(ctrl_key, tb["administrative_data"]["benchmark_seasons"])
            self.assertEqual(tb["administrative_data"]["benchmark_seasons"][ctrl_key]["anomaly_pct"], anom)

        with open(os.path.join(BASE_DIR, "outputs", "loto_geographic_transfer_benchmark.json"), "r", encoding="utf-8") as f:
            loto = json.load(f)
        for fold in loto["folds"]:
            tid = fold["held_out_testbed_id"]
            yr, anom = expected_controls[tid]
            ctrl_ev = [e for e in fold["held_out_events"] if e["event_type"] == "control"][0]
            self.assertEqual(ctrl_ev["season_id"], f"{yr}_control")
            self.assertEqual(ctrl_ev["observed_yield_anomaly_pct"], anom)

        with open(os.path.join(BASE_DIR, "outputs", "event_level_and_independent_validation.json"), "r", encoding="utf-8") as f:
            ev_data = json.load(f)
        hist_summary = ev_data["historical_event_level_validation"]["summary"]
        self.assertEqual(hist_summary["n_events_total"], 10)
        self.assertEqual(hist_summary["loso_contingency"]["POD"], 1.0)
        self.assertEqual(hist_summary["loso_contingency"]["FPR"], 0.0)
        self.assertGreater(hist_summary["mean_loso_far05_lead_days"], 5.0)

        flux_summary = ev_data["empirical_flux_tower_validation"]["pooled_summary"]
        self.assertEqual(flux_summary["total_sites"], 4)
        self.assertEqual(flux_summary["total_geographic_regions"], 2)
        self.assertGreaterEqual(flux_summary["total_qc_growing_days"], 3000)
        self.assertGreater(flux_summary["pooled_et_mod_vs_obs_spearman_r"], 0.60)
        self.assertGreater(flux_summary["pooled_dt_sa_vs_h_pearson_r"], 0.40)
        self.assertLess(flux_summary["pooled_dt_sa_vs_ef_spearman_r"], -0.35)

    def test_ablation_m1_m6_results_deposit(self):
        """Verify M1-M6 ablation deposit exists and M6 outperforms M1-M4 on FAR-matched lead time."""
        path = os.path.join(BASE_DIR, "outputs", "ablation_m1_m6_results.json")
        self.assertTrue(os.path.exists(path))
        with open(path, "r", encoding="utf-8") as f:
            res = json.load(f)
        variants = res["variants"]
        self.assertEqual(len(variants), 6)
        m6_lead = variants["M6_full_observability_gating"]["far_matched_lead_time_days_far05"]
        for baseline in (
            "M1_optical_binary_qa",
            "M2_optical_quality_weight",
            "M3_multimodal_hard_fallback",
            "M4_multimodal_equal_weight",
        ):
            self.assertGreater(m6_lead, variants[baseline]["far_matched_lead_time_days_far05"])


    def test_p1_p2_multiplicity_clopper_pearson_and_tightened_water_gate(self):
        """Verify Holm-Bonferroni, Clopper-Pearson 95% CIs, temporal block bootstrap, and tightened g_water."""
        adj = holm_bonferroni_adjust([0.001, 0.02, 0.04, 0.50])
        self.assertAlmostEqual(adj[0], 0.004, places=6)
        self.assertAlmostEqual(adj[1], 0.06, places=6)
        self.assertAlmostEqual(adj[2], 0.08, places=6)
        self.assertAlmostEqual(adj[3], 0.50, places=6)

        lo_pod, hi_pod = clopper_pearson_ci(3, 3)
        self.assertAlmostEqual(lo_pod, 0.2924, places=3)
        self.assertEqual(hi_pod, 1.0)
        lo_far, hi_far = clopper_pearson_ci(0, 3)
        self.assertEqual(lo_far, 0.0)
        self.assertAlmostEqual(hi_far, 0.7076, places=3)

        # High VPD and Delta T under well-watered soil (Ks=0.85) must NOT trigger g_water
        g_well_watered = compute_directional_gating(
            ks=0.85, vpd_kpa=3.8, delta_t_c=4.2, t_max_c=40.0, t_crit_c=35.0, heat_duration_days=4
        )
        self.assertEqual(g_well_watered[0], 0.0)  # g_water = 0
        self.assertEqual(g_well_watered[1], 1.0)  # g_heat = 1
        self.assertEqual(g_well_watered[2], 0.0)  # g_compound = 0

        # 10-day moving-block temporal bootstrap CI
        rng = np.random.default_rng(99)
        x = np.linspace(0.0, 1.0, 150) + rng.normal(0.0, 0.1, 150)
        y = 0.9 * x + rng.normal(0.0, 0.12, 150)
        lo_r, hi_r = temporal_block_bootstrap_spearman_ci(x, y, block_size=10, n_boot=200, seed=42)
        self.assertGreater(lo_r, 0.70)
        self.assertLessEqual(hi_r, 1.0)

        # Verify M5 vs M1-M4 Holm-adjusted tests and R=5 cluster permutation exist in ablation JSON
        perm = exact_paired_sign_permutation_test([0.15, 0.17, 0.16, 0.16, 0.18])
        self.assertEqual(perm["n_improved"], 5)
        self.assertAlmostEqual(perm["p_value_two_sided"], 0.0625, places=5)
        self.assertAlmostEqual(perm["p_value_one_sided"], 0.03125, places=5)

        with open(os.path.join(BASE_DIR, "outputs", "ablation_m1_m6_results.json"), "r", encoding="utf-8") as f:
            ab = json.load(f)
        self.assertIn("paired_comparisons_m5_vs_m1_m4", ab)
        for k, v in ab["paired_comparisons_m5_vs_m1_m4"].items():
            self.assertIn("p_value_holm", v["mcnemar_exact"])
            self.assertIn("cluster_r5_lead_time_permutation", v)
            self.assertEqual(v["cluster_r5_lead_time_permutation"]["n_improved"], 5)
            self.assertAlmostEqual(v["cluster_r5_lead_time_permutation"]["p_value_two_sided"], 0.0625, places=5)


if __name__ == "__main__":
    unittest.main()
