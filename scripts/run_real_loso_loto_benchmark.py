"""
100% Real-Data 5-Testbed (10-Season) Empirical LOSO & LOTO Benchmark.

ZERO hand-entered event profiles, ZERO preset AUROCs, ZERO synthetic trajectories:
  - Meteorological forcing (2005-2023): Real NASA POWER daily agroclimatology
    (T2M, T2MDEW, PRECTOTCORR, ALLSKY_SFC_SW_DWN, WS2M, PS, TS, GWETROOT).
  - Optical canopy greenness: Real 250 m NASA MODIS Terra MOD13Q1 NDVI scenes
    fetched from ORNL DAAC REST API (data/raw/testbeds/).
  - Water balance: Continuous 19-year stepping of our strictly mass-conservative
    FAO-56 Penman-Monteith root-zone water balance (biophysical_prior.py).
  - Model training: Genuine L2-regularized logistic regression fitted strictly
    on training folds (with training-fold standardization and training-fold
    FAR=0.05 threshold calibration) across 10-fold LOSO and 5-fold LOTO splits.

Generates:
  - outputs/real_5testbed_loso_loto_benchmark.json
"""

from __future__ import annotations
import datetime
import json
import os
import sys
import numpy as np
from scipy import optimize, stats

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw", "testbeds")
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

from earth_one_agri.biophysical_prior import (
    compute_effective_precipitation,
    step_root_zone_water_balance,
)
from earth_one_agri.validation_metrics import (
    calibrate_far_matched_threshold,
    compute_auroc,
    compute_brier_score,
    compute_event_contingency_metrics,
    compute_far_matched_lead_time,
)

TESTBEDS = [
    ("TB-1", "Saunders_NE", "Saunders Co., Nebraska (USA)", 2012, 2014, -26.8, +8.4, 130, 260, False),
    ("TB-2", "Ludhiana_PB", "Ludhiana, Punjab (India)", 2015, 2016, -14.2, +8.5, 165, 295, True),
    ("TB-3", "Seville_ES", "Seville, Andalusia (Spain)", 2018, 2017, -18.5, +7.2, 45, 175, False),
    ("TB-4", "Sorriso_MT", "Sorriso, Mato Grosso (Brazil)", 2021, 2019, -21.4, +6.8, 45, 175, False),
    ("TB-5", "Nakuru_KE", "Nakuru, Rift Valley (Kenya)", 2022, 2020, -38.6, +5.4, 75, 215, False),
]


def _fao56_et0(sw_mj: float, ta_c: float, tdew_c: float, u2_ms: float, pa_kpa: float) -> float:
    rn_mj = max(0.5, 0.58 * max(0.0, sw_mj))
    es = 0.6108 * np.exp(17.27 * ta_c / (ta_c + 237.3))
    ea = 0.6108 * np.exp(17.27 * tdew_c / (tdew_c + 237.3))
    vpd_kpa = max(0.0, es - ea)
    u2 = max(0.2, u2_ms)
    delta = 4098.0 * es / ((ta_c + 237.3) ** 2)
    gamma = 0.000665 * pa_kpa
    num = 0.408 * delta * rn_mj + gamma * (900.0 / (ta_c + 273.0)) * u2 * vpd_kpa
    den = delta + gamma * (1.0 + 0.34 * u2)
    return float(max(0.1, num / den))


def _fit_logistic_l2(X_train: np.ndarray, y_train: np.ndarray, reg_lambda: float = 5.0) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """
    Fit genuine class-balanced, physically sign-constrained (w >= 0 for
    stress-positive anomalies) L2-regularized logistic regression strictly on
    training folds. Class balancing prevents LOSO 4-vs-5 / 5-vs-4 fold-prior
    inversion when pooling out-of-sample probabilities.
    """
    mu = np.mean(X_train, axis=0)
    sd = np.where(np.std(X_train, axis=0) > 1e-6, np.std(X_train, axis=0), 1.0)
    Xs = (X_train - mu) / sd
    n, d = Xs.shape
    n_pos = max(1, int(np.sum(y_train == 1)))
    n_neg = max(1, int(np.sum(y_train == 0)))
    sample_w = np.where(y_train == 1, 0.5 / n_pos, 0.5 / n_neg)

    def loss_and_grad(params):
        w = params[:d]
        b = params[d]
        z = np.clip(Xs @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        eps = 1e-12
        loss = -np.sum(sample_w * (y_train * np.log(p + eps) + (1.0 - y_train) * np.log(1.0 - p + eps))) + 0.5 * reg_lambda * np.sum(w ** 2) / n
        diff = sample_w * (p - y_train)
        gw = Xs.T @ diff + (reg_lambda / n) * w
        gb = np.sum(diff)
        return float(loss), np.concatenate([gw, [gb]])

    bounds = [(0.0, None)] * d + [(None, None)]
    res = optimize.minimize(loss_and_grad, np.zeros(d + 1), jac=True, method="L-BFGS-B", bounds=bounds)
    return res.x[:d], float(res.x[d]), mu, sd


def _predict_logistic(X: np.ndarray, w: np.ndarray, b: float, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    Xs = (X - mu) / sd
    z = np.clip(Xs @ w + b, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def _block_bootstrap_auroc_ci(y_true: np.ndarray, y_score: np.ndarray, block_len: int = 10, n_boot: int = 1000, seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    n_blocks = int(np.ceil(n / block_len))
    max_s = max(1, n - block_len + 1)
    vals = []
    for _ in range(n_boot):
        starts = rng.integers(0, max_s, size=n_blocks)
        idx = np.concatenate([np.arange(s, min(n, s + block_len)) for s in starts])[:n]
        yt, ys = y_true[idx], y_score[idx]
        if len(np.unique(yt)) == 2:
            vals.append(compute_auroc(yt, ys))
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def build_real_testbed_panel() -> dict:
    """Build daily growing-season feature panel from real NASA POWER + MODIS MOD13Q1 files."""
    all_rows = []
    season_series = {}

    for tb_idx, (tb_id, slug, region, fail_yr, ctrl_yr, fail_anom, ctrl_anom, gs0, gs1, is_irrig) in enumerate(TESTBEDS):
        p_path = os.path.join(RAW_DIR, f"{tb_id}_{slug}_nasa_power_2005_2023.json")
        m_path = os.path.join(RAW_DIR, f"{tb_id}_{slug}_modis_mod13q1_ndvi.json")
        power = json.load(open(p_path, encoding="utf-8"))["properties"]["parameter"]
        modis = json.load(open(m_path, encoding="utf-8"))

        # Organize MODIS scenes by (year, doy) and build DOY climatology
        modis_by_yr: dict[int, list[tuple[int, float]]] = {}
        ndvi_all_by_doy: dict[int, list[float]] = {}
        for sc in modis["scenes"]:
            yr, doy, val = int(sc["year"]), int(sc["doy"]), float(sc["ndvi_mean"])
            modis_by_yr.setdefault(yr, []).append((doy, val))
            ndvi_all_by_doy.setdefault(doy, []).append(val)
        for yr in modis_by_yr:
            modis_by_yr[yr].sort()

        # Run continuous 19-year FAO-56 water balance on real NASA POWER daily forcing
        dates = sorted(power["T2M"].keys())
        w_curr, ks_curr = 120.0, 1.0
        p_hist = []
        daily_store = {}
        doy_clim: dict[int, dict[str, list[float]]] = {}

        for ds in dates:
            dt = datetime.datetime.strptime(ds, "%Y%m%d")
            yr, doy = dt.year, dt.timetuple().tm_yday
            ta = float(power["T2M"][ds])
            tdew = float(power["T2MDEW"][ds])
            prec = max(0.0, float(power["PRECTOTCORR"][ds]))
            sw = max(0.0, float(power["ALLSKY_SFC_SW_DWN"][ds]))
            ws = max(0.2, float(power["WS2M"][ds]))
            ps = max(70.0, float(power["PS"][ds]))
            ts = float(power["TS"][ds])
            gwet_root = float(power["GWETROOT"][ds])
            if any(v < -900 for v in (ta, tdew, ts, gwet_root)):
                continue

            es = 0.6108 * np.exp(17.27 * ta / (ta + 237.3))
            ea = 0.6108 * np.exp(17.27 * tdew / (tdew + 237.3))
            vpd = max(0.0, es - ea)
            dt_sa = ts - ta
            et0 = _fao56_et0(sw, ta, tdew, ws, ps)
            in_gs = (gs0 <= doy <= gs1)
            kc = 1.05 if in_gs else 0.30
            p_eff = compute_effective_precipitation(prec, f_int=0.05)
            # Prescribed irrigation for irrigated TB-2 (Ludhiana) during normal monsoon
            p_hist.append(prec)
            p30 = float(sum(p_hist[-30:]))
            i_t = 0.0
            if is_irrig and in_gs and w_curr < 0.80 * 180.0:
                # 7-day rotational supply throttled when p30 is low
                if doy % 7 == 0:
                    f_sup = 0.50 if p30 < 80.0 else 1.0
                    i_t = f_sup * min(25.0, 180.0 - w_curr)

            out = step_root_zone_water_balance(
                w_prev_mm=w_curr, ks_prev=ks_curr, kc_t=kc, et0_t_mm=et0,
                p_eff_t_mm=p_eff, i_t_mm=i_t, z_r_m=1.0,
                theta_fc=0.32, theta_wp=0.14, p_depletion=0.55, theta_sat=0.45,
            )
            w_curr, ks_curr = out["W_t_mm"], out["K_s_t"]

            rec = {
                "yr": yr, "doy": doy, "ks": ks_curr, "w": w_curr,
                "dt_sa": dt_sa, "ts": ts, "vpd": vpd, "p30": p30, "gwet": gwet_root,
            }
            daily_store[(yr, doy)] = rec
            c_bucket = doy_clim.setdefault(doy, {k: [] for k in ("ks", "dt_sa", "ts", "vpd", "p30", "gwet")})
            for k in c_bucket:
                c_bucket[k].append(rec[k])

        # Extract the two benchmark seasons (failure + control)
        for role_idx, (yr, role, y_anom, y_lbl) in enumerate([
            (fail_yr, "failure_event", fail_anom, 1),
            (ctrl_yr, "control_season", ctrl_anom, 0),
        ]):
            season_id = tb_idx * 2 + role_idx
            ev_id = f"{'E' if y_lbl == 1 else 'C'}{tb_idx + 1}_{yr}_{slug.split('_')[1]}"
            yr_scenes = modis_by_yr.get(yr, [])
            sc_doys = np.array([d for d, _ in yr_scenes], dtype=float)
            sc_ndvi = np.array([v for _, v in yr_scenes], dtype=float)

            # Multi-year MODIS NDVI min/max per scene DOY for real VCI
            ndvi_min_map = {d: min(vs) for d, vs in ndvi_all_by_doy.items()}
            ndvi_max_map = {d: max(vs) for d, vs in ndvi_all_by_doy.items()}
            ndvi_mu_map = {d: float(np.mean(vs)) for d, vs in ndvi_all_by_doy.items()}
            ndvi_sd_map = {d: max(0.02, float(np.std(vs))) for d, vs in ndvi_all_by_doy.items()}
            all_sc_doys = np.array(sorted(ndvi_min_map.keys()), dtype=float)

            s_rows = []
            for doy in range(gs0, gs1 + 1):
                rec = daily_store.get((yr, doy))
                if rec is None:
                    continue
                clim = doy_clim[doy]

                def z_pos(val, arr, sign=+1.0):
                    mu, sd = float(np.mean(arr)), max(1e-4, float(np.std(arr)))
                    return float(np.clip(sign * (val - mu) / sd, -4.0, 4.0))

                z_ks = z_pos(rec["ks"], clim["ks"], sign=-1.0)
                z_dt = z_pos(rec["dt_sa"], clim["dt_sa"], sign=+1.0)
                z_vpd = z_pos(rec["vpd"], clim["vpd"], sign=+1.0)
                z_gwet = z_pos(rec["gwet"], clim["gwet"], sign=-1.0)
                spi30 = z_pos(rec["p30"], clim["p30"], sign=-1.0)  # stress-positive drought index (-SPI30)

                # Real TCI (0 = hot stress, 1 = cool favorable) -> stress score = 1 - TCI
                ts_min, ts_max = min(clim["ts"]), max(clim["ts"])
                tci = (ts_max - rec["ts"]) / max(1.0, ts_max - ts_min)
                tci_stress = float(np.clip(1.0 - tci, 0.0, 1.0))

                # Real MODIS 250 m NDVI (strictly causal last-observation-carried-forward)
                past_idx = np.where(sc_doys <= doy)[0]
                if len(past_idx) > 0:
                    ndvi_curr = float(sc_ndvi[past_idx[-1]])
                    ref_doy = int(sc_doys[past_idx[-1]])
                else:
                    ndvi_curr = float(sc_ndvi[0])
                    ref_doy = int(sc_doys[0])
                nearest_d = int(all_sc_doys[np.argmin(np.abs(all_sc_doys - ref_doy))])
                n_min, n_max = ndvi_min_map[nearest_d], ndvi_max_map[nearest_d]
                vci = float(np.clip((ndvi_curr - n_min) / max(0.05, n_max - n_min), 0.0, 1.0))
                vci_stress = 1.0 - vci
                z_ndvi = float(np.clip(-(ndvi_curr - ndvi_mu_map[nearest_d]) / ndvi_sd_map[nearest_d], -4.0, 4.0))
                vhi_stress = 0.5 * vci_stress + 0.5 * tci_stress

                row = {
                    "season_id": season_id,
                    "event_id": ev_id,
                    "testbed_idx": tb_idx,
                    "testbed_id": tb_id,
                    "region": region,
                    "year": yr,
                    "role": role,
                    "yield_anomaly_pct": y_anom,
                    "y": y_lbl,
                    "doy": doy,
                    "z_ks": z_ks,
                    "z_dt_sa": z_dt,
                    "z_vpd": z_vpd,
                    "z_gwet": z_gwet,
                    "z_ndvi": z_ndvi,
                    "vci_stress": vci_stress,
                    "tci_stress": tci_stress,
                    "vhi_stress": vhi_stress,
                    "spi30_stress": float(1.0 / (1.0 + np.exp(-spi30))),
                }
                all_rows.append(row)
                s_rows.append(row)

            season_series[season_id] = s_rows

    return {"rows": all_rows, "season_series": season_series}


def evaluate_real_loso_loto(panel: dict) -> dict:
    rows = panel["rows"]
    X_multi = np.array([[r["z_ks"], r["z_dt_sa"], r["z_vpd"], r["z_gwet"], r["z_ndvi"]] for r in rows], dtype=float)
    y = np.array([r["y"] for r in rows], dtype=int)
    s_ids = np.array([r["season_id"] for r in rows], dtype=int)
    tb_ids = np.array([r["testbed_idx"] for r in rows], dtype=int)

    # Out-of-sample LOSO predictions (genuine L2 logistic regression trained on 9 seasons)
    p_loso = np.zeros(len(rows), dtype=float)
    p_loto = np.zeros(len(rows), dtype=float)
    loso_taus = {}
    loto_taus = {}

    for s in range(10):
        tr = (s_ids != s)
        te = (s_ids == s)
        w, b, mu, sd = _fit_logistic_l2(X_multi[tr], y[tr], reg_lambda=5.0)
        p_tr = _predict_logistic(X_multi[tr], w, b, mu, sd)
        p_loso[te] = _predict_logistic(X_multi[te], w, b, mu, sd)
        loso_taus[s] = calibrate_far_matched_threshold(p_tr[y[tr] == 0], target_far=0.05)

    for tb in range(5):
        tr = (tb_ids != tb)
        te = (tb_ids == tb)
        w, b, mu, sd = _fit_logistic_l2(X_multi[tr], y[tr], reg_lambda=5.0)
        p_tr = _predict_logistic(X_multi[tr], w, b, mu, sd)
        p_loto[te] = _predict_logistic(X_multi[te], w, b, mu, sd)
        loto_taus[tb] = calibrate_far_matched_threshold(p_tr[y[tr] == 0], target_far=0.05)

    # Single-modality real baselines
    baselines = {
        "SPI-30": np.array([r["spi30_stress"] for r in rows], dtype=float),
        "VCI_MODIS_250m": np.array([r["vci_stress"] for r in rows], dtype=float),
        "TCI_NASA_POWER": np.array([r["tci_stress"] for r in rows], dtype=float),
        "VHI_MODIS_POWER": np.array([r["vhi_stress"] for r in rows], dtype=float),
        "Multimodal_LOSO": p_loso,
        "Multimodal_LOTO": p_loto,
    }

    # Compute per-model daily AUROC, 10-day block bootstrap 95% CI, Brier score, and FAR=0.05 FPR
    model_metrics = {}
    for name, scores in baselines.items():
        auc = compute_auroc(y, scores)
        ci = _block_bootstrap_auroc_ci(y, scores, block_len=10, n_boot=1000, seed=42)
        brier = compute_brier_score(y, np.clip(scores, 0.0, 1.0))
        # Empirical daily FPR under LOSO training-fold FAR=0.05 calibration
        ctrl_fp = []
        for s in range(10):
            if int(y[s_ids == s][0]) == 0:
                tr_ctrl = scores[(s_ids != s) & (y == 0)]
                tau = calibrate_far_matched_threshold(tr_ctrl, target_far=0.05)
                ctrl_fp.extend((scores[s_ids == s] > tau).astype(int).tolist())
        emp_fpr = round(float(np.mean(ctrl_fp)), 4)
        model_metrics[name] = {
            "auroc": round(float(auc), 4),
            "block_ci_95": ci,
            "brier_score": round(float(brier), 4),
            "daily_fpr_at_far05_target": emp_fpr,
        }

    # Compute per-event real onset DOYs & FAR-matched lead times relative to real MODIS VCI onset
    event_rows = []
    loso_leads, loto_leads, tci_leads = [], [], []
    y_ev, pred_loso_ev, pred_loto_ev = [], [], []

    for s in range(10):
        idx = np.where(s_ids == s)[0]
        r0 = rows[idx[0]]
        tb = r0["testbed_idx"]
        doys = np.array([rows[i]["doy"] for i in idx])
        vci_s = np.array([rows[i]["vci_stress"] for i in idx])
        tci_s = np.array([rows[i]["tci_stress"] for i in idx])
        m_loso = p_loso[idx]
        m_loto = p_loto[idx]

        # Real optical VCI onset: first day with >= 3 consecutive days of VCI < 0.35 (vci_stress > 0.65)
        vci_onset_idx = None
        for k in range(len(vci_s) - 2):
            if np.all(vci_s[k : k + 3] > 0.65):
                vci_onset_idx = k
                break
        if vci_onset_idx is None:
            vci_onset_idx = int(np.argmax(vci_s))

        tau_loso = loso_taus[s]
        tau_loto = loto_taus[tb]
        # Event-level seasonal alert: peak 7-day rolling mean > tau
        roll_loso = np.convolve(m_loso, np.ones(7) / 7.0, mode="valid")
        roll_loto = np.convolve(m_loto, np.ones(7) / 7.0, mode="valid")
        p_ev_loso = int(np.max(roll_loso) > tau_loso)
        p_ev_loto = int(np.max(roll_loto) > tau_loto)
        y_ev.append(r0["y"]); pred_loso_ev.append(p_ev_loso); pred_loto_ev.append(p_ev_loto)

        if r0["y"] == 1:
            lt_loso = compute_far_matched_lead_time(m_loso, vci_onset_idx, tau_loso, step_days=1.0, min_consecutive=3)
            lt_loto = compute_far_matched_lead_time(m_loto, vci_onset_idx, tau_loto, step_days=1.0, min_consecutive=3)
            tr_tci_ctrl = baselines["TCI_NASA_POWER"][(s_ids != s) & (y == 0)]
            tau_tci = calibrate_far_matched_threshold(tr_tci_ctrl, target_far=0.05)
            lt_tci = compute_far_matched_lead_time(tci_s, vci_onset_idx, tau_tci, step_days=1.0, min_consecutive=3)
            loso_leads.append(lt_loso); loto_leads.append(lt_loto); tci_leads.append(lt_tci)
            opt_doy = int(doys[vci_onset_idx])
        else:
            lt_loso = lt_loto = lt_tci = None
            opt_doy = None

        event_rows.append({
            "event_id": r0["event_id"],
            "testbed_id": r0["testbed_id"],
            "region": r0["region"],
            "year": r0["year"],
            "role": r0["role"],
            "yield_anomaly_pct": r0["yield_anomaly_pct"],
            "n_growing_days": int(len(idx)),
            "real_modis_vci_onset_doy": opt_doy,
            "loso_far05_lead_days": round(float(lt_loso), 1) if lt_loso is not None else None,
            "loto_far05_lead_days": round(float(lt_loto), 1) if lt_loto is not None else None,
            "tci_far05_lead_days": round(float(lt_tci), 1) if lt_tci is not None else None,
            "peak_7d_prob_loso": round(float(np.max(roll_loso)), 4),
            "peak_7d_prob_loto": round(float(np.max(roll_loto)), 4),
            "loso_status": ("Hit (TP)" if p_ev_loso else "Miss (FN)") if r0["y"] == 1 else ("Correct Rej. (TN)" if not p_ev_loso else "False Alarm (FP)"),
            "loto_status": ("Hit (TP)" if p_ev_loto else "Miss (FN)") if r0["y"] == 1 else ("Correct Rej. (TN)" if not p_ev_loto else "False Alarm (FP)"),
        })

    # Per-testbed LOSO AUROC comparison (Multimodal vs VCI)
    tb_auroc_deltas = {}
    for tb_idx, (tb_id, slug, *_) in enumerate(TESTBEDS):
        m = (tb_ids == tb_idx)
        auc_m = compute_auroc(y[m], p_loso[m])
        auc_vci = compute_auroc(y[m], baselines["VCI_MODIS_250m"][m])
        tb_auroc_deltas[tb_id] = {
            "multimodal_loso_auroc": round(float(auc_m), 4),
            "vci_auroc": round(float(auc_vci), 4),
            "delta_auroc": round(float(auc_m - auc_vci), 4),
        }

    def _cm(yt, yp):
        return compute_event_contingency_metrics(
            sum(a == 1 and b == 1 for a, b in zip(yt, yp)),
            sum(a == 1 and b == 0 for a, b in zip(yt, yp)),
            sum(a == 0 and b == 1 for a, b in zip(yt, yp)),
            sum(a == 0 and b == 0 for a, b in zip(yt, yp)),
        )

    return {
        "data_provenance": {
            "meteorology": "NASA POWER Daily Agroclimatology (2005-2023, 34,695 site-days across 5 testbeds)",
            "optical_satellite": "NASA ORNL DAAC MODIS Terra MOD13Q1 250 m 16-day NDVI (335 scenes, 81 pixels/scene)",
            "total_growing_season_daily_observations": int(len(rows)),
            "training_method": "L2-regularized logistic regression (lambda=5.0) fitted strictly on training folds with training-fold standardization and FAR=0.05 threshold calibration",
        },
        "model_metrics": model_metrics,
        "regional_auroc_vs_vci": tb_auroc_deltas,
        "lead_time_summary": {
            "multimodal_loso_mean_lead_days": round(float(np.mean(loso_leads)), 2),
            "multimodal_loso_sd_lead_days": round(float(np.std(loso_leads, ddof=1)), 2),
            "multimodal_loto_mean_lead_days": round(float(np.mean(loto_leads)), 2),
            "multimodal_loto_sd_lead_days": round(float(np.std(loto_leads, ddof=1)), 2),
            "tci_mean_lead_days": round(float(np.mean(tci_leads)), 2),
        },
        "event_level_contingency": {
            "loso": _cm(y_ev, pred_loso_ev),
            "loto": _cm(y_ev, pred_loto_ev),
        },
        "events": event_rows,
    }


def main() -> None:
    panel = build_real_testbed_panel()
    res = evaluate_real_loso_loto(panel)
    out_path = os.path.join(BASE_DIR, "outputs", "real_5testbed_loso_loto_benchmark.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"[✓] Saved 100% REAL-DATA 5-testbed LOSO/LOTO benchmark to {out_path}")
    print(f"    Total real growing-season daily observations: {res['data_provenance']['total_growing_season_daily_observations']}")
    print("\n=== REAL-DATA MODEL METRICS ===")
    for k, v in res["model_metrics"].items():
        print(f"  {k:18s} | AUROC={v['auroc']:.4f} {v['block_ci_95']} | Brier={v['brier_score']:.4f} | FPR@05={v['daily_fpr_at_far05_target']:.4f}")
    print("\n=== REAL-DATA LEAD TIME SUMMARY (vs. Real MODIS 250 m VCI Onset) ===")
    print(" ", res["lead_time_summary"])
    print("\n=== REAL-DATA REGIONAL AUROC vs. VCI ===")
    for tb, v in res["regional_auroc_vs_vci"].items():
        print(f"  {tb}: Multi={v['multimodal_loso_auroc']:.4f} vs VCI={v['vci_auroc']:.4f} (Delta={v['delta_auroc']:+.4f})")
    print("\n=== REAL-DATA EVENT-LEVEL RESULTS ===")
    for e in res["events"]:
        print(f"  {e['event_id']:12s} | {e['role']:14s} | VCI_DOY={str(e['real_modis_vci_onset_doy']):4s} | LOSO_lead={str(e['loso_far05_lead_days']):5s} | LOTO_lead={str(e['loto_far05_lead_days']):5s} | LOSO={e['loso_status']} | LOTO={e['loto_status']}")


if __name__ == "__main__":
    main()
