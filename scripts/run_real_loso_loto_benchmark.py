"""
100% Real-Data 5-Testbed (10-Season) Empirical LOSO & LOTO Benchmark (v2.1.8).

Methodological safeguards:
  1. Outer-fold-isolated retrospective climatologies: in every outer LOSO fold
     (and inner cross-fitting fold), the held-out year is excluded from both
     NASA POWER and MODIS reference distributions used to standardize BOTH
     training and held-out seasons.
  2. Event-level classification and lead-time calculation use the IDENTICAL
     3-consecutive-day sustained exceedance rule on 7-day trailing rolling-mean
     probabilities.
  3. Event-level threshold uses inner leave-one-control-out cross-fitting on
     training-fold control seasons (cross-fitted maximum training-control threshold;
     with 4-5 control seasons, a 5% event-level FAR cannot be precisely estimated).
     seasons exist, a 5% event-level FAR is not claimed).
  3. Missed events are recorded explicitly as None (Miss / FN), NEVER as 0.0 d;
     mean lead time is computed strictly over detected (Hit) events with n_detected
     reported alongside.
  4. LOTO geographic evaluation is explicitly documented as conditional on local,
     unlabeled historical climatology (held-out evaluated year strictly excluded).
  5. Saves fitted LOSO logistic regression weights (mean +/- SD across 10 folds)
     so Supplementary Figure S4 plots genuine empirical feature weights (zero
     hard-coded Sobol arrays).

Generates:
  - outputs/real_5testbed_loso_loto_benchmark.json
"""

from __future__ import annotations
import datetime
import json
import os
import sys
import numpy as np
from scipy import optimize

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw", "testbeds")
REGISTRY_PATH = os.path.join(BASE_DIR, "configs", "testbed_season_registry.json")
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

from earth_one_agri.biophysical_prior import (
    compute_effective_precipitation,
    step_root_zone_water_balance,
)
from earth_one_agri.validation_metrics import (
    compute_auroc,
    compute_brier_score,
    compute_event_contingency_metrics,
)

FEATURE_NAMES = ["z_Ks (Water Balance)", "z_dT_sa (Thermal)", "z_VPD (Atm. Demand)", "z_GWET (MERRA-2)", "z_NDVI (MODIS 9x9)"]

WATER_BALANCE_CONSTANTS = {
    "W_init_mm": 120.0,
    "Z_r_m": 1.0,
    "theta_fc": 0.32,
    "theta_wp": 0.14,
    "theta_sat": 0.45,
    "p_depletion": 0.55,
    "K_c_growing_season": 1.05,
    "K_c_off_season": 0.30,
    "R_n_approximation": "R_n = 0.58 * ALLSKY_SFC_SW_DWN (shortwave proxy, MJ m-2 d-1)",
    "punjab_irrigation_rule": "Prescribed 7-day rotational refill (I_max=25 mm; f_sup=0.50 when 30-day rainfall < 80 mm, else 1.00); not metered delivery.",
}


def _fao56_et0_sw_proxy(sw_mj: float, ta_c: float, tdew_c: float, u2_ms: float, pa_kpa: float) -> float:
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


def _testbed_cluster_bootstrap_auroc_ci(y_true: np.ndarray, y_score: np.ndarray, tb_ids: np.ndarray, n_boot: int = 1000, seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    unique_tbs = np.unique(tb_ids)
    vals = []
    for _ in range(n_boot):
        drawn = rng.choice(unique_tbs, size=len(unique_tbs), replace=True)
        idx = np.concatenate([np.where(tb_ids == tb)[0] for tb in drawn])
        yt, ys = y_true[idx], y_score[idx]
        if len(np.unique(yt)) == 2:
            vals.append(compute_auroc(yt, ys))
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def _rolling_mean(x: np.ndarray, window: int = 7) -> np.ndarray:
    out = np.zeros_like(x, dtype=float)
    for i in range(len(x)):
        s = max(0, i - window + 1)
        out[i] = float(np.mean(x[s : i + 1]))
    return out


def _max_sustained_score(series: np.ndarray, min_consecutive: int = 3) -> float:
    """Maximum threshold tau for which `series` exceeds tau for >= min_consecutive consecutive days."""
    if len(series) < min_consecutive:
        return float(np.min(series))
    return float(max(np.min(series[i : i + min_consecutive]) for i in range(len(series) - min_consecutive + 1)))


def _first_sustained_exceedance(series: np.ndarray, threshold: float, min_consecutive: int = 3) -> int | None:
    """Return index of first day starting >= min_consecutive consecutive days strictly > threshold, or None (Miss)."""
    for i in range(len(series) - min_consecutive + 1):
        if np.all(series[i : i + min_consecutive] > threshold):
            return i
    return None


def build_real_testbed_panel() -> dict:
    with open(REGISTRY_PATH, encoding="utf-8") as f:
        registry = json.load(f)
    all_rows = []
    season_series = {}
    modis_ref_years_info = {}
    tb_clims = {}

    for tb_idx, tb in enumerate(registry["testbeds"]):
        tb_id, slug, region = tb["testbed_id"], tb["slug"], tb["region"]
        gs0, gs1 = int(tb["gs_start_doy"]), int(tb["gs_end_doy"])
        is_irrig = bool(tb["is_irrigated"])

        p_path = os.path.join(RAW_DIR, f"{tb_id}_{slug}_nasa_power_2005_2023.json")
        m_path = os.path.join(RAW_DIR, f"{tb_id}_{slug}_modis_mod13q1_ndvi.json")
        with open(p_path, encoding="utf-8") as f:
            power = json.load(f)["properties"]["parameter"]
        with open(m_path, encoding="utf-8") as f:
            modis = json.load(f)
        modis_ref_years_info[tb_id] = modis["years_fetched"]

        modis_by_yr: dict[int, list[tuple[int, float]]] = {}
        for sc in modis["scenes"]:
            modis_by_yr.setdefault(int(sc["year"]), []).append((int(sc["doy"]), float(sc["ndvi_mean"])))
        for yr in modis_by_yr:
            modis_by_yr[yr].sort()

        dates = sorted(power["T2M"].keys())
        w_curr, ks_curr = WATER_BALANCE_CONSTANTS["W_init_mm"], 1.0
        p_hist = []
        daily_store = {}
        doy_clim: dict[int, dict[str, list[tuple[int, float]]]] = {}

        for ds in dates:
            dt = datetime.datetime.strptime(ds, "%Y%m%d")
            yr, doy = dt.year, dt.timetuple().tm_yday
            ta, tdew = float(power["T2M"][ds]), float(power["T2MDEW"][ds])
            prec = max(0.0, float(power["PRECTOTCORR"][ds]))
            sw = max(0.0, float(power["ALLSKY_SFC_SW_DWN"][ds]))
            ws = max(0.2, float(power["WS2M"][ds]))
            ps = max(70.0, float(power["PS"][ds]))
            ts, gwet_root = float(power["TS"][ds]), float(power["GWETROOT"][ds])
            if any(v < -900 for v in (ta, tdew, ts, gwet_root)):
                continue

            es = 0.6108 * np.exp(17.27 * ta / (ta + 237.3))
            ea = 0.6108 * np.exp(17.27 * tdew / (tdew + 237.3))
            vpd = max(0.0, es - ea)
            dt_sa = ts - ta
            et0 = _fao56_et0_sw_proxy(sw, ta, tdew, ws, ps)
            in_gs = (gs0 <= doy <= gs1)
            kc = WATER_BALANCE_CONSTANTS["K_c_growing_season"] if in_gs else WATER_BALANCE_CONSTANTS["K_c_off_season"]
            p_eff = compute_effective_precipitation(prec, f_int=0.05)
            p_hist.append(prec)
            p30 = float(sum(p_hist[-30:]))
            i_t = 0.0
            if is_irrig and in_gs and w_curr < 0.80 * 180.0 and (doy % 7 == 0):
                f_sup = 0.50 if p30 < 80.0 else 1.0
                i_t = f_sup * min(25.0, 180.0 - w_curr)

            out = step_root_zone_water_balance(
                w_prev_mm=w_curr, ks_prev=ks_curr, kc_t=kc, et0_t_mm=et0,
                p_eff_t_mm=p_eff, i_t_mm=i_t, z_r_m=WATER_BALANCE_CONSTANTS["Z_r_m"],
                theta_fc=WATER_BALANCE_CONSTANTS["theta_fc"],
                theta_wp=WATER_BALANCE_CONSTANTS["theta_wp"],
                p_depletion=WATER_BALANCE_CONSTANTS["p_depletion"],
                theta_sat=WATER_BALANCE_CONSTANTS["theta_sat"],
            )
            w_curr, ks_curr = out["W_t_mm"], out["K_s_t"]

            rec = {"yr": yr, "doy": doy, "ks": ks_curr, "w": w_curr, "dt_sa": dt_sa, "ts": ts, "vpd": vpd, "p30": p30, "gwet": gwet_root}
            daily_store[(yr, doy)] = rec
            c_bucket = doy_clim.setdefault(doy, {k: [] for k in ("ks", "dt_sa", "ts", "vpd", "p30", "gwet")})
            for k in c_bucket:
                c_bucket[k].append((yr, rec[k]))

        tb_clims[tb_idx] = {"doy_clim": doy_clim, "modis_by_yr": modis_by_yr}

        for role_idx, (yr, role, y_anom, y_lbl) in enumerate([
            (int(tb["failure_season"]["year"]), "failure_event", float(tb["failure_season"]["yield_anomaly_pct"]), 1),
            (int(tb["control_season"]["year"]), "control_season", float(tb["control_season"]["yield_anomaly_pct"]), 0),
        ]):
            season_id = tb_idx * 2 + role_idx
            ev_id = f"{'E' if y_lbl == 1 else 'C'}{tb_idx + 1}_{yr}_{slug.split('_')[1]}"
            yr_scenes = modis_by_yr.get(yr, [])
            sc_doys = np.array([d for d, _ in yr_scenes], dtype=float)
            sc_ndvi = np.array([v for _, v in yr_scenes], dtype=float)

            ndvi_ref_by_doy: dict[int, list[float]] = {}
            for ref_yr, ref_list in modis_by_yr.items():
                if ref_yr == yr:
                    continue
                for d_sc, v_sc in ref_list:
                    ndvi_ref_by_doy.setdefault(d_sc, []).append(v_sc)
            all_ref_doys = np.array(sorted(ndvi_ref_by_doy.keys()), dtype=float)

            s_rows = []
            for doy in range(gs0, gs1 + 1):
                rec = daily_store.get((yr, doy))
                if rec is None:
                    continue
                clim = doy_clim[doy]

                def z_pos_excl(val, pairs, sign=+1.0):
                    arr = [v for y_c, v in pairs if y_c != yr]
                    mu, sd = float(np.mean(arr)), max(1e-4, float(np.std(arr)))
                    return float(np.clip(sign * (val - mu) / sd, -4.0, 4.0))

                z_ks = z_pos_excl(rec["ks"], clim["ks"], sign=-1.0)
                z_dt = z_pos_excl(rec["dt_sa"], clim["dt_sa"], sign=+1.0)
                z_vpd = z_pos_excl(rec["vpd"], clim["vpd"], sign=+1.0)
                z_gwet = z_pos_excl(rec["gwet"], clim["gwet"], sign=-1.0)
                p30_z = z_pos_excl(rec["p30"], clim["p30"], sign=-1.0)

                ts_ref = [v for y_c, v in clim["ts"] if y_c != yr]
                tci = (max(ts_ref) - rec["ts"]) / max(1.0, max(ts_ref) - min(ts_ref))
                tci_stress = float(np.clip(1.0 - tci, 0.0, 1.0))

                past_idx = np.where(sc_doys <= doy)[0]
                ndvi_curr = float(sc_ndvi[past_idx[-1]]) if len(past_idx) > 0 else float(sc_ndvi[0])
                ref_doy = int(sc_doys[past_idx[-1]]) if len(past_idx) > 0 else int(sc_doys[0])
                nearest_d = int(all_ref_doys[np.argmin(np.abs(all_ref_doys - ref_doy))])
                ref_vals = ndvi_ref_by_doy[nearest_d]
                n_min, n_max = min(ref_vals), max(ref_vals)
                n_mu, n_sd = float(np.mean(ref_vals)), max(0.02, float(np.std(ref_vals)))
                vci = float(np.clip((ndvi_curr - n_min) / max(0.05, n_max - n_min), 0.0, 1.0))
                vci_stress = 1.0 - vci
                z_ndvi = float(np.clip(-(ndvi_curr - n_mu) / n_sd, -4.0, 4.0))
                vhi_stress = 0.5 * vci_stress + 0.5 * tci_stress

                row = {
                    "season_id": season_id, "event_id": ev_id, "testbed_idx": tb_idx,
                    "testbed_id": tb_id, "region": region, "year": yr, "role": role,
                    "yield_anomaly_pct": y_anom, "y": y_lbl, "doy": doy,
                    "ks_raw": rec["ks"], "dt_sa_raw": rec["dt_sa"], "vpd_raw": rec["vpd"],
                    "gwet_raw": rec["gwet"], "ndvi_curr": ndvi_curr, "ref_doy": ref_doy,
                    "z_ks": z_ks, "z_dt_sa": z_dt, "z_vpd": z_vpd, "z_gwet": z_gwet, "z_ndvi": z_ndvi,
                    "vci_stress": vci_stress, "tci_stress": tci_stress, "vhi_stress": vhi_stress,
                    "p30_anom_stress": float(1.0 / (1.0 + np.exp(-p30_z))),
                }
                all_rows.append(row)
                s_rows.append(row)
            season_series[season_id] = s_rows

    return {
        "rows": all_rows,
        "season_series": season_series,
        "modis_ref_years": modis_ref_years_info,
        "tb_clims": tb_clims,
    }


def _build_fold_feature_matrix(panel: dict, excluded_years_by_tb: dict[int, set[int]]) -> np.ndarray:
    """
    Construct the 5-feature matrix using strictly fold-isolated NASA POWER and MODIS
    climatologies: for every testbed present in excluded_years_by_tb, all held-out
    outer/inner fold years are excluded from the reference distribution used to
    standardize BOTH training and held-out seasons (zero outer-fold covariate leakage).
    """
    rows = panel["rows"]
    tb_clims = panel["tb_clims"]

    modis_ref_cache: dict[int, tuple[np.ndarray, dict[int, list[float]]]] = {}
    for tb_idx, cinfo in tb_clims.items():
        excl = excluded_years_by_tb.get(tb_idx, set())
        ref_by_doy: dict[int, list[float]] = {}
        for ref_yr, ref_list in cinfo["modis_by_yr"].items():
            if ref_yr in excl:
                continue
            for d_sc, v_sc in ref_list:
                ref_by_doy.setdefault(d_sc, []).append(v_sc)
        modis_ref_cache[tb_idx] = (np.array(sorted(ref_by_doy.keys()), dtype=float), ref_by_doy)

    X = np.zeros((len(rows), 5), dtype=float)
    for i, r in enumerate(rows):
        tb_idx = r["testbed_idx"]
        excl = excluded_years_by_tb.get(tb_idx, set())
        if not excl:
            X[i] = [r["z_ks"], r["z_dt_sa"], r["z_vpd"], r["z_gwet"], r["z_ndvi"]]
            continue

        clim = tb_clims[tb_idx]["doy_clim"][r["doy"]]
        row_excl = excl | {r["year"]}

        def z_fold(val: float, pairs: list[tuple[int, float]], sign: float) -> float:
            arr = [v for y_c, v in pairs if y_c not in row_excl]
            mu, sd = float(np.mean(arr)), max(1e-4, float(np.std(arr)))
            return float(np.clip(sign * (val - mu) / sd, -4.0, 4.0))

        z_ks = z_fold(r["ks_raw"], clim["ks"], -1.0)
        z_dt = z_fold(r["dt_sa_raw"], clim["dt_sa"], +1.0)
        z_vpd = z_fold(r["vpd_raw"], clim["vpd"], +1.0)
        z_gwet = z_fold(r["gwet_raw"], clim["gwet"], -1.0)

        all_ref_doys, ref_by_doy = modis_ref_cache[tb_idx]
        nearest_d = int(all_ref_doys[np.argmin(np.abs(all_ref_doys - r["ref_doy"]))])
        ref_vals = ref_by_doy[nearest_d]
        n_mu, n_sd = float(np.mean(ref_vals)), max(0.02, float(np.std(ref_vals)))
        z_ndvi = float(np.clip(-(r["ndvi_curr"] - n_mu) / n_sd, -4.0, 4.0))
        X[i] = [z_ks, z_dt, z_vpd, z_gwet, z_ndvi]
    return X


def evaluate_real_loso_loto(panel: dict) -> dict:
    rows = panel["rows"]
    X_multi = np.array([[r["z_ks"], r["z_dt_sa"], r["z_vpd"], r["z_gwet"], r["z_ndvi"]] for r in rows], dtype=float)
    y = np.array([r["y"] for r in rows], dtype=int)
    s_ids = np.array([r["season_id"] for r in rows], dtype=int)
    tb_ids = np.array([r["testbed_idx"] for r in rows], dtype=int)

    p_loso = np.zeros(len(rows), dtype=float)
    p_loto = np.zeros(len(rows), dtype=float)
    loso_event_taus = {}
    loto_event_taus = {}
    loso_weights = []

    season_meta = {
        s: (int(rows[np.where(s_ids == s)[0][0]]["testbed_idx"]), int(rows[np.where(s_ids == s)[0][0]]["year"]))
        for s in range(10)
    }

    for s in range(10):
        tr, te = (s_ids != s), (s_ids == s)
        tb_hold, yr_hold = season_meta[s]
        # Strictly fold-isolated climatology: held-out year excluded from BOTH training and test features
        X_fold = _build_fold_feature_matrix(panel, {tb_hold: {yr_hold}})
        w, b, mu, sd = _fit_logistic_l2(X_fold[tr], y[tr], reg_lambda=5.0)
        loso_weights.append(w.tolist())
        p_loso[te] = _predict_logistic(X_fold[te], w, b, mu, sd)
        # Cross-fitted maximum training-control threshold: inner leave-one-control-out predictions
        ctrl_season_peaks = []
        for s_tr in range(10):
            if s_tr != s and int(y[s_ids == s_tr][0]) == 0:
                tb_in, yr_in = season_meta[s_tr]
                excl_in: dict[int, set[int]] = {tb_hold: {yr_hold}}
                excl_in.setdefault(tb_in, set()).add(yr_in)
                X_inner = _build_fold_feature_matrix(panel, excl_in)
                inner_tr = tr & (s_ids != s_tr)
                inner_te = (s_ids == s_tr)
                wi, bi, mui, sdi = _fit_logistic_l2(X_inner[inner_tr], y[inner_tr], reg_lambda=5.0)
                p_inner = _predict_logistic(X_inner[inner_te], wi, bi, mui, sdi)
                ctrl_season_peaks.append(_max_sustained_score(_rolling_mean(p_inner, 7), min_consecutive=3))
        loso_event_taus[s] = float(max(ctrl_season_peaks))

    for tb in range(5):
        tr, te = (tb_ids != tb), (tb_ids == tb)
        # LOTO: held-out testbed uses retrospective local unlabeled historical climatology (own year excluded)
        w, b, mu, sd = _fit_logistic_l2(X_multi[tr], y[tr], reg_lambda=5.0)
        p_loto[te] = _predict_logistic(X_multi[te], w, b, mu, sd)
        # Cross-fitted maximum training-control threshold: inner leave-one-control-out predictions
        ctrl_season_peaks = []
        for s_tr in range(10):
            if int(tb_ids[s_ids == s_tr][0]) != tb and int(y[s_ids == s_tr][0]) == 0:
                tb_in, yr_in = season_meta[s_tr]
                X_inner = _build_fold_feature_matrix(panel, {tb_in: {yr_in}})
                inner_tr = tr & (s_ids != s_tr)
                inner_te = (s_ids == s_tr)
                wi, bi, mui, sdi = _fit_logistic_l2(X_inner[inner_tr], y[inner_tr], reg_lambda=5.0)
                p_inner = _predict_logistic(X_inner[inner_te], wi, bi, mui, sdi)
                ctrl_season_peaks.append(_max_sustained_score(_rolling_mean(p_inner, 7), min_consecutive=3))
        loto_event_taus[tb] = float(max(ctrl_season_peaks))

    w_arr = np.array(loso_weights)
    fitted_weight_summary = {
        FEATURE_NAMES[j]: {
            "mean_weight": round(float(np.mean(w_arr[:, j])), 4),
            "sd_weight": round(float(np.std(w_arr[:, j], ddof=1)), 4),
        }
        for j in range(len(FEATURE_NAMES))
    }

    baselines = {
        "P30_Anom": np.array([r["p30_anom_stress"] for r in rows], dtype=float),
        "VCI_MODIS_9x9": np.array([r["vci_stress"] for r in rows], dtype=float),
        "TCI_NASA_POWER": np.array([r["tci_stress"] for r in rows], dtype=float),
        "VHI_MODIS_POWER": np.array([r["vhi_stress"] for r in rows], dtype=float),
        "Multimodal_LOSO": p_loso,
        "Multimodal_LOTO": p_loto,
    }

    model_metrics = {}
    for name, scores in baselines.items():
        auc = compute_auroc(y, scores)
        ci = _testbed_cluster_bootstrap_auroc_ci(y, scores, tb_ids, n_boot=1000, seed=42)
        brier = compute_brier_score(y, np.clip(scores, 0.0, 1.0))
        s_y, s_sc = [], []
        for s in range(10):
            idx = np.where(s_ids == s)[0]
            s_y.append(int(y[idx[0]]))
            s_sc.append(_max_sustained_score(_rolling_mean(scores[idx], 7), min_consecutive=3))
        season_auc = compute_auroc(np.array(s_y), np.array(s_sc))
        model_metrics[name] = {
            "daily_auroc": round(float(auc), 4),
            "testbed_cluster_ci_95": ci,
            "season_level_10group_auroc": round(float(season_auc), 4),
            "brier_score": round(float(brier), 4),
        }

    # Identical 3-consecutive-day sustained exceedance rule on 7-day rolling mean for BOTH classification & lead time
    event_rows = []
    loso_detected_leads, loto_detected_leads = [], []
    y_ev, pred_loso_ev, pred_loto_ev = [], [], []
    nebraska_vpd_diag = None

    for s in range(10):
        idx = np.where(s_ids == s)[0]
        r0 = rows[idx[0]]
        tb = r0["testbed_idx"]
        doys = np.array([rows[i]["doy"] for i in idx])
        vci_s = np.array([rows[i]["vci_stress"] for i in idx])
        roll_loso = _rolling_mean(p_loso[idx], 7)
        roll_loto = _rolling_mean(p_loto[idx], 7)

        vci_onset_idx = _first_sustained_exceedance(vci_s, 0.65, min_consecutive=3)
        if vci_onset_idx is None:
            vci_onset_idx = int(np.argmax(vci_s))

        tau_loso = loso_event_taus[s]
        tau_loto = loto_event_taus[tb]
        hit_idx_loso = _first_sustained_exceedance(roll_loso, tau_loso, min_consecutive=3)
        hit_idx_loto = _first_sustained_exceedance(roll_loto, tau_loto, min_consecutive=3)
        p_ev_loso = int(hit_idx_loso is not None)
        p_ev_loto = int(hit_idx_loto is not None)
        y_ev.append(r0["y"]); pred_loso_ev.append(p_ev_loso); pred_loto_ev.append(p_ev_loto)

        if r0["y"] == 1:
            opt_doy = int(doys[vci_onset_idx])
            lt_loso = float(doys[vci_onset_idx] - doys[hit_idx_loso]) if hit_idx_loso is not None else None
            lt_loto = float(doys[vci_onset_idx] - doys[hit_idx_loto]) if hit_idx_loto is not None else None
            if lt_loso is not None:
                loso_detected_leads.append(lt_loso)
            if lt_loto is not None:
                loto_detected_leads.append(lt_loto)
        else:
            opt_doy = lt_loso = lt_loto = None

        if r0["event_id"] == "E1_2012_NE":
            z_ks_a = np.array([rows[i]["z_ks"] for i in idx])
            z_dt_a = np.array([rows[i]["z_dt_sa"] for i in idx])
            z_vpd_a = np.array([rows[i]["z_vpd"] for i in idx])
            phys_mean = (z_ks_a + z_dt_a + z_vpd_a) / 3.0
            p_idx = _first_sustained_exceedance(phys_mean, 1.0, min_consecutive=3)
            nebraska_vpd_diag = {
                "classification": "VPD-dominated atmospheric-demand precursor (strictly distinct from trained logistic model alert)",
                "onset_doy": int(doys[p_idx]) if p_idx is not None else None,
                "real_modis_vci_onset_doy": int(doys[vci_onset_idx]),
                "lead_days_vs_modis_vci": int(doys[vci_onset_idx] - doys[p_idx]) if p_idx is not None else None,
                "onset_day_values": {
                    "z_ks": round(float(z_ks_a[p_idx]), 3),
                    "z_dt_sa": round(float(z_dt_a[p_idx]), 3),
                    "z_vpd": round(float(z_vpd_a[p_idx]), 3),
                    "three_indicator_mean": round(float(phys_mean[p_idx]), 3),
                } if p_idx is not None else None,
            }

        event_rows.append({
            "event_id": r0["event_id"], "testbed_id": r0["testbed_id"], "region": r0["region"],
            "year": r0["year"], "role": r0["role"], "yield_anomaly_pct": r0["yield_anomaly_pct"],
            "n_growing_days": int(len(idx)), "real_modis_vci_onset_doy": opt_doy,
            "loso_event_tau": round(float(tau_loso), 4), "loto_event_tau": round(float(tau_loto), 4),
            "peak_sustained_3d_loso": round(_max_sustained_score(roll_loso, 3), 4),
            "peak_sustained_3d_loto": round(_max_sustained_score(roll_loto, 3), 4),
            "loso_alert_doy": int(doys[hit_idx_loso]) if hit_idx_loso is not None else None,
            "loto_alert_doy": int(doys[hit_idx_loto]) if hit_idx_loto is not None else None,
            "loso_lead_days_if_detected": round(lt_loso, 1) if lt_loso is not None else None,
            "loto_lead_days_if_detected": round(lt_loto, 1) if lt_loto is not None else None,
            "loso_status": ("Hit (TP)" if p_ev_loso else "Miss (FN)") if r0["y"] == 1 else ("Correct Rej. (TN)" if not p_ev_loso else "False Alarm (FP)"),
            "loto_status": ("Hit (TP)" if p_ev_loto else "Miss (FN)") if r0["y"] == 1 else ("Correct Rej. (TN)" if not p_ev_loto else "False Alarm (FP)"),
        })

    tb_auroc_deltas = {}
    with open(REGISTRY_PATH, encoding="utf-8") as f:
        registry = json.load(f)
    for tb_idx, tb in enumerate(registry["testbeds"]):
        tb_id = tb["testbed_id"]
        m = (tb_ids == tb_idx)
        auc_m = compute_auroc(y[m], p_loso[m])
        auc_loto = compute_auroc(y[m], p_loto[m])
        auc_vci = compute_auroc(y[m], baselines["VCI_MODIS_9x9"][m])
        tb_auroc_deltas[tb_id] = {
            "region": tb["region"],
            "multimodal_loso_auroc": round(float(auc_m), 4),
            "multimodal_loto_auroc": round(float(auc_loto), 4),
            "vci_auroc": round(float(auc_vci), 4),
            "delta_loso_vs_vci": round(float(auc_m - auc_vci), 4),
        }

    def _cm_counts(yt, yp):
        hits = sum(a == 1 and b == 1 for a, b in zip(yt, yp))
        misses = sum(a == 1 and b == 0 for a, b in zip(yt, yp))
        fa = sum(a == 0 and b == 1 for a, b in zip(yt, yp))
        cr = sum(a == 0 and b == 0 for a, b in zip(yt, yp))
        out = compute_event_contingency_metrics(hits, misses, fa, cr)
        out.update({"hits": hits, "misses": misses, "false_alarms": fa, "correct_rejections": cr})
        return out

    return {
        "benchmark_version": "2.1.8",
        "data_provenance": {
            "registry_file": "configs/testbed_season_registry.json",
            "season_level_10group_statistic": "Maximum sustained 3-consecutive-day statistic of the trailing 7-day rolling-mean prediction scores",
            "meteorology": "NASA POWER daily point agroclimatology (2005-2023; native source spatial resolution, not 250 m grids)",
            "optical_satellite": "ORNL DAAC MODIS Terra MOD13Q1 9x9 pixel (~2.1 x 2.1 km; 231.656 m cell) 16-day NDVI mean carried forward causally; no cropland mask or VI-quality filtering",
            "loso_climatology_isolation": "Strictly outer-fold-isolated retrospective climatology: in every outer LOSO fold (and inner cross-fitting fold), the held-out year is excluded from both NASA POWER and MODIS reference distributions used to standardize BOTH training and held-out seasons (zero outer-fold covariate leakage; distinct from prospective operational forecasting because post-event years remain in the 2005-2023 retrospective reference pool).",
            "loto_geographic_qualification": "Leave-one-testbed-out geographic evaluation with retrospective local, unlabeled historical climatology (held-out evaluated year strictly excluded; distinct from prospective operational forecasting).",
            "threshold_protocol": "Cross-fitted maximum training-control threshold: inner leave-one-control-out sustained (3-consecutive-day) 7-day rolling-mean score across training-fold control seasons; with 4-5 control seasons, a 5% event-level FAR cannot be precisely estimated.",
            "water_balance_constants": WATER_BALANCE_CONSTANTS,
            "total_growing_season_daily_observations": int(len(rows)),
        },
        "model_metrics": model_metrics,
        "loso_fitted_weights": fitted_weight_summary,
        "regional_auroc_vs_vci": tb_auroc_deltas,
        "event_level_summary": {
            "loso": _cm_counts(y_ev, pred_loso_ev),
            "loto": _cm_counts(y_ev, pred_loto_ev),
            "loso_detected_lead_days_mean": round(float(np.mean(loso_detected_leads)), 2) if loso_detected_leads else None,
            "loso_detected_leads": loso_detected_leads,
            "loto_detected_lead_days_mean": round(float(np.mean(loto_detected_leads)), 2) if loto_detected_leads else None,
            "loto_detected_leads": loto_detected_leads,
        },
        "nebraska_2012_vpd_precursor_diagnostic": nebraska_vpd_diag,
        "events": event_rows,
    }


def main() -> None:
    panel = build_real_testbed_panel()
    res = evaluate_real_loso_loto(panel)
    out_path = os.path.join(BASE_DIR, "outputs", "real_5testbed_loso_loto_benchmark.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"[✓] Saved v2.1.8 real-data 5-testbed LOSO/LOTO benchmark to {out_path}")
    print("  Event-level LOSO:", res["event_level_summary"]["loso"], "| detected leads:", res["event_level_summary"]["loso_detected_leads"])
    print("  Event-level LOTO:", res["event_level_summary"]["loto"], "| detected leads:", res["event_level_summary"]["loto_detected_leads"])
    print("  Fitted LOSO weights:", res["loso_fitted_weights"])


if __name__ == "__main__":
    main()
