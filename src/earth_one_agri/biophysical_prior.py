"""
Biophysical prior calculations:
  1. FAO-56 Penman-Monteith reference evapotranspiration (ET0)
  2. Non-circular root-zone water balance W(t) and transpiration factor Ks(t)
  3. Non-circular SAR topsoil moisture assimilation (0-5 cm layer only)
  4. Canopy-to-air thermal elevation (Delta T = Ts - Ta)
  5. Formal mathematical definition of the Global Agricultural Stress Index (GASI)
"""

from __future__ import annotations
import math
from typing import Dict, Tuple
import numpy as np


def compute_fao56_et0(
    rn_mj_m2_day: float,
    t_mean_c: float,
    u2_m_s: float,
    vpd_kpa: float,
    p_atm_kpa: float = 101.3,
    g_mj_m2_day: float = 0.0,
) -> float:
    """Compute daily FAO-56 Penman-Monteith reference ET0 (mm/day)."""
    es = 0.61078 * math.exp((17.27 * t_mean_c) / (t_mean_c + 237.3))
    delta = (4098.0 * es) / ((t_mean_c + 237.3) ** 2)
    gamma = 0.665e-3 * p_atm_kpa
    numerator = 0.408 * delta * (rn_mj_m2_day - g_mj_m2_day) + gamma * (
        900.0 / (t_mean_c + 273.0)
    ) * u2_m_s * max(0.0, vpd_kpa)
    denominator = delta + gamma * (1.0 + 0.34 * u2_m_s)
    return max(0.0, numerator / denominator)


def assimilate_sar_topsoil_moisture(
    w_top_prior_mm: float,
    gamma0_vh_anom_db: float,
    sar_quality: float,
    w_top_cap_mm: float = 25.0,
    beta_sar_mm_per_db: float = 3.2,
    r_sar_var: float = 4.0,
    p_top_var: float = 9.0,
) -> Tuple[float, float]:
    """
    Non-circular topsoil (0-5 cm) moisture update using Sentinel-1 C-SAR anomalies.

    Updates ONLY the shallow evaporative topsoil storage W_top (0-5 cm), which
    constrains surface soil evaporation E_s(t) and never directly overwrites
    deep root-zone plant-available water storage W(t) or Ks(t):

        K_sar = (q_sar * P_top) / (q_sar * P_top + R_sar)
        W_top^+(t) = clip(W_top^-(t) + K_sar * (W_top_obs(t) - W_top^-(t)), 0, W_top_cap)

    Returns (w_top_post_mm, kalman_gain).
    """
    q = float(np.clip(sar_quality, 0.0, 1.0))
    if q <= 0.0:
        return float(np.clip(w_top_prior_mm, 0.0, w_top_cap_mm)), 0.0

    k_sar = (q * p_top_var) / (q * p_top_var + r_sar_var)
    w_top_obs = float(np.clip(w_top_prior_mm + beta_sar_mm_per_db * gamma0_vh_anom_db, 0.0, w_top_cap_mm))
    w_top_post = float(np.clip(w_top_prior_mm + k_sar * (w_top_obs - w_top_prior_mm), 0.0, w_top_cap_mm))
    return w_top_post, float(k_sar)


CROP_ROOT_PARAMS = {
    "maize": {"p": 0.55, "z_r_min": 0.30, "z_r_max": 1.20},
    "wheat": {"p": 0.55, "z_r_min": 0.30, "z_r_max": 1.20},
    "soybean": {"p": 0.65, "z_r_min": 0.25, "z_r_max": 1.00},
    "rice": {"p": 0.20, "z_r_min": 0.15, "z_r_max": 0.50},
}


ERA5_SOIL_LAYERS_M = (
    ("swvl1", 0.00, 0.07),
    ("swvl2", 0.07, 0.28),
    ("swvl3", 0.28, 1.00),
    ("swvl4", 1.00, 2.89),
)


SOILGRIDS_DEPTHS_M = (
    (0.00, 0.05),
    (0.05, 0.15),
    (0.15, 0.30),
    (0.30, 0.60),
    (0.60, 1.00),
    (1.00, 2.00),
)


def compute_effective_precipitation(p_gross_mm: float, f_int: float = 0.05) -> float:
    """FAO-56 / USDA-SCS effective precipitation with canopy interception loss f_int."""
    return float(max(0.0, float(p_gross_mm)) * (1.0 - float(np.clip(f_int, 0.0, 1.0))))


def compute_prescribed_irrigation(
    w_prev_mm: float,
    w_cap_mm: float,
    p_depletion: float = 0.20,
    is_irrigated: bool = False,
    supply_factor: float = 1.0,
    i_max_mm: float = 25.0,
) -> float:
    """
    Simplified MIRCA2000-scheduled daily refill rule for irrigated testbeds:
      I(t) = supply_factor * min(I_max, W_cap(t) - W(t-1)) if W(t-1) < (1 - p) * W_cap(t), else 0.
    Strictly 0.0 for rainfed testbeds.
    """
    if not is_irrigated:
        return 0.0
    threshold = (1.0 - p_depletion) * w_cap_mm
    if w_prev_mm >= threshold:
        return 0.0
    deficit = max(0.0, w_cap_mm - w_prev_mm)
    return float(np.clip(supply_factor, 0.0, 1.0) * min(i_max_mm, deficit))


def compute_supply_factor(precip_30d_anom_sigma: float) -> float:
    """Regional monsoon-supply factor f_sup(t): 1.0 normal, 0.50 during drought/canal deficit (<-1.0 sigma)."""
    return 0.50 if float(precip_30d_anom_sigma) < -1.0 else 1.0


def compute_cross_matched_slice_water(
    z_start_m: float,
    z_end_m: float,
    swvl_layers: Dict[str, float],
    sg_theta_fc: list[float],
    sg_theta_wp: list[float],
) -> float:
    """
    Exact same-support cross-matched depth sub-interval integration of plant-available
    water (mm) across [z_start_m, z_end_m] intersecting ERA5-Land (swvl1-swvl4) and
    SoilGrids 2.0 (0-5..100-200 cm) depth layers. Used both for initial W(t_0 - 60)
    over [0, Z_{r,min}] and for root-growth increment Delta_W_grow(t) over [Z_r(t-1), Z_r(t)].
    """
    z0 = max(0.0, float(z_start_m))
    z1 = max(z0, float(z_end_m))
    if z1 <= z0:
        return 0.0
    total_mm = 0.0
    for e_name, e_lo, e_hi in ERA5_SOIL_LAYERS_M:
        if e_name not in swvl_layers:
            continue
        theta_e = float(swvl_layers[e_name])
        for s_idx, (s_lo, s_hi) in enumerate(SOILGRIDS_DEPTHS_M):
            if s_idx >= len(sg_theta_fc):
                continue
            sub_lo = max(z0, e_lo, s_lo)
            sub_hi = min(z1, e_hi, s_hi)
            h_j = max(0.0, sub_hi - sub_lo)
            if h_j > 0.0:
                t_fc = float(sg_theta_fc[s_idx])
                t_wp = float(sg_theta_wp[s_idx])
                paw_j = float(np.clip(theta_e - t_wp, 0.0, max(0.0, t_fc - t_wp)))
                total_mm += 1000.0 * h_j * paw_j
    return float(total_mm)


def compute_spinup_theta_0_30cm(swvl1: float, swvl2: float, swvl3: float) -> float:
    """Exact 0-30 cm depth-weighted ERA5-Land initial volumetric soil moisture."""
    return float((7.0 * swvl1 + 21.0 * swvl2 + 2.0 * swvl3) / 30.0)


def aggregate_soilgrids_active_root_zone(
    z_r_m: float,
    bdod_cg_cm3: list[float],
    cfvo_cm3_dm3: list[float],
    wv003_permille: list[float],
    wv1500_permille: list[float],
    rho_p_g_cm3: float = 2.65,
) -> Dict[str, float]:
    """
    Layer-wise SoilGrids 2.0 SI unit conversion (bdod, cfvo, wv003, wv1500),
    whole-soil coarse-fragment scaling (1 - f_cf), and depth-overlap averaging over [0, Z_r(t)].
    """
    z_r = max(1e-4, float(z_r_m))
    sat_num = fc_num = wp_num = den = 0.0
    for i, (z_lo, z_hi) in enumerate(SOILGRIDS_DEPTHS_M):
        d_l = max(0.0, min(z_r, z_hi) - z_lo)
        if d_l <= 0.0 or i >= len(bdod_cg_cm3):
            continue
        rho_b = float(bdod_cg_cm3[i]) * 0.01
        f_cf = float(np.clip(float(cfvo_cm3_dm3[i]) * 0.001, 0.0, 1.0))
        fine_scale = 1.0 - f_cf
        t_fc = float(wv003_permille[i]) * 0.001 * fine_scale
        t_wp = float(wv1500_permille[i]) * 0.001 * fine_scale
        t_sat = compute_theta_sat(rho_b, f_cf, rho_p_g_cm3)
        sat_num += d_l * t_sat
        fc_num += d_l * t_fc
        wp_num += d_l * t_wp
        den += d_l
    return {
        "theta_sat": float(sat_num / den),
        "theta_fc": float(fc_num / den),
        "theta_wp": float(wp_num / den),
    }


def compute_theta_sat(rho_b_g_cm3: float, f_cf: float = 0.0, rho_p_g_cm3: float = 2.65) -> float:
    """
    Saturated volumetric water content from SoilGrids 250m bulk density rho_b (g cm^-3)
    and coarse-fragment volumetric fraction f_cf in [0, 1]:
        theta_sat = (1 - rho_b / rho_p) * (1 - f_cf)
    """
    porosity = max(0.0, 1.0 - float(rho_b_g_cm3) / float(rho_p_g_cm3))
    return float(np.clip(porosity * (1.0 - np.clip(float(f_cf), 0.0, 1.0)), 0.05, 0.90))


def compute_depth_overlap_subsoil_moisture(
    z_prev_m: float,
    z_curr_m: float,
    swvl_layers: Dict[str, float],
) -> float:
    """
    Exact depth-overlap weighted average of ERA5-Land volumetric soil-water layers
    (swvl1 [0-7 cm], swvl2 [7-28 cm], swvl3 [28-100 cm], swvl4 [100-289 cm]) across
    the newly accessed root expansion slice [z_prev_m, z_curr_m].
    """
    z0 = max(0.0, float(z_prev_m))
    z1 = max(z0, float(z_curr_m))
    if z1 <= z0:
        return float(swvl_layers.get("swvl2", 0.25))
    num = 0.0
    den = 0.0
    for name, z_lo, z_hi in ERA5_SOIL_LAYERS_M:
        h_l = max(0.0, min(z1, z_hi) - max(z0, z_lo))
        if h_l > 0.0 and name in swvl_layers:
            num += h_l * float(swvl_layers[name])
            den += h_l
    return float(num / den) if den > 0.0 else float(swvl_layers.get("swvl3", 0.25))


def compute_root_depth(
    tau: float,
    z_r_min: float = 0.30,
    z_r_max: float = 1.20,
    z_bed: float = 2.00,
) -> float:
    """
    Piecewise-linear daily active rooting depth Z_r(t) as a function of GDD
    phenological progress tau in [0, 1], bounded by SoilGrids depth-to-bedrock Z_bed:
        Z_r(t) = min(Z_bed, Z_r_min + (Z_r_max - Z_r_min) * min(1.0, tau / 0.50))
    """
    frac = min(1.0, max(0.0, float(tau)) / 0.50)
    return float(min(z_bed, z_r_min + (z_r_max - z_r_min) * frac))


def step_root_zone_water_balance(
    w_prev_mm: float,
    ks_prev: float,
    kc_t: float,
    et0_t_mm: float,
    p_eff_t_mm: float,
    i_t_mm: float,
    z_r_m: float,
    theta_fc: float,
    theta_wp: float,
    p_depletion: float = 0.55,
    delta_z_r_m: float = 0.0,
    theta_sub: float | None = None,
    theta_sat: float = 0.45,
) -> Dict[str, float]:
    """
    Single daily non-circular single-Kc FAO-56 root-zone water balance step with
    explicit pre-drainage total storage W_total(t) in [0, W_sat(t)] so the
    waterlogging gate (W_total > 0.95 * W_sat) is physically reachable:
      1. ET_a(t) = K_s(t-1) * K_c(t) * ET_0(t)
      2. W_cap(t) = 1000 * Z_r(t) * (theta_FC - theta_WP)
      3. W_sat(t) = 1000 * Z_r(t) * (theta_sat - theta_WP)
      4. Delta_W_grow(t) = 1000 * max(0, Delta_Z_r(t)) * clip(theta_sub - theta_WP, 0, theta_FC - theta_WP)
      5. W_total(t) = min(W_sat(t), max(0, W(t-1) + Delta_W_grow(t) + P_eff(t) + I(t) - ET_a(t)))
      6. D(t) = max(0, W_total(t) - W_cap(t))
      7. W(t) = W_total(t) - D(t) <= W_cap(t)
      8. K_s(t) = piecewise FAO-56 function of W(t) / ((1 - p) * W_cap(t))
    """
    paw_range = max(1e-4, theta_fc - theta_wp)
    w_cap = max(1e-6, 1000.0 * z_r_m * paw_range)
    w_sat = max(w_cap, 1000.0 * z_r_m * max(paw_range, theta_sat - theta_wp))
    et_a_demand = max(0.0, ks_prev * kc_t * et0_t_mm)
    sub_theta = theta_fc if theta_sub is None else theta_sub
    sub_avail = float(np.clip(sub_theta - theta_wp, 0.0, paw_range))
    delta_w_grow = 1000.0 * max(0.0, delta_z_r_m) * sub_avail

    # Strict mass-conservative daily water balance:
    # A_t = ET_a_realized(t) + Q_runoff(t) + D(t) + W(t) identically
    a_t = max(0.0, w_prev_mm + delta_w_grow + p_eff_t_mm + i_t_mm)
    et_a = min(et_a_demand, a_t)
    w_raw = a_t - et_a
    q_runoff = max(0.0, w_raw - w_sat)
    w_total = w_raw - q_runoff
    drainage = max(0.0, w_total - w_cap)
    w_t = w_total - drainage

    raw_threshold = (1.0 - p_depletion) * w_cap
    if w_t >= raw_threshold:
        ks_t = 1.0
    elif w_t <= 0.0:
        ks_t = 0.0
    else:
        ks_t = w_t / raw_threshold

    return {
        "A_t_mm": float(a_t),
        "W_t_mm": float(w_t),
        "W_total_mm": float(w_total),
        "W_raw_mm": float(w_raw),
        "Q_runoff_mm": float(q_runoff),
        "W_cap_mm": float(w_cap),
        "W_sat_mm": float(w_sat),
        "W_frac_sat": float(w_total / w_sat),
        "Delta_W_grow_mm": float(delta_w_grow),
        "ET_a_mm": float(et_a),
        "D_t_mm": float(drainage),
        "K_s_t": float(np.clip(ks_t, 0.0, 1.0)),
    }


def run_presowing_spinup(
    p_eff_60d: np.ndarray,
    et0_60d: np.ndarray,
    theta_era5_init: float,
    theta_fc: float,
    theta_wp: float,
    theta_sat: float = 0.45,
    z_r_min: float = 0.30,
    p_depletion: float = 0.55,
    kc_bare: float = 0.20,
) -> Dict[str, float]:
    """
    Algorithm 1: 60-day pre-sowing bare-soil water-balance spin-up (I(t) = 0,
    K_c = 0.20, Z_r = Z_{r,min}) returning initialized W(t_0) and K_s(t_0).
    """
    paw_range = max(1e-4, theta_fc - theta_wp)
    w_curr = 1000.0 * z_r_min * float(np.clip(theta_era5_init - theta_wp, 0.0, paw_range))
    w_cap = 1000.0 * z_r_min * paw_range
    ks_curr = 1.0 if w_curr >= (1.0 - p_depletion) * w_cap else max(0.0, w_curr / ((1.0 - p_depletion) * w_cap))

    for p_d, et0_d in zip(p_eff_60d, et0_60d):
        out = step_root_zone_water_balance(
            w_prev_mm=w_curr,
            ks_prev=ks_curr,
            kc_t=kc_bare,
            et0_t_mm=float(et0_d),
            p_eff_t_mm=float(p_d),
            i_t_mm=0.0,
            z_r_m=z_r_min,
            theta_fc=theta_fc,
            theta_wp=theta_wp,
            p_depletion=p_depletion,
            theta_sat=theta_sat,
        )
        w_curr = out["W_t_mm"]
        ks_curr = out["K_s_t"]
    return {"W_init_mm": float(w_curr), "K_s_init": float(ks_curr), "W_cap_init_mm": float(w_cap)}


def compute_canopy_delta_t(t_surface_c: np.ndarray | float, t_air_c: np.ndarray | float) -> np.ndarray | float:
    """Canopy-to-air thermal elevation Delta T = T_s - T_a (K or deg C)."""
    return t_surface_c - t_air_c


def compute_gasi(
    latent_stress_state: np.ndarray | float,
    bias_b0: float = 0.0,
    scale_beta: float = 1.0,
) -> np.ndarray | float:
    """
    Formal mathematical definition of the Global Agricultural Stress Index (GASI):

        GASI(p, t) = sigma(beta * s_hat(p, t) + b_0) = 1 / (1 + exp(-(beta * s_hat(p, t) + b_0)))

    where s_hat(p, t) is the observability-modulated latent stress state estimate
    (dimensionless z-standardized biophysical-multimodal innovation composite),
    beta > 0 is the fold-calibrated logistic slope, and b_0 is the fold-calibrated
    intercept fitted strictly on training folds. GASI is strictly bounded in (0, 1).
    """
    z = scale_beta * np.asarray(latent_stress_state, dtype=float) + bias_b0
    z_clipped = np.clip(z, -40.0, 40.0)
    val = 1.0 / (1.0 + np.exp(-z_clipped))
    if np.ndim(latent_stress_state) == 0:
        return float(val)
    return val


def compute_gasi_rate_and_integral(
    gasi_series: np.ndarray,
    dt_days: float = 1.0,
) -> Tuple[np.ndarray, float]:
    """
    Compute finite-difference daily rate of change d(GASI)/dt (day^-1)
    and seasonal integrated stress integral_t0^t1 GASI(t) dt (stress-days).
    """
    gasi = np.asarray(gasi_series, dtype=float)
    rate = np.gradient(gasi, dt_days) if gasi.size >= 2 else np.zeros_like(gasi)
    integral = float(np.trapezoid(gasi, dx=dt_days)) if hasattr(np, "trapezoid") else float(np.trapz(gasi, dx=dt_days))
    return rate, integral
