"""
Observability-modulated multimodal fusion and controlled M1-M6 ablation ladder.

Variants:
  M1: Optical + Binary QA60/SCL Mask + linear temporal interpolation
  M2: Optical + Simple inverse-cloud-probability quality weighting
  M3: Multimodal + Hard Fallback (optical when cloud <= 0.70; hard switch to SAR/Ks > 0.70)
  M4: Multimodal + Static equal-weight fusion after binary masking
  M5: Continuous Kalman R_k observability-modulated fusion + N_eff scaling (no gating G)
  M6: Full Framework: Continuous Kalman R_k observability fusion + N_eff + directional gating G
"""

from __future__ import annotations
from typing import Dict, Tuple
import numpy as np
from .biophysical_prior import compute_gasi

FUSION_VARIANTS = (
    "M1_optical_binary_qa",
    "M2_optical_quality_weight",
    "M3_multimodal_hard_fallback",
    "M4_multimodal_equal_weight",
    "M5_observability_no_gating",
    "M6_full_observability_gating",
)


def apply_contiguous_cloud_mask(
    cloud_prob: np.ndarray,
    block_length_steps: int = 4,
    start_step: int = 10,
    occlusion_prob: float = 0.92,
) -> np.ndarray:
    """
    Apply a synthetic contiguous temporal cloud-occlusion block (e.g., 15-30 days
    = 3-6 consecutive 5-day intervals) prior to interpolation/fusion.
    cloud_prob has shape (..., T).
    """
    masked = np.array(cloud_prob, dtype=float, copy=True)
    end_step = min(masked.shape[-1], start_step + block_length_steps)
    masked[..., start_step:end_step] = np.maximum(masked[..., start_step:end_step], occlusion_prob)
    return masked


def _causal_forward_fill(series: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """
    Causal forward-fill (last-observation-carried-forward) across binary-masked
    optical/thermal steps. Strictly avoids acausal future leakage in early warning.
    """
    out = np.array(series, dtype=float, copy=True)
    T = out.shape[-1]
    flat_out = out.reshape(-1, T)
    flat_valid = valid_mask.reshape(-1, T)
    for i in range(flat_out.shape[0]):
        last_val = 0.0
        for t in range(T):
            if flat_valid[i, t]:
                last_val = flat_out[i, t]
            else:
                flat_out[i, t] = last_val
    return flat_out.reshape(out.shape)


def _kalman_observability_filter(
    z_opt: np.ndarray,
    z_therm: np.ndarray,
    z_sar: np.ndarray,
    z_ks: np.ndarray,
    cloud_prob: np.ndarray,
    avail_mask: np.ndarray | None = None,
    sar_quality: np.ndarray | None = None,
    process_phi: float = 0.78,
    q_var: float = 0.12,
    n_max: float = 12.0,
    use_gating: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    1D scalar-state Kalman filter with continuous observability-modulated
    measurement error covariance R_k(t), binary channel availability a_m(t) in {0, 1},
    SAR quality scaling R_SAR(t) = R_SAR,0 / max(0.05, q_SAR(t)), and precision-weighted
    effective observation count N_eff(t) in [0, N_max].

    When all four channels are simultaneously unavailable (sum_m a_m(t) == 0),
    N_eff(t) = 0 identically.
    """
    shape = z_opt.shape
    T = shape[-1]
    N = int(np.prod(shape[:-1]))

    zo = z_opt.reshape(N, T)
    zt = z_therm.reshape(N, T)
    zs = z_sar.reshape(N, T)
    zk = z_ks.reshape(N, T)
    cp = np.clip(cloud_prob.reshape(N, T), 0.0, 0.999)

    if avail_mask is None:
        am = np.ones((N, T, 4), dtype=float)
    else:
        am = np.asarray(avail_mask, dtype=float).reshape(N, T, 4)

    if sar_quality is None:
        q_sar = np.ones((N, T), dtype=float)
    else:
        q_sar = np.clip(np.asarray(sar_quality, dtype=float).reshape(N, T), 0.05, 1.0)

    s_hat = np.zeros((N, T), dtype=float)
    n_eff = np.zeros((N, T), dtype=float)

    # Channel observation sensitivities H_m and base variances R_m0
    h_vec = np.array([0.55, 0.85, 0.80, 0.95], dtype=float)
    r_base = np.array([0.45, 0.30, 0.35, 0.25], dtype=float)
    base_info = float(np.sum((h_vec ** 2) / r_base))

    s_prev = np.zeros(N, dtype=float)
    p_prev = np.ones(N, dtype=float) * 0.5

    for t in range(T):
        # Predict step
        s_pred = process_phi * s_prev
        p_pred = (process_phi ** 2) * p_prev + q_var

        # Continuous observability weights
        clear = np.clip(1.0 - cp[:, t], 1e-3, 1.0)
        r_opt = np.minimum(1e6, r_base[0] / (clear ** 4))
        r_therm = np.minimum(1e6, r_base[1] / (clear ** 4))
        r_sar = r_base[2] / np.maximum(0.05, q_sar[:, t])
        r_ks = np.full(N, r_base[3])

        # Information-form Kalman update for diagonal R_k(t) with availability mask a_m(t)
        obs = np.stack([zo[:, t], zt[:, t], zs[:, t], zk[:, t]], axis=1)
        r_mat = np.stack([r_opt, r_therm, r_sar, r_ks], axis=1)
        a_t = am[:, t, :]

        # Directional biophysical gating suppresses unphysical single-channel false alarms
        # (optical cloud shadows, irrigated warm-day thermal spikes, or SAR tillage noise)
        # while preserving genuine multimodal biophysical stress trajectories.
        if use_gating:
            opt_gate = (zk[:, t] > 0.25) | (zt[:, t] > 0.35) | (zs[:, t] > 0.35)
            therm_gate = (zk[:, t] > 0.20) | (zs[:, t] > 0.25) | (zt[:, t] > 1.80)
            sar_gate = (zk[:, t] > 0.20) | (zt[:, t] > 0.25)

            r_mat[:, 0] = np.where(opt_gate, r_mat[:, 0], r_mat[:, 0] * 12.0)
            r_mat[:, 1] = np.where(therm_gate, r_mat[:, 1], r_mat[:, 1] * 8.0)
            r_mat[:, 2] = np.where(sar_gate, r_mat[:, 2], r_mat[:, 2] * 8.0)

        inv_r_eff = np.where(a_t > 0.5, 1.0 / r_mat, 0.0)
        prec_prior = 1.0 / np.maximum(p_pred, 1e-6)
        info_obs = np.sum((h_vec[None, :] ** 2) * inv_r_eff, axis=1)
        p_post = 1.0 / (prec_prior + info_obs)

        weighted_innov = np.sum((h_vec[None, :] * (obs - h_vec[None, :] * s_pred[:, None])) * inv_r_eff, axis=1)
        s_post = s_pred + p_post * weighted_innov

        # Exact precision-weighted N_eff(t) in [0, N_max]; equals 0 identically when sum_m a_m(t) == 0
        n_eff[:, t] = n_max * np.clip(info_obs / base_info, 0.0, 1.0)

        s_hat[:, t] = s_post
        s_prev = s_post
        p_prev = p_post

    return s_hat.reshape(shape), n_eff.reshape(shape)


def run_fusion_variant(
    variant: str,
    z_opt: np.ndarray,
    z_therm: np.ndarray,
    z_sar: np.ndarray,
    z_ks: np.ndarray,
    cloud_prob: np.ndarray,
    qa_threshold: float = 0.50,
    fallback_threshold: float = 0.70,
    bias_b0: float = -1.15,
    scale_beta: float = 1.35,
) -> Dict[str, np.ndarray]:
    """
    Execute one of the six controlled ablation variants (M1-M6) on identical
    standardized channel innovations and cloud probability trajectories.

    All inputs have identical shape (..., T), where positive z indicates stress.
    Returns dict with 'latent_state', 'gasi', and 'n_eff'.
    """
    if variant not in FUSION_VARIANTS:
        raise ValueError(f"Unknown variant '{variant}'. Must be one of {FUSION_VARIANTS}")

    cp = np.clip(np.asarray(cloud_prob, dtype=float), 0.0, 1.0)
    zo = np.asarray(z_opt, dtype=float)
    zt = np.asarray(z_therm, dtype=float)
    zs = np.asarray(z_sar, dtype=float)
    zk = np.asarray(z_ks, dtype=float)

    clear_mask = cp < qa_threshold

    if variant == "M1_optical_binary_qa":
        zo_interp = _causal_forward_fill(zo, clear_mask)
        latent = zo_interp
        n_eff = np.where(clear_mask, 3.0, 0.5)

    elif variant == "M2_optical_quality_weight":
        w_q = np.where(cp < 0.70, np.clip(1.0 - cp, 0.05, 1.0) ** 2, 0.0)
        # Exponentially smoothed quality-weighted optical state
        shape = zo.shape
        T = shape[-1]
        N = int(np.prod(shape[:-1]))
        zo_f = zo.reshape(N, T)
        wq_f = w_q.reshape(N, T)
        lat_f = np.zeros_like(zo_f)
        state = np.zeros(N)
        for t in range(T):
            alpha = 0.55 * wq_f[:, t]
            state = (1.0 - alpha) * state + alpha * zo_f[:, t]
            lat_f[:, t] = state
        latent = lat_f.reshape(shape)
        n_eff = 3.0 * w_q

    elif variant == "M3_multimodal_hard_fallback":
        zo_interp = _causal_forward_fill(zo, clear_mask)
        heavy_cloud = cp > fallback_threshold
        latent = np.where(heavy_cloud, 0.5 * zs + 0.5 * zk, zo_interp)
        n_eff = np.where(heavy_cloud, 6.0, 3.0)

    elif variant == "M4_multimodal_equal_weight":
        zo_interp = _causal_forward_fill(zo, clear_mask)
        zt_interp = _causal_forward_fill(zt, clear_mask)
        latent = 0.25 * (zo_interp + zt_interp + zs + zk)
        n_eff = np.full_like(zo, 8.0)

    elif variant == "M5_observability_no_gating":
        latent, n_eff = _kalman_observability_filter(
            zo, zt, zs, zk, cp, use_gating=False
        )

    elif variant == "M6_full_observability_gating":
        latent, n_eff = _kalman_observability_filter(
            zo, zt, zs, zk, cp, use_gating=True
        )

    gasi = compute_gasi(latent, bias_b0=bias_b0, scale_beta=scale_beta)
    return {"latent_state": latent, "gasi": gasi, "n_eff": n_eff}
