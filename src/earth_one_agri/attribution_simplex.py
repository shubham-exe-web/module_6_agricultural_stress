"""
Bayesian 6-driver attribution simplex with directional biophysical gating G
and Dirichlet epistemic uncertainty parameterization.
"""

from __future__ import annotations
from typing import Dict, Tuple
import numpy as np

DRIVER_NAMES = (
    "water",
    "heat",
    "compound",
    "waterlog",
    "radiation",
    "biotic",
)

# Canonical class centroids in standardized innovation space:
# x = [z_Ks, z_DeltaT, z_SAR, z_NIRv, z_VPD, z_precip]
# Positive z indicates stress anomaly in that driver's direction.
DEFAULT_CENTROIDS = np.array([
    [ 2.4,  1.2,  1.8,  0.8,  1.0,  1.6],  # 1: water deficit
    [ 0.4,  2.8,  0.3,  0.6,  2.6,  0.2],  # 2: atmospheric heat excess
    [ 2.5,  2.7,  2.1,  1.2,  2.8,  1.8],  # 3: compound heat-drought shock
    [-1.5, -0.4, -2.2,  1.0, -0.8, -2.5],  # 4: waterlogging / hypoxia
    [-0.2, -0.8,  0.1,  1.2, -0.6, -0.4],  # 5: prolonged radiation deficit
    [ 0.0,  0.2,  0.4,  2.2,  0.1,  0.0],  # 6: localized biotic disruption
], dtype=float)


def compute_directional_gating(
    ks: float,
    vpd_kpa: float,
    delta_t_c: float,
    t_max_c: float,
    t_crit_c: float,
    heat_duration_days: int,
    w_frac_sat: float = 0.5,
    delta_gamma0_vv_db: float = 0.0,
    delta_par_sigma: float = 0.0,
    cloud_fraction: float = 0.2,
    local_morans_i: float = 0.1,
) -> np.ndarray:
    """
    Compute the 6-element binary directional biophysical gating vector g in {0, 1}^6
    matching Supplementary Note 2.2.

    Note: g_water strictly requires root-zone moisture depletion (ks < 0.60) so
    purely atmospheric demand (high VPD or Delta T under well-watered conditions)
    cannot trigger root-zone water deficit.
    """
    g_water = 1.0 if (ks < 0.60) else 0.0
    g_heat = 1.0 if (t_max_c > t_crit_c and heat_duration_days >= 3) else 0.0
    g_compound = g_water * g_heat
    g_waterlog = 1.0 if (w_frac_sat > 0.95 and delta_gamma0_vv_db > 2.0) else 0.0
    g_radiation = 1.0 if (delta_par_sigma < -1.8 and cloud_fraction > 0.70) else 0.0
    g_biotic = 1.0 if (local_morans_i > 0.45 and g_water == 0.0 and g_heat == 0.0) else 0.0
    return np.array([g_water, g_heat, g_compound, g_waterlog, g_radiation, g_biotic], dtype=float)


def compute_bayesian_attribution_simplex(
    x_innov: np.ndarray,
    gating_vec: np.ndarray | None = None,
    n_eff: float = 10.0,
    priors: np.ndarray | None = None,
    centroids: np.ndarray | None = None,
    sigma_diag: float = 1.25,
) -> Dict[str, np.ndarray | str | int]:
    """
    Compute Bayesian posterior probabilities P(C = k | x, g) on Delta^5 and
    Dirichlet concentration parameters alpha_k = 1.0 + N_eff * P(C = k | x, g).

    The point estimate theta_map is the Dirichlet mode (MAP):
        theta_hat_k = (alpha_k - 1) / sum_j(alpha_j - 1) = P(C = k | x, g)
    which guarantees exact zeros when g_k = 0 (alpha_k = 1).

    All-gates-inactive fallback: when sum_j(g_j) == 0, assigns the neutral/benign
    state (class_id = 0, theta_map = 0, alpha = 1) without evaluating 0/0.
    """
    x = np.asarray(x_innov, dtype=float)
    mu = DEFAULT_CENTROIDS if centroids is None else np.asarray(centroids, dtype=float)
    p0 = np.full(6, 1.0 / 6.0) if priors is None else np.asarray(priors, dtype=float)
    g = np.ones(6, dtype=float) if gating_vec is None else np.asarray(gating_vec, dtype=float)

    # Explicit zero-observation sentinel fallback (avoids 0/0 when N_eff == 0)
    if float(n_eff) <= 0.0:
        return {
            "class_id": None,
            "theta_map": np.full(6, np.nan, dtype=float),
            "dirichlet_alpha": np.ones(6, dtype=float),
            "dominant_driver": "unobserved_na",
        }

    # Explicit all-gates-inactive neutral/benign sentinel outside Delta^5 (avoids 0/0 denominator)
    if not np.any(g > 0):
        return {
            "class_id": 0,
            "theta_map": np.zeros(6, dtype=float),
            "dirichlet_alpha": np.ones(6, dtype=float),
            "dominant_driver": "benign_neutral",
        }

    # Diagonal Gaussian log-likelihoods
    sq_dist = np.sum(((x[None, :] - mu) ** 2) / (2.0 * (sigma_diag ** 2)), axis=1)
    log_lik = -sq_dist

    log_unnorm = np.where(g > 0, np.log(np.maximum(p0, 1e-12)) + log_lik, -1e9)
    log_unnorm -= np.max(log_unnorm)
    unnorm = np.where(g > 0, np.exp(log_unnorm), 0.0)
    post = unnorm / np.maximum(np.sum(unnorm), 1e-12)

    alpha = 1.0 + max(0.1, float(n_eff)) * post
    theta_map = (alpha - 1.0) / np.maximum(np.sum(alpha - 1.0), 1e-12)
    dominant_idx = int(np.argmax(theta_map))
    return {
        "class_id": dominant_idx + 1,
        "theta_map": theta_map,
        "dirichlet_alpha": alpha,
        "dominant_driver": DRIVER_NAMES[dominant_idx],
    }
