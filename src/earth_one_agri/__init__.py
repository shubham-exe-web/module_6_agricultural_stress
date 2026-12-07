"""
Earth One Module 6 — Multimodal Agricultural Stress Detection Framework.

Clean, reproducible core library implementing:
  - FAO-56 non-circular root-zone water balance (Ks), SAR topsoil assimilation,
    canopy-to-air thermal elevation (Delta T), and formal GASI definition
  - Controlled M1-M6 observability-modulated fusion & synthetic cloud occlusion
  - Bayesian 6-driver attribution simplex with directional biophysical gating G
  - LOSO/LOTO cross-validation, FAR-matched lead time, McNemar/Wilcoxon tests,
    and hierarchical cluster bootstrap
"""

from .biophysical_prior import (
    compute_fao56_et0,
    step_root_zone_water_balance,
    assimilate_sar_topsoil_moisture,
    compute_canopy_delta_t,
    compute_gasi,
    compute_gasi_rate_and_integral,
)
from .observability_fusion import (
    apply_contiguous_cloud_mask,
    run_fusion_variant,
    FUSION_VARIANTS,
)
from .attribution_simplex import (
    compute_directional_gating,
    compute_bayesian_attribution_simplex,
)
from .validation_metrics import (
    compute_auroc,
    compute_brier_score,
    calibrate_far_matched_threshold,
    compute_far_matched_lead_time,
    mcnemar_exact_test,
    paired_wilcoxon_test,
    hierarchical_cluster_bootstrap_auroc,
    compute_event_contingency_metrics,
)

__all__ = [
    "compute_fao56_et0",
    "step_root_zone_water_balance",
    "assimilate_sar_topsoil_moisture",
    "compute_canopy_delta_t",
    "compute_gasi",
    "compute_gasi_rate_and_integral",
    "apply_contiguous_cloud_mask",
    "run_fusion_variant",
    "FUSION_VARIANTS",
    "compute_directional_gating",
    "compute_bayesian_attribution_simplex",
    "compute_auroc",
    "compute_brier_score",
    "calibrate_far_matched_threshold",
    "compute_far_matched_lead_time",
    "mcnemar_exact_test",
    "paired_wilcoxon_test",
    "hierarchical_cluster_bootstrap_auroc",
    "compute_event_contingency_metrics",
]
