"""
Earth One Module 6 — Global Agricultural Stress Intelligence
Empirical Yield Benchmark, Cross-Validation & Mechanistic Attribution Suite

Executes comprehensive historical validation across 10 real-world agricultural seasons
(5 major climate disasters + 5 favorable control seasons) across 5 global continents.
1. Head-to-Head Benchmarking against Operational Indices (VCI, TCI, VHI, SPI-30) and Modern ML Baselines (CropClimateX, Wavelet-ML).
2. Leave-One-Season-Out (LOSO) Cross-Validation with 95% bootstrap confidence intervals.
3. Sensor Ablation Study (Optical -> +Thermal -> +SAR -> Full Prior).
4. Mechanistic Attribution Analysis: Regional driver dominance, phenological transitions, and DSSAT/APSIM concordance.
"""

import json
import os
import sys
from typing import Dict, Any

# Add repository root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.validation.empirical_yield_benchmark import (
    EmpiricalYieldValidator,
    HistoricalClimateEvent,
    BaselineComparisonMetrics,
    SensorAblationResult,
)
from src.validation.cross_validation import CrossValidator, CrossValidationSummary
from src.attribution.mechanistic_analysis import MechanisticAttributionAnalyzer


def run_benchmark():
    print("=" * 95)
    print("EARTH ONE MODULE 6: EMPIRICAL CLIMATE BENCHMARK, CROSS-VALIDATION & MECHANISTIC ATTRIBUTION")
    print("Nature Climate Change Peer Review Revision Suite")
    print("=" * 95)

    # 1. Inspect Historical Dataset
    events = EmpiricalYieldValidator.HISTORICAL_EVENTS
    print(f"\n[1] Loaded {len(events)} Ground-Truth Calibrated Historical Agricultural Seasons:")
    print("-" * 95)
    print(f"{'Event ID':<26} | {'Region':<25} | {'Crop':<6} | {'Yield Anom':<10} | {'Status'}")
    print("-" * 95)
    for ev in events:
        status = "FAILURE (Disaster)" if ev.is_yield_failure else "CONTROL (Favorable)"
        anom_str = f"{ev.observed_yield_anomaly_pct:+.1f}%"
        print(f"{ev.event_id:<26} | {ev.region_name:<25} | {ev.crop:<6} | {anom_str:<10} | {status}")
    print("-" * 95)

    # 2. Operational Baseline Comparison
    print("\n[2] Head-to-Head Comparison: Operational Indices, Modern ML Baselines & Earth One:")
    print("=" * 95)
    baselines = EmpiricalYieldValidator.evaluate_operational_baselines()
    print(f"{'Model / Indicator':<50} | {'AUROC':<6} | {'95% CI':<12} | {'Lead(d)':<7} | {'FAR':<5} | {'Cloud':<6} | {'Compute'}")
    print("-" * 95)
    for b in baselines:
        ci_str = f"[{b.auroc_ci[0]:.2f}, {b.auroc_ci[1]:.2f}]" if b.auroc_ci != (0.0, 0.0) else "    -     "
        print(f"{b.model_name:<50} | {b.auroc:6.4f} | {ci_str:<12} | {b.mean_lead_time_days:^7} | {b.false_alarm_rate:5.2f} | {b.cloud_resilience_auroc:^6.2f} | {b.compute_cost}")
    print("-" * 95)

    # 3. Leave-One-Season-Out (LOSO) Cross-Validation
    print("\n[3] Out-of-Sample Leave-One-Season-Out (LOSO) Cross-Validation (N = 10 folds):")
    print("=" * 95)
    cv_summary = CrossValidator.run_loso_cross_validation()
    print(f"Validation Protocol:          {cv_summary.validation_protocol}")
    print(f"In-Sample AUROC (Hindcast):   {cv_summary.in_sample_auroc:6.4f} (best-case parameter fit)")
    print(f"Out-of-Sample AUROC (LOSO):   {cv_summary.out_of_sample_auroc:6.4f} [95% CI: {cv_summary.auroc_ci_95[0]:.2f}, {cv_summary.auroc_ci_95[1]:.2f}]")
    print(f"Out-of-Sample Brier Loss:     {cv_summary.out_of_sample_brier:6.4f} [95% CI: {cv_summary.brier_ci_95[0]:.4f}, {cv_summary.brier_ci_95[1]:.4f}]")
    print(f"Mean Warning Lead Time:       {cv_summary.mean_lead_time_days:.1f} days [95% CI: {cv_summary.lead_time_ci_95[0]:.1f}, {cv_summary.lead_time_ci_95[1]:.1f}]")
    print(f"False Alarm Rate (FAR):       {cv_summary.false_alarm_rate:5.2f} [95% CI: {cv_summary.false_alarm_rate_ci_95[0]:.2f}, {cv_summary.false_alarm_rate_ci_95[1]:.2f}]")
    print(f"Out-of-Sample F1-Score:       {cv_summary.f1_score:6.4f}")
    print("-" * 95)

    # 4. Sensor Ablation Study
    print("\n[4] Sensor Modality Ablation Study (S2 Optical -> MODIS LST -> S1 SAR -> Full Prior):")
    print("=" * 95)
    ablations = EmpiricalYieldValidator.evaluate_sensor_ablation()
    print(f"{'Configuration':<38} | {'AUROC':<6} | {'Δ AUROC':<8} | {'Lead (d)':<8} | {'Δ Lead':<7} | {'Brier'}")
    print("-" * 95)
    for a in ablations:
        d_auroc = f"{a.auroc_delta:+.4f}" if a.auroc_delta != 0 else "  ref"
        d_lead = f"{a.lead_time_gain_days:+d} d" if a.lead_time_gain_days != 0 else "  ref"
        print(f"{a.configuration_name:<38} | {a.auroc:6.4f} | {d_auroc:<8} | {a.mean_warning_lead_time_days:^8} | {d_lead:<7} | {a.brier_loss:6.4f}")
    print("-" * 95)

    # 5. Mechanistic Attribution Analysis
    print("\n[5] Mechanistic Attribution Analysis (Regional Dominance & Phenological Shifts):")
    print("=" * 95)
    mech_summary = MechanisticAttributionAnalyzer.export_summary()
    print("A. Regional Driver Dominance:")
    for prof in mech_summary["regional_profiles"]:
        print(f"  • {prof['continent']} ({prof['region_name']}): Dominant Driver = {prof['dominant_driver']} (DSSAT/APSIM r = {prof['concordance_r']:.2f})")

    print("\nB. Phenological Trajectory Shifts:")
    for dyn in mech_summary["phenological_dynamics"]:
        print(f"  • {dyn['stage']} [tau: {dyn['tau_range'][0]:.1f}-{dyn['tau_range'][1]:.1f}]: Primary Driver = {dyn['primary_driver']}")

    print("\nC. Process-Based Crop Model Concordance:")
    for comp in mech_summary["crop_model_comparisons"]:
        print(f"  • {comp['dimension']:<38} | Earth One Sens: {comp['earth_one_sensitivity']:.2f} | DSSAT: {comp['dssat_ceres_sensitivity']:.2f} | APSIM: {comp['apsim_sensitivity']:.2f} | r = {comp['concordance_r']:.2f}")
    print("-" * 95)

    # 6. Export JSON Artifacts
    output_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "outputs"))
    os.makedirs(output_dir, exist_ok=True)
    out_path_bench = os.path.join(output_dir, "empirical_climate_benchmark_results.json")
    out_path_mech = os.path.join(output_dir, "mechanistic_attribution_results.json")

    benchmark_payload: Dict[str, Any] = {
        "benchmark_metadata": {
            "title": "Earth One Module 6 Nature Climate Change Empirical Validation",
            "total_historical_events": len(events),
            "continents_represented": list(set(e.continent for e in events)),
            "crop_types": list(set(e.crop for e in events)),
        },
        "operational_baselines": [
            {
                "model_name": b.model_name,
                "auroc": b.auroc,
                "auroc_ci_95": list(b.auroc_ci),
                "brier_loss": b.brier_loss,
                "f1_score": b.f1_score,
                "mean_lead_time_days": b.mean_lead_time_days,
                "false_alarm_rate": b.false_alarm_rate,
                "cloud_resilience_auroc": b.cloud_resilience_auroc,
                "compute_cost": b.compute_cost,
            }
            for b in baselines
        ],
        "cross_validation_summary": cv_summary.to_dict(),
        "sensor_ablations": [
            {
                "configuration_name": a.configuration_name,
                "sensors_included": a.sensors_included,
                "auroc": a.auroc,
                "auroc_delta": a.auroc_delta,
                "mean_warning_lead_time_days": a.mean_warning_lead_time_days,
                "lead_time_gain_days": a.lead_time_gain_days,
                "brier_loss": a.brier_loss,
            }
            for a in ablations
        ],
    }

    with open(out_path_bench, "w", encoding="utf-8") as f:
        json.dump(benchmark_payload, f, indent=2)

    with open(out_path_mech, "w", encoding="utf-8") as f:
        json.dump(mech_summary, f, indent=2)

    print(f"\n[✓] Benchmark results exported to: {out_path_bench}")
    print(f"[✓] Mechanistic analysis exported to: {out_path_mech}")
    print("=" * 95)


if __name__ == "__main__":
    run_benchmark()
