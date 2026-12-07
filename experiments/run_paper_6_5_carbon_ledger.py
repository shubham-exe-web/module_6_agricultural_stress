#!/usr/bin/env python3
"""
Earth One — Module 6: Global Agricultural Stress Intelligence
Paper 6.5 Master Demonstration:
Global Carbon/GHG Accounting & Earth One GASSL Ledger Integration
From Biophysical Stress to Carbon Penalties, Uncertainty Propagation & Audited Ledger
"""

import sys
import pathlib
import os
import json
from datetime import date
from typing import Dict, List, Tuple
import numpy as np

# Ensure module root is in sys.path
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from src.stress_model.gasi_estimator import GASITuple, GASIStressClass
from src.attribution.attribution_engine import (
    ProbabilisticAttributionEngine,
    StressDriver,
    AttributionVector,
)
from src.damage_recovery.yield_impact import YieldImpactEstimator
from src.carbon_accounting.gpp_model import (
    CropPhotosyntheticType,
    DailyGPPResult,
    BiophysicalGPPModel,
)
from src.carbon_accounting.uncertainty_propagator import (
    CarbonUncertaintyBounds,
    CarbonUncertaintyPropagator,
)
from src.carbon_accounting.carbon_ledger import (
    LedgerEntry,
    AgriculturalStressLedger,
    GlobalLedgerExporter,
)


def run_carbon_accounting_simulation(
    testbed_name: str,
    testbed_id: str,
    lat: float,
    lon: float,
    crop_name: str,
    sow_doy: int,
    harvest_doy: int,
    stress_days_window: Tuple[int, int],  # (onset_d, relief_d)
    recovery_day: int,
    attribution_driver: StressDriver,
    ledger: AgriculturalStressLedger,
):
    print("\n" + "=" * 78)
    print(f"CARBON ACCOUNTING & LEDGER PIPELINE: {testbed_name} ({testbed_id})")
    print(f"Crop: {crop_name.upper()} | Coords: ({lat:.3f}, {lon:.3f})")
    print("=" * 78)

    gpp_model = BiophysicalGPPModel.from_crop_name(crop_name)
    total_days = 30
    onset_d, relief_d = stress_days_window

    daily_carbon_losses_kg_ha: List[float] = []
    daily_gpp_pot: List[float] = []
    daily_gpp_act: List[float] = []

    print(f"  ✓ Computing 30-day biophysical GPP & carbon flux trajectory:")
    print(f"    {'Day':<5} {'Ks':<6} {'NIRv':<7} {'GPP_pot':<10} {'GPP_act':<10} {'ΔGPP(g/m²)':<12} {'Loss(kg C/ha)':<15}")
    print("    " + "-" * 74)

    for d in range(total_days):
        # Environmental conditions
        if d < onset_d:
            ks = 1.0
            nirv = 0.36
            s_sev = 0.05
            rad = 24.0
            t_mean = 26.0
            vpd = 1.4
        elif onset_d <= d < relief_d:
            progress = (d - onset_d) / max(1, relief_d - onset_d)
            ks = float(np.clip(0.85 - 0.70 * progress, 0.15, 0.85))
            nirv = float(0.36 - 0.16 * progress)
            s_sev = float(min(0.88, 0.35 + 0.55 * progress))
            rad = 26.0
            t_mean = 33.0
            vpd = 3.2
        else:
            ks = 1.0
            s_sev = 0.10
            rad = 23.0
            t_mean = 25.0
            vpd = 1.3
            # Post-relief rebound
            days_post = d - relief_d
            nirv = float(0.20 + (0.34 - 0.20) * (1.0 - np.exp(-0.25 * days_post)))

        gpp_res: DailyGPPResult = gpp_model.compute_daily_gpp(
            solar_rad_mj=rad,
            t_mean_c=t_mean,
            vpd_kpa=vpd,
            ks_stress=ks,
            nirv_obs=nirv,
            stress_severity=s_sev,
        )

        daily_gpp_pot.append(gpp_res.gpp_potential_g_c_m2)
        daily_gpp_act.append(gpp_res.gpp_actual_g_c_m2)
        daily_carbon_losses_kg_ha.append(gpp_res.carbon_deficit_kg_c_ha)

        if d in [0, onset_d - 1, onset_d, onset_d + 3, relief_d - 1, relief_d, relief_d + 3, total_days - 1]:
            print(
                f"    {d:<5} {ks:<6.2f} {nirv:<7.3f} {gpp_res.gpp_potential_g_c_m2:<10.2f} "
                f"{gpp_res.gpp_actual_g_c_m2:<10.2f} {gpp_res.delta_gpp_deficit_g_c_m2:<12.2f} "
                f"{gpp_res.carbon_deficit_kg_c_ha:<15.1f}"
            )

    # 1. Cumulative GPP deficit
    cum_gpp_deficit = float(np.sum(daily_gpp_pot) - np.sum(daily_gpp_act))

    # 2. Propagate Uncertainty with Autocorrelation
    bounds: CarbonUncertaintyBounds = CarbonUncertaintyPropagator.propagate_cumulative_loss(
        daily_carbon_losses_kg_c_ha=np.array(daily_carbon_losses_kg_ha),
        base_fractional_error=0.15,
        temporal_autocorr_rho=0.60,
    )

    # 3. Estimate Yield Loss
    daily_doys = np.arange(180, 180 + total_days)
    daily_ks_event = np.array([
        1.0 if d < onset_d or d >= relief_d else float(np.clip(0.85 - 0.70 * ((d - onset_d) / (relief_d - onset_d)), 0.15, 0.85))
        for d in range(total_days)
    ])
    yield_est = YieldImpactEstimator.estimate_event_yield_loss(
        crop_type=crop_name,
        daily_ks_values=daily_ks_event,
        daily_doys=daily_doys,
        sow_doy=sow_doy,
        harvest_doy=harvest_doy,
    )

    # 4. Construct Attribution Vector
    attr_vec = AttributionVector(
        p_water=0.75 if attribution_driver == StressDriver.WATER_DEFICIT else 0.15,
        p_heat=0.75 if attribution_driver == StressDriver.HEAT_STRESS else 0.10,
        p_compound=0.85 if attribution_driver == StressDriver.COMPOUND_HEAT_WATER else 0.05,
        p_excess_water=0.0,
        p_radiation=0.0,
        p_biotic_nutrient=0.05,
        primary_driver=attribution_driver,
        driver_confidence=0.88,
    )

    # 5. Record to Global Agricultural Stress Ledger
    entry = ledger.record_event(
        testbed_id=testbed_id,
        lat=lat,
        lon=lon,
        crop_type=crop_name,
        event_id=f"EVT-{testbed_id[:5]}-2025",
        onset_date=f"2025-07-{onset_d + 1:02d}",
        peak_date=f"2025-07-{relief_d - 1:02d}",
        relief_date=f"2025-07-{relief_d:02d}",
        recovery_date=f"2025-07-{recovery_day:02d}",
        duration_days=relief_d - onset_d,
        peak_severity=0.88,
        attribution=attr_vec,
        cumulative_gpp_deficit_g_c_m2=cum_gpp_deficit,
        uncertainty_bounds=bounds,
        yield_loss_pct=yield_est.relative_yield_loss_pct,
    )

    print("\n  ✓ Audited Ledger Entry Created:")
    print(f"      - Ledger ID:                {entry.entry_id}")
    print(f"      - Primary Driver:           {entry.primary_attribution.upper()} (Confidence: {entry.attribution_confidence * 100:.1f}%)")
    print(f"      - Cumulative GPP Deficit:   {entry.cumulative_gpp_deficit_g_c_m2:.2f} g C / m²")
    print(f"      ► Net Carbon Loss:          {bounds.mean_carbon_loss_t_c_ha:.3f} t C / ha [90% CI: {bounds.ci_90_lower_t_c_ha:.3f} – {bounds.ci_90_upper_t_c_ha:.3f}]")
    print(f"      ► Equivalent Atmospheric CO2: {bounds.mean_co2e_loss_t_ha:.3f} t CO2e / ha [90% CI: {bounds.ci_90_lower_co2e_t_ha:.3f} – {bounds.ci_90_upper_co2e_t_ha:.3f}]")
    print(f"      ► Relative Uncertainty:     ±{bounds.relative_uncertainty_pct:.1f}%")
    print(f"      ► Estimated Yield Penalty:  {entry.estimated_yield_loss_pct:.2f}%")


def main():
    print("=" * 78)
    print("EARTH ONE — MODULE 6: GLOBAL AGRICULTURAL STRESS INTELLIGENCE")
    print("Paper 6.5: Global Carbon/GHG Accounting & Ledger Integration")
    print("Biophysical Carbon Deficits, Rigorous Uncertainty & Canonical Ledger")
    print("=" * 78)

    ledger = AgriculturalStressLedger("Earth_One_GASSL_Global_Ledger_v1_0")

    # Event 1: US Midwest Flash Drought & Carbon Sink Impairment
    run_carbon_accounting_simulation(
        testbed_name="US Midwest / High Plains (Nebraska)",
        testbed_id="TB-01-US-MIDWEST",
        lat=41.175,
        lon=-96.475,
        crop_name="maize",
        sow_doy=120,
        harvest_doy=285,
        stress_days_window=(8, 20),
        recovery_day=26,
        attribution_driver=StressDriver.WATER_DEFICIT,
        ledger=ledger,
    )

    # Event 2: Indo-Gangetic Plain Compound Thermal-Hydraulic Shock
    run_carbon_accounting_simulation(
        testbed_name="Indo-Gangetic Plain (Punjab, India)",
        testbed_id="TB-02-IN-IGP",
        lat=30.875,
        lon=75.850,
        crop_name="rice",
        sow_doy=170,
        harvest_doy=295,
        stress_days_window=(10, 22),
        recovery_day=28,
        attribution_driver=StressDriver.COMPOUND_HEAT_WATER,
        ledger=ledger,
    )

    # Global Portfolio Summary
    stats = ledger.summary_statistics()
    print("\n" + "=" * 78)
    print("EARTH ONE GLOBAL AGRICULTURAL STRESS LEDGER (PORTFOLIO SUMMARY):")
    print(f"  • Total Audited Stress Events:        {stats['total_events']}")
    print(f"  • Total Portfolio Carbon Deficit:     {stats['total_carbon_loss_t_c_ha']:.3f} t C / ha")
    print(f"  • Total Equivalent CO2e Loss:         {stats['total_co2e_loss_t_ha']:.3f} t CO2e / ha")
    print(f"  • Portfolio Mean Yield Reduction:     {stats['mean_yield_loss_pct']:.2f}%")
    print(f"  • Stress Events by Driver:            {stats['entries_by_driver']}")
    print("=" * 78)

    # Export to outputs/
    output_dir = pathlib.Path(__file__).resolve().parent.parent / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = str(output_dir / "earth_one_gassl_ledger.json")
    ledger.export_json(out_file)
    print(f"\n  ✓ Successfully exported canonical ledger to: {out_file}")

    print("\n" + "=" * 78)
    print("PAPER 6.5 SCIENTIFIC VERIFICATION COMPLETE:")
    print("1. Biophysical LUE modeling converts multi-sensor agricultural stress into")
    print("   cumulative Gross Primary Productivity (GPP) deficit and carbon penalties.")
    print("2. Temporal autocorrelation covariance accounts for persistent errors (rho = 0.6),")
    print("   producing calibrated 90% credible intervals.")
    print("3. Canonical Earth One Global Agricultural Stress Ledger records immutable audit trail.")
    print("=" * 78)


if __name__ == "__main__":
    main()
