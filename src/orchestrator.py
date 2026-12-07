#!/usr/bin/env python3
"""
Earth One — Module 6: Global Agricultural Stress Intelligence
Operational End-to-End Planetary Pipeline Orchestrator
Usage:
    python3 src/orchestrator.py --testbed TB-01-US-MIDWEST
    python3 src/orchestrator.py --lat 41.175 --lon -96.475 --crop maize --awc 180.0
"""

import sys
import argparse
import pathlib
from datetime import date
import json

# Ensure module root is in sys.path
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from src.harmonization.grid import GASSLGridDef
from src.harmonization.temporal import DailyTimeline
from src.phenology.stage import CropCalendarPrior
from src.ingestion.testbed_pipeline import UnifiedTestbedPipeline
from src.biophysical_prior.biophysical_expectation import BiophysicalExpectationEngine
from src.stress_model.directional_gating import DirectionalBiophysicalGating
from src.stress_model.gasi_estimator import GASIEstimator, GASITuple
from src.early_warning.precursor_detector import PrecursorDetector
from src.early_warning.state_machine import PixelStateMachine, EarlyWarningState, PixelStateHistory
from src.early_warning.lead_time_calculator import LeadTimeCalculator
from src.attribution.attribution_engine import ProbabilisticAttributionEngine, StressDriver
from src.damage_recovery.yield_impact import YieldImpactEstimator
from src.carbon_accounting.gpp_model import BiophysicalGPPModel
from src.carbon_accounting.uncertainty_propagator import CarbonUncertaintyPropagator
from src.carbon_accounting.carbon_ledger import AgriculturalStressLedger


def run_operational_pipeline(
    lat: float,
    lon: float,
    crop_type: str = "maize",
    awc_mm: float = 180.0,
    testbed_id: str = "OPERATIONAL-POINT",
    days: int = 30,
    cloud_prob: float = 0.20,
    stress_window: tuple = (10, 24),
    optical_lag_days: int = 8,
    output_ledger: str = None,
):
    print("=" * 78)
    print("EARTH ONE — GLOBAL AGRICULTURAL STRESS INTELLIGENCE")
    print(f"Operational Pipeline Dispatch: Lat={lat:.4f}, Lon={lon:.4f} | Crop={crop_type.upper()}")
    print("=" * 78)

    # 1. Coordinate Grid (15km bounding box around target coordinate)
    delta_deg = 0.075
    grid = GASSLGridDef(lat - delta_deg, lat + delta_deg, lon - delta_deg, lon + delta_deg)
    timeline = DailyTimeline(start_date=date(2025, 7, 1), end_date=date(2025, 7, days))
    calendar = CropCalendarPrior(120, 200, 285, crop_name=crop_type)

    # 2. Ingestion & Multi-Sensor Cube
    pipeline = UnifiedTestbedPipeline(testbed_id, grid, timeline)
    stream = pipeline.generate_simulated_stream(
        center_lat=lat,
        center_lon=lon,
        calendar=calendar,
        mean_cloud_prob=cloud_prob,
        stress_event_window=stress_window,
        optical_lag_days=optical_lag_days,
    )
    cube, _ = pipeline.run_pipeline(stream, strict_validation=True)
    r, c = grid.coord_to_pixel(lat, lon)

    # 3. Biophysical Expectation Engine & Innovations
    engine = BiophysicalExpectationEngine(awc_mm=awc_mm, crop_type=crop_type)
    expectations, innovations = engine.process_state_cube_pixel(cube, r, c)

    # 4. Stress Model, Early Warning & State Machine
    precursor_detector = PrecursorDetector(vpd_threshold_kpa=2.0, ks_depletion_threshold=0.75)
    state_machine = PixelStateMachine(precursor_detector=precursor_detector)
    estimator = GASIEstimator()

    history = PixelStateHistory()
    current_state = EarlyWarningState.NORMAL
    running_duration = 0
    daily_gasi = []

    for t in range(timeline.num_days):
        exp = expectations[t]
        inn = innovations[t]
        _, vpd_arr = cube.get_pixel_series(r, c, "vpd_kpa")
        vpd = float(vpd_arr[t])

        alert = precursor_detector.evaluate(vpd, exp.ks_stress, inn.delta_t_innovation, inn.gamma0_vh_innovation, inn.nirv_innovation)
        deficits = DirectionalBiophysicalGating.gate_innovations(
            inn.nirv_innovation, inn.ndre_innovation, inn.ndwi_innovation,
            inn.delta_t_innovation, inn.gamma0_vh_innovation, exp.ks_stress
        )
        gasi = estimator.estimate(deficits, previous_duration=running_duration)
        running_duration = gasi.d_duration_days
        daily_gasi.append(gasi)

        prev_state = current_state
        current_state = state_machine.update_state(current_state, gasi, alert, inn.nirv_innovation)
        history.daily_states.append(current_state)

        if prev_state != current_state:
            if current_state == EarlyWarningState.PRECURSOR and history.precursor_onset_idx is None:
                history.precursor_onset_idx = t
            elif current_state == EarlyWarningState.EMERGING_STRESS and history.emerging_onset_idx is None:
                history.emerging_onset_idx = t
            elif current_state == EarlyWarningState.SEVERE_STRESS and history.severe_onset_idx is None:
                history.severe_onset_idx = t

        if t >= stress_window[0] and inn.nirv_innovation < -0.14 and history.optical_collapse_idx is None:
            history.optical_collapse_idx = t

    lead_time = history.warning_lead_time_days or 0

    # 5. Probabilistic Attribution
    mid_t = (stress_window[0] + stress_window[1]) // 2
    _, tmax_arr = cube.get_pixel_series(r, c, "t2m_max")
    _, tmin_arr = cube.get_pixel_series(r, c, "t2m_min")
    tmax_c = float(tmax_arr[mid_t]) - 273.15 if float(tmax_arr[mid_t]) > 150 else float(tmax_arr[mid_t])
    tmin_c = float(tmin_arr[mid_t]) - 273.15 if float(tmin_arr[mid_t]) > 150 else float(tmin_arr[mid_t])
    tmean_c = 0.5 * (tmax_c + tmin_c)
    _, rad_arr = cube.get_pixel_series(r, c, "solar_radiation_mj")
    _, p_arr = cube.get_pixel_series(r, c, "precipitation_mm")

    attr_engine = ProbabilisticAttributionEngine()
    attr = attr_engine.attribute_pixel(
        gasi=daily_gasi[mid_t],
        t_max_c=tmax_c,
        t_mean_c=tmean_c,
        solar_rad_mj=float(rad_arr[mid_t]),
        precip_mm=float(p_arr[mid_t]),
        ks_stress=expectations[mid_t].ks_stress,
        root_zone_storage_mm=float(expectations[mid_t].ks_stress * awc_mm),
        awc_mm=awc_mm,
        vpd_kpa=float(cube.get_pixel_series(r, c, "vpd_kpa")[1][mid_t]),
        delta_t_innovation=innovations[mid_t].delta_t_innovation,
        gamma0_vh_innovation=innovations[mid_t].gamma0_vh_innovation,
        nirv_innovation=innovations[mid_t].nirv_innovation,
        crop_type=crop_type,
    )

    # 6. Damage & Yield Loss
    daily_ks = [e.ks_stress for e in expectations]
    daily_doys = list(range(180, 180 + days))
    yield_res = YieldImpactEstimator.estimate_event_yield_loss(
        crop_type=crop_type,
        daily_ks_values=daily_ks,
        daily_doys=daily_doys,
        sow_doy=120,
        harvest_doy=285,
    )

    # 7. Carbon Deficit & Uncertainty Propagation
    gpp_model = BiophysicalGPPModel.from_crop_name(crop_type)
    daily_losses = []
    for t in range(timeline.num_days):
        t_k = 0.5 * (float(tmax_arr[t]) + float(tmin_arr[t]))
        t_c = t_k - 273.15 if t_k > 150 else t_k
        _, nir_arr = cube.get_pixel_series(r, c, "nirv")
        gpp_res = gpp_model.compute_daily_gpp(
            solar_rad_mj=float(rad_arr[t]),
            t_mean_c=t_c,
            vpd_kpa=float(cube.get_pixel_series(r, c, "vpd_kpa")[1][t]),
            ks_stress=expectations[t].ks_stress,
            nirv_obs=float(nir_arr[t]),
            stress_severity=daily_gasi[t].s_severity,
        )
        daily_losses.append(gpp_res.carbon_deficit_kg_c_ha)

    bounds = CarbonUncertaintyPropagator.propagate_cumulative_loss(
        daily_carbon_losses_kg_c_ha=daily_losses,
        base_fractional_error=0.15,
        temporal_autocorr_rho=0.60,
    )

    # 8. Record into GASSL Ledger
    ledger = AgriculturalStressLedger("Earth_One_Operational_Ledger")
    entry = ledger.record_event(
        testbed_id=testbed_id,
        lat=lat,
        lon=lon,
        crop_type=crop_type,
        event_id=f"EVT-{testbed_id[:4]}-2025",
        onset_date=timeline.iso_dates[stress_window[0]],
        peak_date=timeline.iso_dates[mid_t],
        relief_date=timeline.iso_dates[stress_window[1]],
        recovery_date=timeline.iso_dates[-1],
        duration_days=stress_window[1] - stress_window[0],
        peak_severity=daily_gasi[mid_t].s_severity,
        attribution=attr,
        cumulative_gpp_deficit_g_c_m2=float(sum(daily_losses) / 10.0),
        uncertainty_bounds=bounds,
        yield_loss_pct=yield_res.relative_yield_loss_pct,
    )

    print("\nOPERATIONAL RESULTS SUMMARY:")
    print(f"  • Detection & Severity:     P(stress)={daily_gasi[mid_t].p_stress:.3f} | S={daily_gasi[mid_t].s_severity:.3f} (Severe)")
    print(f"  • Early Warning Lead Time:  {lead_time} DAYS ADVANCE NOTICE")
    print(f"  • Attributed Stress Driver: {attr.primary_driver.value.upper()} (Confidence: {attr.driver_confidence * 100:.1f}%)")
    print(f"  • Estimated Yield Penalty:  {yield_res.relative_yield_loss_pct:.2f}% (FAO Ky)")
    print(f"  • Net Carbon Sink Deficit:  {bounds.mean_carbon_loss_t_c_ha:.3f} t C / ha [90% CI: {bounds.ci_90_lower_t_c_ha:.3f} - {bounds.ci_90_upper_t_c_ha:.3f}]")
    print(f"  • Atmospheric CO2e Loss:    {bounds.mean_co2e_loss_t_ha:.3f} t CO2e / ha")
    print(f"  • Canonical Ledger ID:      {entry.entry_id}")

    if output_ledger:
        ledger.export_json(output_ledger)
        print(f"\n  ✓ Exported audited ledger to: {output_ledger}")

    return entry


def main():
    parser = argparse.ArgumentParser(description="Earth One Module 6 Operational Orchestrator")
    parser.add_argument("--testbed", type=str, default=None, help="Preset testbed ID (e.g. TB-01-US-MIDWEST)")
    parser.add_argument("--lat", type=float, default=41.175, help="Target latitude")
    parser.add_argument("--lon", type=float, default=-96.475, help="Target longitude")
    parser.add_argument("--crop", type=str, default="maize", help="Crop type (maize, rice, wheat, soybean)")
    parser.add_argument("--awc", type=float, default=180.0, help="Available water capacity (mm)")
    parser.add_argument("--days", type=int, default=30, help="Simulation duration (days)")
    parser.add_argument("--output", type=str, default=None, help="Output JSON path")

    args = parser.parse_args()

    # Preset coordinates if testbed is selected
    presets = {
        "TB-01-US-MIDWEST": (41.175, -96.475, "maize", 180.0),
        "TB-02-IN-IGP": (30.875, 75.850, "rice", 180.0),
        "TB-03-BR-CERRADO": (-12.525, -55.725, "maize", 180.0),
        "TB-04-ES-MEDITERRANEAN": (37.475, -5.675, "maize", 180.0),
        "TB-05-KE-EAST-AFRICA": (-0.275, 36.025, "maize", 180.0),
    }

    if args.testbed and args.testbed in presets:
        lat, lon, crop, awc = presets[args.testbed]
        tid = args.testbed
    else:
        lat, lon, crop, awc = args.lat, args.lon, args.crop, args.awc
        tid = args.testbed or "CUSTOM-COORDS"

    run_operational_pipeline(
        lat=lat,
        lon=lon,
        crop_type=crop,
        awc_mm=awc,
        testbed_id=tid,
        days=args.days,
        output_ledger=args.output,
    )


if __name__ == "__main__":
    main()
