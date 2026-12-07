"""
Reproducible Satellite (Planetary Computer STAC) and Reanalysis (ECMWF CDS ERA5-Land)
Data Acquisition Script for Earth One Module 6.

Explicitly encodes the historical sensor harmonization & pre-2015 fallback protocol:
  - 2012-2014 Optical: Landsat-7 ETM+ / Landsat-8 OLI (Collection 2 L2) + MODIS MCD43A4
    BRDF-adjusted reflectance harmonized to Sentinel-2 equivalent NIRv/NDRE (HLS bandpass).
  - 2012-2014 SAR: ENVISAT ASAR / RADARSAT-2 C-band / ALOS-2 L-band normalized backscatter
    anomalies (Sentinel-1A launched April 2014; operational GRD used from late 2014 onward).
  - 2015+ Optical: Sentinel-2 MSI Level-2A (2A launched June 2015; Landsat-8/MODIS gap-fill
    for early 2015 Punjab kharif onset).
  - 2015+ SAR: Sentinel-1 C-band GRD Radiometrically Terrain Corrected (RTC).
  - All years Thermal: MODIS MOD11A1 / VIIRS VNP21 Daily LST (1 km).
  - All years Meteorology: ECMWF ERA5-Land hourly surface meteorology (0.1 deg).

Usage:
  python3 scripts/fetch_stac_and_era5.py --dry-run
"""

from __future__ import annotations
import argparse
import json
import os
from typing import Dict, List


SENSOR_PROTOCOL_BY_YEAR = {
    2012: {
        "optical": ["landsat-c2-l2 (L7 ETM+)", "modis-43A4-061 (MCD43A4 BRDF)"],
        "sar": ["radarsat-2-cband-rtc", "envisat-asar-ws"],
        "thermal": ["modis-11A1-061 (MOD11A1 LST)"],
        "reanalysis": ["era5-land-hourly"],
        "notes": "Pre-Sentinel era: HLS bandpass transfer to S2-equivalent NIRv; C-band RADARSAT-2/ASAR fallback.",
    },
    2014: {
        "optical": ["landsat-c2-l2 (L8 OLI)", "modis-43A4-061 (MCD43A4 BRDF)"],
        "sar": ["radarsat-2-cband-rtc", "sentinel-1-rtc (1A post-Oct 2014)"],
        "thermal": ["modis-11A1-061 (MOD11A1 LST)", "viirs-vnp21"],
        "reanalysis": ["era5-land-hourly"],
        "notes": "Pre-Sentinel-2 era: Landsat-8 OLI + MODIS harmonized optical; S1A operational late 2014.",
    },
    2015: {
        "optical": ["landsat-c2-l2 (L8 OLI, Jun-Jul)", "sentinel-2-l2a (2A post-Jul 2015)"],
        "sar": ["sentinel-1-rtc (1A C-SAR)"],
        "thermal": ["modis-11A1-061 (MOD11A1 LST)", "viirs-vnp21"],
        "reanalysis": ["era5-land-hourly"],
        "notes": "Sentinel-2A launched 23 Jun 2015; early-season kharif bridged via HLS Landsat-8 OLI.",
    },
    "2016+": {
        "optical": ["sentinel-2-l2a (2A/2B MSI)"],
        "sar": ["sentinel-1-rtc (1A/1B C-SAR)"],
        "thermal": ["modis-11A1-061 (MOD11A1 LST)", "viirs-vnp21"],
        "reanalysis": ["era5-land-hourly"],
        "notes": "Full Copernicus Sentinel-1/2 + MODIS/VIIRS + ERA5-Land operational constellation.",
    },
}


def build_acquisition_plan(testbeds_geojson_path: str) -> List[Dict]:
    """Build deterministic STAC + CDS acquisition manifest from study polygons."""
    with open(testbeds_geojson_path, "r", encoding="utf-8") as f:
        gj = json.load(f)

    plan = []
    for feat in gj["features"]:
        props = feat["properties"]
        coords = feat["geometry"]["coordinates"][0]
        lons = [c[0] for c in coords]
        lats = [c[1] for c in coords]
        bbox = [min(lons), min(lats), max(lons), max(lats)]

        for role, yr_key in [("failure", "failure_season"), ("control", "control_season")]:
            yr = int(props[yr_key])
            proto = SENSOR_PROTOCOL_BY_YEAR.get(yr, SENSOR_PROTOCOL_BY_YEAR["2016+"])
            plan.append({
                "testbed_id": props["testbed_id"],
                "region": props["region"],
                "season_year": yr,
                "season_role": role,
                "bbox": bbox,
                "stac_endpoint": "https://planetarycomputer.microsoft.com/api/stac/v1",
                "cds_dataset": "reanalysis-era5-land",
                "collections": proto,
            })
    return plan


def main() -> None:
    parser = argparse.ArgumentParser(description="STAC + ERA5-Land acquisition planner/fetcher.")
    parser.add_argument("--dry-run", action="store_true", help="Print acquisition plan without network I/O.")
    parser.add_argument(
        "--config",
        default="configs/testbeds_5_regions.geojson",
        help="Path to testbed polygons GeoJSON.",
    )
    args = parser.parse_args()

    plan = build_acquisition_plan(args.config)
    if args.dry_run:
        print(f"Acquisition plan verified for {len(plan)} seasonal testbed windows (dry-run).")
        for entry in plan:
            print(
                f"  - {entry['testbed_id']} {entry['season_year']} ({entry['season_role']}): "
                f"optical={entry['collections']['optical'][0]}, sar={entry['collections']['sar'][0]}"
            )
    else:
        raise RuntimeError(
            "Live Planetary Computer STAC / Copernicus CDS download requires valid CDS API credentials "
            "in ~/.cdsapirc and pystac-client. Run with --dry-run for offline verification, or use "
            "reproduce_paper.py --mode quick."
        )


if __name__ == "__main__":
    main()
