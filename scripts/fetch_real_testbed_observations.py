"""
Reproducible downloader for REAL historical daily meteorological forcing
(NASA POWER Agroclimatology, 2005-2023) and REAL 250 m NASA MODIS Terra NDVI
(ORNL DAAC MOD13Q1, 81 pixels = 2.25 x 2.25 km cropland footprint per testbed)
across all five regional agricultural testbeds:
  - TB-1: Saunders Co., Nebraska, USA (41.22 N, -96.63 E) — 2012 failure / 2014 control
  - TB-2: Ludhiana, Punjab, India (30.90 N, 75.85 E)      — 2015 failure / 2016 control
  - TB-3: Seville, Andalusia, Spain (37.39 N, -5.98 E)    — 2018 failure / 2017 control
  - TB-4: Sorriso, Mato Grosso, Brazil (-12.55 S, -55.71) — 2021 failure / 2019 control
  - TB-5: Nakuru, Rift Valley, Kenya (-0.30 S, 36.08 E)   — 2022 failure / 2020 control

Saves verified JSON files to data/raw/testbeds/ for 100% empirical LOSO/LOTO
benchmarking with zero synthetic or hand-entered historical profiles.
"""

from __future__ import annotations
import concurrent.futures
import json
import os
import time
import urllib.request

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_DIR = os.path.join(BASE_DIR, "data", "raw", "testbeds")

TESTBEDS = [
    {
        "testbed_id": "TB-1",
        "name": "Saunders_NE",
        "lat": 41.22,
        "lon": -96.63,
        "fail_year": 2012,
        "ctrl_year": 2014,
        "gs_start_doy": 115,
        "gs_end_doy": 275,
        "is_irrigated": False,
    },
    {
        "testbed_id": "TB-2",
        "name": "Ludhiana_PB",
        "lat": 30.90,
        "lon": 75.85,
        "fail_year": 2015,
        "ctrl_year": 2016,
        "gs_start_doy": 160,
        "gs_end_doy": 305,
        "is_irrigated": True,
    },
    {
        "testbed_id": "TB-3",
        "name": "Seville_ES",
        "lat": 37.39,
        "lon": -5.98,
        "fail_year": 2018,
        "ctrl_year": 2017,
        "gs_start_doy": 35,
        "gs_end_doy": 185,
        "is_irrigated": False,
    },
    {
        "testbed_id": "TB-4",
        "name": "Sorriso_MT",
        "lat": -12.55,
        "lon": -55.71,
        "fail_year": 2021,
        "ctrl_year": 2019,
        "gs_start_doy": 35,
        "gs_end_doy": 185,
        "is_irrigated": False,
    },
    {
        "testbed_id": "TB-5",
        "name": "Nakuru_KE",
        "lat": -0.30,
        "lon": 36.08,
        "fail_year": 2022,
        "ctrl_year": 2020,
        "gs_start_doy": 65,
        "gs_end_doy": 230,
        "is_irrigated": False,
    },
]


def _get_json(url: str, timeout: int = 45, retries: int = 3) -> dict:
    last_err = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            last_err = exc
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Failed GET {url}: {last_err}")


def fetch_nasa_power(tb: dict) -> str:
    out_path = os.path.join(OUT_DIR, f"{tb['testbed_id']}_{tb['name']}_nasa_power_2005_2023.json")
    if os.path.exists(out_path) and os.path.getsize(out_path) > 50_000:
        print(f"[✓] Cached NASA POWER {tb['testbed_id']} ({os.path.getsize(out_path):,} B)")
        return out_path
    url = (
        "https://power.larc.nasa.gov/api/temporal/daily/point?"
        "parameters=T2M,T2M_MAX,T2M_MIN,T2MDEW,PRECTOTCORR,ALLSKY_SFC_SW_DWN,WS2M,PS,TS,GWETROOT,GWETTOP"
        f"&community=AG&longitude={tb['lon']}&latitude={tb['lat']}"
        "&start=20050101&end=20231231&format=JSON"
    )
    data = _get_json(url, timeout=60)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f)
    n_days = len(data["properties"]["parameter"]["T2M"])
    print(f"[✓] Fetched NASA POWER {tb['testbed_id']} ({tb['name']}): {n_days} daily records (2005-2023)")
    return out_path


def fetch_modis_ndvi(tb: dict) -> str:
    out_path = os.path.join(OUT_DIR, f"{tb['testbed_id']}_{tb['name']}_modis_mod13q1_ndvi.json")
    if os.path.exists(out_path) and os.path.getsize(out_path) > 5_000:
        print(f"[✓] Cached MODIS MOD13Q1 {tb['testbed_id']} ({os.path.getsize(out_path):,} B)")
        return out_path

    # Fetch valid composite dates once for this coordinate
    dates_url = f"https://modis.ornl.gov/rst/api/v1/MOD13Q1/dates?latitude={tb['lat']}&longitude={tb['lon']}"
    dates_payload = _get_json(dates_url, timeout=30)
    all_dates = [x["modis_date"] for x in dates_payload["dates"]]

    # Fetch growing-season NDVI for fail_year, ctrl_year, plus 4 climatology reference years (6 years total)
    ref_years = sorted({tb["fail_year"], tb["ctrl_year"], 2013, 2015, 2018, 2020})
    d0 = max(1, tb["gs_start_doy"] - 20)
    d1 = min(365, tb["gs_end_doy"] + 20)

    scenes = []
    scale = 0.0001
    for yr in ref_years:
        yr_dates = [d for d in all_dates if d.startswith(f"A{yr}") and d0 <= int(d[5:8]) <= d1]
        if not yr_dates:
            continue
        # ORNL API allows at most 10 dates per request
        for chunk_start in range(0, len(yr_dates), 9):
            chunk = yr_dates[chunk_start : chunk_start + 9]
            sub_url = (
                "https://modis.ornl.gov/rst/api/v1/MOD13Q1/subset?"
                f"latitude={tb['lat']}&longitude={tb['lon']}&band=250m_16_days_NDVI"
                f"&startDate={chunk[0]}&endDate={chunk[-1]}&kmAboveBelow=1&kmLeftRight=1"
            )
            sub = _get_json(sub_url, timeout=45)
            scale = float(sub.get("scale", 0.0001))
            for item in sub.get("subset", []):
                vals = [v * scale for v in item["data"] if v > -2000]
                if vals:
                    scenes.append({
                        "modis_date": item["modis_date"],
                        "calendar_date": item["calendar_date"],
                        "year": int(item["calendar_date"][:4]),
                        "doy": int(item["modis_date"][5:8]),
                        "n_valid_pixels": len(vals),
                        "ndvi_mean": round(sum(vals) / len(vals), 5),
                        "ndvi_p25": round(sorted(vals)[len(vals) // 4], 5),
                        "ndvi_p75": round(sorted(vals)[(3 * len(vals)) // 4], 5),
                    })

    payload = {
        "testbed_id": tb["testbed_id"],
        "name": tb["name"],
        "lat": tb["lat"],
        "lon": tb["lon"],
        "product": "MOD13Q1 (Terra MODIS 250 m 16-day NDVI)",
        "source_api": "ORNL DAAC MODIS Fixed Sites Subsetting REST API v1",
        "years_fetched": ref_years,
        "scenes": scenes,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[✓] Fetched MODIS MOD13Q1 {tb['testbed_id']} ({tb['name']}): {len(scenes)} real 250 m scenes across {len(ref_years)} years")
    return out_path


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        list(ex.map(fetch_nasa_power, TESTBEDS))
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        list(ex.map(fetch_modis_ndvi, TESTBEDS))
    print(f"[✓] All real NASA POWER & MODIS MOD13Q1 observations archived in {OUT_DIR}")


if __name__ == "__main__":
    main()
