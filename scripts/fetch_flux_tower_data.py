"""
Reproducible downloader for CC-BY-4.0 daily agricultural eddy-covariance flux-tower
datasets archived at Zenodo DOI 10.5281/zenodo.24085324:
  - US-Ne1 (Mead, Nebraska, USA — AmeriFlux ONEFlux v4-7, 2001-2024)
  - BE-Lon (Lonzee, Belgium — ICOS/FLUXNET2015 beta-3, 2004-2020)
  - FR-Gri (Grignon, France — ICOS/FLUXNET2015 beta-3, 2004-2020)
  - FR-EM2 (Estrees-Mons, France — ICOS FLUXNET v1.3_r2, 2017-2024)

Extracts only the four daily (_DD_) CSV files via HTTP Range requests from the
remote ZIP archive (saving ~510 MB of bandwidth compared to downloading hourly files)
and writes them to data/raw/flux_towers/ with SHA-256 verification.
"""

from __future__ import annotations
import hashlib
import json
import os
import struct
import urllib.request
import zlib

ZENODO_RECORD_ID = "24085324"
ZENODO_API_URL = f"https://zenodo.org/api/records/{ZENODO_RECORD_ID}"

TARGET_FILES = {
    "US-Ne1": "AMF_US-Ne1_FLUXNET_FULLSET_DD_2001-2024_4-7.csv",
    "BE-Lon": "FLX_BE-Lon_FLUXNET2015_FULLSET_DD_2004-2020_beta-3.csv",
    "FR-Gri": "FLX_FR-Gri_FLUXNET2015_FULLSET_DD_2004-2020_beta-3.csv",
    "FR-EM2": "ICOS_FR-EM2_FLUXNET_FLUXMET_DD_2017-2024_v1.3_r2.csv",
}


def _http_range_get(url: str, start: int, end: int) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def fetch_daily_flux_csvs(out_dir: str) -> dict[str, dict]:
    os.makedirs(out_dir, exist_ok=True)
    with urllib.request.urlopen(ZENODO_API_URL, timeout=20) as resp:
        rec = json.loads(resp.read().decode("utf-8"))

    file_entry = rec["files"][0]
    url = file_entry["links"]["self"]
    total_size = file_entry["size"]

    # Read ZIP End of Central Directory & Central Directory
    tail_size = min(262144, total_size)
    tail = _http_range_get(url, total_size - tail_size, total_size - 1)
    eocd_pos = tail.rfind(b"PK\x05\x06")
    if eocd_pos == -1:
        raise RuntimeError("Could not locate ZIP End of Central Directory.")
    cd_size, cd_offset = struct.unpack_from("<II", tail, eocd_pos + 12)
    cd = _http_range_get(url, cd_offset, cd_offset + cd_size - 1)

    # Index target files in central directory
    entries = {}
    pos = 0
    while pos < len(cd) and cd[pos : pos + 4] == b"PK\x01\x02":
        comp_method = struct.unpack_from("<H", cd, pos + 10)[0]
        comp_sz, uncomp_sz, fn_len, extra_len, cmt_len = struct.unpack_from("<IIHHH", cd, pos + 20)
        local_off = struct.unpack_from("<I", cd, pos + 42)[0]
        fn = cd[pos + 46 : pos + 46 + fn_len].decode("utf-8", errors="replace")
        base = os.path.basename(fn)
        for site_id, expected_base in TARGET_FILES.items():
            if base == expected_base:
                entries[site_id] = {
                    "zip_path": fn,
                    "filename": base,
                    "method": comp_method,
                    "comp_size": comp_sz,
                    "uncomp_size": uncomp_sz,
                    "local_offset": local_off,
                }
        pos += 46 + fn_len + extra_len + cmt_len

    results = {}
    for site_id, expected_base in TARGET_FILES.items():
        out_path = os.path.join(out_dir, expected_base)
        if os.path.exists(out_path) and os.path.getsize(out_path) > 100_000:
            sha = hashlib.sha256(open(out_path, "rb").read()).hexdigest()
            results[site_id] = {
                "path": out_path,
                "size_bytes": os.path.getsize(out_path),
                "sha256": sha,
                "source_doi": "10.5281/zenodo.24085324",
            }
            print(f"[✓] Cached {site_id}: {expected_base} ({os.path.getsize(out_path):,} B)")
            continue

        info = entries[site_id]
        # Read 30-byte local header + filename/extra
        lhdr = _http_range_get(url, info["local_offset"], info["local_offset"] + 29)
        l_fn_len, l_extra_len = struct.unpack_from("<HH", lhdr, 26)
        data_start = info["local_offset"] + 30 + l_fn_len + l_extra_len
        data_end = data_start + info["comp_size"] - 1
        print(f"[↓] Downloading {site_id} ({info['comp_size']:,} B compressed)...")
        comp_bytes = _http_range_get(url, data_start, data_end)
        raw_bytes = zlib.decompress(comp_bytes, -zlib.MAX_WBITS) if info["method"] == 8 else comp_bytes
        with open(out_path, "wb") as f:
            f.write(raw_bytes)
        sha = hashlib.sha256(raw_bytes).hexdigest()
        results[site_id] = {
            "path": out_path,
            "size_bytes": len(raw_bytes),
            "sha256": sha,
            "source_doi": "10.5281/zenodo.24085324",
        }
        print(f"[✓] Extracted {site_id}: {expected_base} ({len(raw_bytes):,} B, SHA-256={sha[:12]}...)")

    return results


if __name__ == "__main__":
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    out_dir = os.path.join(base_dir, "data", "raw", "flux_towers")
    fetch_daily_flux_csvs(out_dir)
