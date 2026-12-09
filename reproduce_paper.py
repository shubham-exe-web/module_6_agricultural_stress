#!/usr/bin/env python3
"""
Single-Command Reproducibility Runner for Agricultural and Forest Meteorology
Submission Package (v2.1.7).

Usage:
  python3 reproduce_paper.py --mode quick   # Runs real 5-testbed LOSO/LOTO, 4-tower validation, synthetic M1-M6 ablation, tests & checksums
  python3 reproduce_paper.py --mode full    # Additionally regenerates 300-DPI figures and OMML Word (.docx) deliverables
"""

from __future__ import annotations
import argparse
import hashlib
import json
import os
import subprocess
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def run_step(label: str, cmd: list[str]) -> None:
    print(f"\n[reproduce_paper] >>> {label}")
    res = subprocess.run(cmd, cwd=BASE_DIR, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Step failed ({label}) with exit code {res.returncode}")


def verify_manifest_checksums() -> None:
    manifest_path = os.path.join(BASE_DIR, "data", "data_provenance_manifest.json")
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    checksums = manifest.get("artifact_checksums", {})
    print(f"\n[reproduce_paper] >>> Verifying SHA-256 checksums for {len(checksums)} artifacts")
    for rel_path, meta in checksums.items():
        full_path = os.path.join(BASE_DIR, rel_path)
        if not os.path.exists(full_path):
            raise FileNotFoundError(f"Missing manifest artifact: {rel_path}")
        with open(full_path, "rb") as af:
            actual = hashlib.sha256(af.read()).hexdigest()
        expected = meta["sha256"]
        if actual != expected:
            raise AssertionError(f"SHA-256 mismatch for {rel_path}: expected {expected}, got {actual}")
        print(f"  OK  {rel_path} ({actual[:12]}...)")


def check_prerequisites() -> None:
    """Verify all required raw flux-tower CSVs and NASA POWER/MODIS JSONs exist before running."""
    flux_files = [
        "data/raw/flux_towers/AMF_US-Ne1_FLUXNET_FULLSET_DD_2001-2024_4-7.csv",
        "data/raw/flux_towers/FLX_BE-Lon_FLUXNET2015_FULLSET_DD_2004-2020_beta-3.csv",
        "data/raw/flux_towers/FLX_FR-Gri_FLUXNET2015_FULLSET_DD_2004-2020_beta-3.csv",
        "data/raw/flux_towers/ICOS_FR-EM2_FLUXNET_FLUXMET_DD_2017-2024_v1.3_r2.csv",
    ]
    missing_flux = [p for p in flux_files if not os.path.exists(os.path.join(BASE_DIR, p))]
    reg_path = os.path.join(BASE_DIR, "configs", "testbed_season_registry.json")
    missing_tb = []
    if not os.path.exists(reg_path):
        missing_tb.append("configs/testbed_season_registry.json")
    else:
        with open(reg_path, encoding="utf-8") as f:
            reg = json.load(f)
        for tb in reg["testbeds"]:
            for suffix in ("nasa_power_2005_2023.json", "modis_mod13q1_ndvi.json"):
                rel = f"data/raw/testbeds/{tb['testbed_id']}_{tb['slug']}_{suffix}"
                if not os.path.exists(os.path.join(BASE_DIR, rel)):
                    missing_tb.append(rel)

    if missing_flux or missing_tb:
        msgs = ["\n[reproduce_paper] MISSING PREREQUISITE RAW DATA FILES:"]
        if missing_flux:
            msgs.append(f"  - {len(missing_flux)}/4 flux-tower CSVs missing. Fetch them from Zenodo (10.5281/zenodo.24085324) with:")
            msgs.append("      python3 scripts/fetch_flux_tower_data.py")
        if missing_tb:
            msgs.append(f"  - {len(missing_tb)} raw NASA POWER/MODIS testbed files missing. Fetch them with:")
            msgs.append("      python3 scripts/fetch_real_testbed_observations.py")
        raise FileNotFoundError("\n".join(msgs))


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce Earth One Module 6 paper artifacts.")
    parser.add_argument(
        "--mode",
        choices=["quick", "full"],
        default="quick",
        help="Execution mode: 'quick' runs real empirical benchmarks, synthetic M1-M6 ablation, tests & checksums; 'full' additionally regenerates figures and OMML DOCX.",
    )
    args = parser.parse_args()

    check_prerequisites()
    py = sys.executable
    run_step("1. Real-Data 5-Testbed (10-Season) NASA POWER + MODIS LOSO/LOTO Benchmark", [py, "scripts/run_real_loso_loto_benchmark.py"])
    run_step("2. Real 4-Tower AmeriFlux/ICOS Empirical Flux Validation", [py, "scripts/run_event_validation.py"])
    run_step("3. Controlled Synthetic 20-Day Cloud-Occlusion Simulation (M1-M6)", [py, "scripts/run_ablation_benchmark.py"])

    if args.mode == "full":
        run_step("4. Regenerate 300-DPI Figures & Word (.docx) Submission Manuscripts", [py, "scripts/generate_figures.py"])
        run_step("5. Rebuild OMML Word (.docx) Deliverables", [py, "scripts/generate_docx.py"])

    run_step("6. Run Complete Automated Test Suite", [py, "-m", "unittest", "discover", "tests"])
    verify_manifest_checksums()
    print(f"\n[reproduce_paper] SUCCESS — Completed in --mode {args.mode}.")


if __name__ == "__main__":
    main()
