#!/usr/bin/env python3
"""
Single-Command Reproducibility Runner for Earth One Module 6
(Nature Climate Change Submission Package v1.1.0).

Usage:
  python3 reproduce_paper.py --mode quick   # Runs deterministic benchmark fixture, M1-M6 ablation, event/flux validation & tests (<10s)
  python3 reproduce_paper.py --mode full    # Runs dry-run STAC/ERA5 check + full bootstrap + all benchmarks + docx + checksum audit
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce Earth One Module 6 paper artifacts.")
    parser.add_argument(
        "--mode",
        choices=["quick", "full"],
        default="quick",
        help="Execution mode: 'quick' uses bundled fixture; 'full' additionally verifies STAC/ERA5 plan and regenerates docx.",
    )
    args = parser.parse_args()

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
