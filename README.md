# Regime-Dependent Performance of Land–Atmosphere Indicators for Agricultural Stress Detection

[![Target Journal: Agricultural and Forest Meteorology](https://img.shields.io/badge/Target%20Journal-Agricultural%20%26%20Forest%20Meteorology-blue.svg)](manuscript/AFM_Manuscript.md)
[![Tests](https://img.shields.io/badge/Unit%20Tests-Passing-success.svg)](tests/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Concept DOI](https://img.shields.io/badge/Concept%20DOI-10.5281%2Fzenodo.10842911-blue.svg)](https://doi.org/10.5281/zenodo.10842911)

**Author:** Shubham Sharma  
**Affiliation:** School of Studies in Environmental Science, Pandit Ravishankar Shukla University, Raipur, Chhattisgarh, India  
**Correspondence:** `ss677997@gmail.com`  
**Repository:** https://github.com/shubham-exe-web/module_6_agricultural_stress (release `v2.1.3`)

Reproducible biophysical modeling, eddy-covariance flux-tower evaluation, and real-data NASA POWER + MODIS `MOD13Q1` LOSO/LOTO codebase investigating when coupled land–atmosphere indicators improve agricultural stress detection and when irrigation or wet-spring regimes cause them to decouple.

---

## Verified Empirical Results (Single Source of Truth — `v2.1.3`)

### 1. Four-Tower Eddy-Covariance Cropland Validation (`outputs/event_level_and_independent_validation.json`)

Computed directly from four CC-BY-4.0 daily AmeriFlux/ICOS datasets (`US-Ne1`, `BE-Lon`, `FR-Gri`, `FR-EM2`; $n = 3{,}770$ QC active-canopy days across North America and Western Europe; Zenodo DOI [`10.5281/zenodo.24085324`](https://doi.org/10.5281/zenodo.24085324)) retrieved via `scripts/fetch_flux_tower_data.py`:

- **Modeled $\text{ET}_{a,\text{realized}}$ vs. Observed Tower $\text{ET}_{\text{obs}}$:** pooled $r_s = 0.698$ (10-day block 95% CI $0.656$ to $0.737$), $\text{RMSE} = 1.49\,\text{mm d}^{-1}$, $p = 0.001$ at all four sites.
- **Radiative $\Delta T_{s-a}$ vs. Sensible Heat Flux $H$:** pooled $r = 0.481$ ($0.421$ to $0.538$).
- **Radiative $\Delta T_{s-a}$ vs. Evaporative Fraction $EF$:** pooled $r_s = -0.439$ ($-0.502$ to $-0.375$).
- **Rainfed Root-Zone Storage $W(t)$ vs. $EF$:** pooled $r_s = 0.290$ ($0.180$ to $0.392$); in situ `SWC_F_MDS_1` tracking reaches $r_s = 0.707$ at `FR-EM2` and $r_s = 0.576$ at `BE-Lon`.

### 2. Real-Data 5-Testbed (10-Season) LOSO & LOTO Benchmark (`outputs/real_5testbed_loso_loto_benchmark.json`)

Computed directly from **34,695 real daily NASA POWER point records (2005–2023)** and **335 real ORNL DAAC MODIS Terra `MOD13Q1` $9 \times 9$ pixel NDVI scenes** (`data/raw/testbeds/`, pre-specified registry in `configs/testbed_season_registry.json`, held-out years strictly excluded from DOY climatologies):

| Model / Protocol | 10-Season Group AUROC | Pooled Daily AUROC (5-Testbed Cluster 95% CI) | Brier Score | Per-Testbed Findings |
| :--- | :---: | :---: | :---: | :--- |
| P30-Anom (30-day precip. anomaly) | 0.6800 | 0.6356 (0.366 to 0.855) | 0.2475 | Meteorological drought baseline |
| TCI (NASA POWER $T_s$) | 0.6400 | 0.5325 (0.307 to 0.736) | 0.3079 | Thermal skin-temperature baseline |
| VHI (MODIS + POWER) | 0.6000 | 0.6489 (0.443 to 0.827) | 0.2467 | Optical–thermal baseline |
| VCI (MODIS $9 \times 9$ NDVI) | 0.7000 | 0.6952 (0.488 to 0.853) | 0.2864 | Optical baseline (fold-excluded) |
| **Multimodal (LOSO, 10 folds)** | 0.6800 | 0.5576 (0.332 to 0.796) | 0.2739 | **TB-5 Nakuru: 0.987 vs. 0.859; TB-1 Nebraska: 0.701 vs. 0.670** |
| **Multimodal (LOTO, 5 folds)** | **0.7200** | 0.5964 (0.416 to 0.789) | 0.2612 | Decoupled in irrigated TB-2 (0.219) & wet-spring TB-3 (0.296) |

### 3. Controlled Synthetic 20-Day Cloud-Occlusion Simulation (`outputs/ablation_m1_m6_results.json`)

*Explicitly separated controlled synthetic simulation on 250 synthetic trajectories (`data/sample_quick_benchmark.npz`, `scripts/run_ablation_benchmark.py`):* continuous Kalman observability weighting (M5/M6) preserves cloud-occluded AUROC (0.9938 / 0.9947) and extends synthetic FAR-matched lead time to $+8.06 / +8.11\,\text{d}$ across 5/5 simulated regional blocks ($p = 0.0625$, Holm $p = 0.25$).

---

## Quickstart & Full Reproduction

```bash
# 1. Fetch CC-BY-4.0 daily AmeriFlux/ICOS flux-tower CSVs (Zenodo 10.5281/zenodo.24085324)
python3 scripts/fetch_flux_tower_data.py

# 2. Fetch NASA POWER (2005-2023) & ORNL DAAC MODIS MOD13Q1 scenes (cached in data/raw/testbeds/)
python3 scripts/fetch_real_testbed_observations.py

# 3. Run the complete empirical pipeline, automated test suite, and SHA-256 manifest verification
python3 reproduce_paper.py --mode quick

# 4. Run pytest with JUnit XML & text execution report
python3 -m pytest -v --junitxml=outputs/pytest_v2.1.3_report.xml | tee outputs/pytest_v2.1.3_report.txt
```

---

## Repository Structure

```text
module_6_agricultural_stress/
├── configs/            # Canonical testbed_season_registry.json & data_contract_v0_1.json
├── data/               # data_provenance_manifest.json (SHA-256) & raw NASA POWER/MODIS inputs
├── figures/            # 11 publication-grade 300-DPI empirical figures (Fig1-Fig5 & FigS1-FigS6)
├── manuscript/         # AFM_Manuscript, AFM_Highlights, AFM_Cover_Letter, Supplementary_Information (.md/.docx/.pdf)
├── outputs/            # Machine-readable JSON benchmarks & pytest v2.1.3 execution reports
├── scripts/            # Data retrieval, real LOSO/LOTO, 4-tower validation, synthetic ablation, figure & DOCX builders
├── src/earth_one_agri/ # Mass-conservative FAO-56 water balance, observability Kalman fusion, validation metrics
└── tests/              # Automated unit tests verifying physics, real-data LOSO/LOTO, flux towers, and checksums
```
