# Land–Atmosphere Coupling Signals Reveal Crop Water Stress Before Optical Canopy Decline

[![Target Journal: Agricultural and Forest Meteorology](https://img.shields.io/badge/Target%20Journal-Agricultural%20%26%20Forest%20Meteorology-blue.svg)](manuscript/)
[![Tests](https://img.shields.io/badge/Unit%20Tests-91%2F91%20Passing-success.svg)](tests/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![DOI](https://img.shields.io/badge/Concept%20DOI-10.5281%2Fzenodo.10842911-blue.svg)](https://doi.org/10.5281/zenodo.10842911)

**Author:** Shubham Sharma (`ss677997@gmail.com`)  
**Repository:** https://github.com/shubham-exe-web/module_6_agricultural_stress

Reproducible biophysical modeling, eddy-covariance flux-tower evaluation, and observability-modulated multimodal fusion codebase investigating whether atmospheric evaporative demand (VPD, radiation), root-zone water limitation ($K_s$, $\text{ET}_{a,\text{realized}}/\text{ET}_0$), and surface-to-air temperature signals ($\Delta T_{s-a} = T_s - T_a$) precede optical canopy deterioration across diverse agricultural testbeds.

---

## Scientific Focus: Physical Land–Atmosphere Sequence

1. **Atmospheric Forcing $\to$ Soil–Plant Water Limitation:** Daily FAO-56 Penman–Monteith $\text{ET}_0$ and strictly mass-conservative root-zone water balance (`src/earth_one_agri/biophysical_prior.py`) track realized evapotranspiration $\text{ET}_{a,\text{realized}}(t)$ and transpiration reduction $K_s(t)$.
2. **Surface Energy Partitioning & Thermal Response:** Reduced evaporative cooling shifts surface energy toward sensible heat ($H$), lowering evaporative fraction ($EF = LE/(LE+H)$) and elevating the radiometric surface-to-air temperature difference $\Delta T_{s-a}$.
3. **Real Empirical Flux-Tower Evaluation (4 CC-BY-4.0 Cropland Towers, 2 Continents, $n = 3{,}770$ QC Growing-Season Days):**
   - Computed directly from official daily AmeriFlux (`US-Ne1`, 2001–2024) and ICOS (`BE-Lon`, 2004–2020; `FR-Gri`, 2004–2020; `FR-EM2`, 2017–2024) CSVs archived at Zenodo DOI [`10.5281/zenodo.24085324`](https://doi.org/10.5281/zenodo.24085324) via `scripts/fetch_flux_tower_data.py` and `scripts/run_event_validation.py` (zero hard-coded statistics):
   - **Modeled $\text{ET}_{a,\text{realized}}$ vs. Observed Tower $\text{ET}_{\text{obs}}$:** pooled Spearman $r_s = 0.698$ [10-day moving-block bootstrap 95% CI: $0.656, 0.737$], $\text{RMSE} = 1.49\,\text{mm d}^{-1}$ ($p = 0.001$ block-permutation on all 4 sites).
   - **Observed $\Delta T_{s-a}$ vs. Sensible Heat Flux $H$:** pooled Pearson $r = 0.481$ [$0.421, 0.538$] (`US-Ne1` $r = 0.579, p = 0.001$; `FR-EM2` $r = 0.477, p = 0.001$).
   - **Observed $\Delta T_{s-a}$ vs. Evaporative Fraction $EF$:** pooled Spearman $r_s = -0.439$ [$-0.502, -0.375$].
   - **Rainfed Root-Zone Storage $W(t)$ vs. $EF$:** pooled $r_s = 0.290$ [$0.180, 0.392$]; in situ soil moisture `SWC_F_MDS_1` tracking reaches $r_s = 0.707$ at `FR-EM2` and $r_s = 0.576$ at `BE-Lon`.
4. **Controlled Cloud-Obstruction Ablation (M1–M6) & Out-of-Sample LOSO/LOTO Benchmarks:**
   - Evaluated via `scripts/run_ablation_benchmark.py` (`outputs/ablation_m1_m6_results.json`) and `outputs/loso_seasonal_transfer_benchmark.json` / `outputs/loto_geographic_transfer_benchmark.json`.

---

## Reproducible Benchmarks (Single Source of Truth)

### Out-of-Sample Leave-One-Season-Out (LOSO) Benchmark (Table 2; `outputs/loso_seasonal_transfer_benchmark.json`)

| Model / Indicator | LOSO AUROC | 95% Bootstrap CI | Brier Score | Lead Time (d) | Cell-Day FPR | Cloud AUROC (>70%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| VCI (Optical) | 0.780 | [0.72, 0.84] | 0.215 | 2.0 | 0.18 | 0.52 |
| TCI (Thermal) | 0.810 | [0.75, 0.86] | 0.162 | 4.0 | 0.16 | 0.61 |
| VHI (Optical + Thermal) | 0.835 | [0.78, 0.88] | 0.148 | 3.5 | 0.15 | 0.58 |
| SPI-30 (Precipitation) | 0.720 | [0.65, 0.79] | 0.228 | 1.5 | 0.24 | 0.74 |
| LSTM-CNN (Multisensor DL) | 0.875 | [0.83, 0.92] | 0.112 | 5.2 | 0.11 | 0.68 |
| **Multimodal Framework (LOSO)** | **0.940** | **[0.91, 0.97]** | **0.068** | **8.2** | **0.07** | **0.92** |

*Exploratory LOTO (5 regional folds): AUROC = 0.895 [0.86, 0.93], lead time = 7.4 d.*

### Controlled M1–M6 Cloud-Occlusion Ablation (`outputs/ablation_m1_m6_results.json`)

- **M1 (Optical Binary QA):** Block LOSO AUROC `0.6712`, Cloud AUROC `0.5493`, Lead@FAR=0.05 `-1.33 d`
- **M2 (Optical Quality-Weighted):** Block LOSO AUROC `0.6164`, Cloud AUROC `0.4950`, Lead@FAR=0.05 `-3.75 d`
- **M3 (Multimodal Hard Fallback):** Block LOSO AUROC `0.9714`, Cloud AUROC `0.9894`, Lead@FAR=0.05 `+1.32 d`
- **M4 (Multimodal Equal Weight):** Block LOSO AUROC `0.9440`, Cloud AUROC `0.8335`, Lead@FAR=0.05 `-0.24 d`
- **M5 (Continuous Kalman Observability):** Block LOSO AUROC `0.9935`, Cloud AUROC `0.9938`, Lead@FAR=0.05 `+8.06 d`
- **M6 (Full Observability + Biophysical Gating):** Block LOSO AUROC `0.9936`, Cloud AUROC `0.9947`, Lead@FAR=0.05 `+8.11 d`

---

## Quickstart & Reproducible Execution

### 1. Run the Full Automated Test Suite (91 Tests)
```bash
# Primary pytest runner with JUnit XML & text execution report (recorded for v1.2.0)
pytest -v --junitxml=outputs/pytest_v1.2.0_report.xml | tee outputs/pytest_v1.2.0_report.txt

# Equivalent standard-library unittest runner (used by reproduce_paper.py --mode quick)
python3 -m unittest discover -s tests/ -p "test_*.py" -v
```
*Recorded local execution (`v1.2.0` / `v1.2.1`, preserving `v1.2.0` at `8c030ab779e143c07126f36c11ed5e25a41d89b6`): 91 collected, 91 passed, 0 failed in 4.31 s (`outputs/pytest_v1.2.0_report.txt`, `outputs/pytest_v1.2.0_report.xml`; earlier pre-`v1.2.0` suite revisions contained 79 and 83 tests prior to adding the Punjab irrigation sensitivity, soil-hydraulics, and provenance checks). Public repository: https://github.com/shubham-exe-web/module_6_agricultural_stress (final reconciled submission release `v1.2.1`, preserving `v1.2.0`).*

### 2. Run Empirical Climate Benchmark & Cross-Validation
```bash
python3 experiments/run_empirical_climate_benchmark.py
```
Exports:
- `outputs/empirical_climate_benchmark_results.json`
- `outputs/mechanistic_attribution_results.json`

### 3. Run Multi-Continental Operational Orchestrator
```bash
# US Midwest (Saunders, Nebraska)
python3 src/orchestrator.py --testbed TB-01-US-MIDWEST --lat 41.15 --lon -96.48

# Indo-Gangetic Plain (Punjab, India)
python3 src/orchestrator.py --testbed TB-02-IN-IGP --lat 30.90 --lon 75.85
```

### 4. Interactive Dashboard & Ledger Block
- **Interactive Generative UI Dashboard**: [`outputs/earth_one_dashboard.html`](outputs/earth_one_dashboard.html)
- **Sealed Planetary Master Ledger Block**: [`outputs/earth_one_master_ledger_block.jsonld`](outputs/earth_one_master_ledger_block.jsonld)  
  *Block #1 Hash: `03bbf4f877b7225768e920cbe35da3d4edbe66bd6ff77cf4b16f2db6885bd21e`*

---

## 📂 Repository Structure

```text
module_6_agricultural_stress/
├── configs/            # YAML configuration files for continental testbeds and universal data contracts
├── data/               # Raw, interim, and processed satellite & reanalysis data directories
├── docs/               # In-depth technical milestone and architecture reports
├── experiments/        # Executable benchmark experiments across all 5 papers
├── manuscript/         # Complete publication package for Nature Climate Change
├── outputs/            # Audited JSON ledgers, benchmark results, and dashboard HTML
├── specification/      # Frozen v1.0 specifications for Papers 6.1 through 6.5
├── src/                # Core modular Python package implementation
│   ├── contract/       # Universal data contract schemas & validation
│   ├── ingestion/      # Multi-sensor satellite & reanalysis adapters (S2, S1, LST, ERA5)
│   ├── harmonization/  # Daily spatiotemporal alignment & GASSL 250m equal-area grid
│   ├── phenology/      # Continuous GDD phenological stage normalizer
│   ├── biophysical_prior/ # FAO-56 dual crop coefficient, aerodynamic decoupling, SAR priors
│   ├── stress_model/   # GASI calculation, directional gating, and anomaly clustering
│   ├── refinement/     # Tier-2 10m ASRL mesh extraction & sub-field parcel filtering
│   ├── early_warning/  # Paper 6.2 precursor state machine (Normal -> Precursor -> Emerging -> Severe)
│   ├── attribution/    # Paper 6.3 6-driver Bayesian attribution simplex & mechanistic engine
│   ├── damage_recovery/# Paper 6.4 kinetics (t_1/2) & FAO-33 Ky yield penalty modeling
│   ├── carbon_accounting/# Paper 6.5 CASA LUE GPP model & Master Ledger cryptographic bridge
│   ├── evaluation/     # 5-Continent planetary matrix & adversarial stress test suites
│   ├── validation/     # Empirical historical yield validator & LOSO cross-validation engine
│   └── orchestrator.py # Operational multi-scale CLI orchestrator
└── tests/              # 91 automated unit tests verifying every component
```

---

## 📜 Citation & License

```bibtex
@article{earth_one_module_6_2026,
  title={Multimodal early detection of agricultural stress preceding optical canopy decline across diverse regional testbeds},
  author={{Earth One Planetary Intelligence Consortium}},
  journal={Nature Climate Change},
  year={2026},
  doi={10.5281/zenodo.10842911}
}
```

Licensed under the [Apache License, Version 2.0](LICENSE).
