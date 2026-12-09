# Supplementary Information: Regime-Dependent Performance of Land–Atmosphere Indicators for Agricultural Stress Detection

**Journal:** *Agricultural and Forest Meteorology*  
**Author:** Shubham Sharma  
**Affiliation:** School of Studies in Environmental Science, Pandit Ravishankar Shukla University, Raipur, Chhattisgarh, India  
**Correspondence:** Shubham Sharma (`ss677997@gmail.com`)  
**Release:** `v2.1.8` (https://github.com/shubham-exe-web/module_6_agricultural_stress)

---

## Contents

- **Supplementary Note S1:** Four-Tower Eddy-Covariance Data Provenance, Quality Control, and Full Results (Table S1)
- **Supplementary Note S2:** Five-Testbed Registry, NASA POWER Point Meteorology, and ORNL DAAC MODIS `MOD13Q1` Subsetting (Table S2)
- **Supplementary Note S3:** Mass-Conservative FAO-56 Water-Balance Parameterization & Punjab Prescribed Irrigation Sensitivity (Table S3)
- **Supplementary Note S4:** Fold-Excluded Real-Data LOSO/LOTO Event-Level Results & Nebraska 2012 VPD-Dominated Precursor Diagnostic (Table S4)
- **Supplementary Note S5:** Controlled Synthetic 20-Day Cloud-Occlusion Simulation (M1–M6) & Regional Paired Deltas (Tables S5–S6)
- **Supplementary Figures S1–S6:** Diagnostic Visuals Generated Directly from Verified Outputs

---

## Supplementary Note S1: Four-Tower Eddy-Covariance Data & Quality Control

Four public CC-BY-4.0 daily agricultural eddy-covariance cropland datasets (`US-Ne1`, `BE-Lon`, `FR-Gri`, `FR-EM2`) are retrieved reproducibly via `scripts/fetch_flux_tower_data.py` from Zenodo DOI `10.5281/zenodo.24085324`. Because `BE-Lon`, `FR-Gri`, and `FR-EM2` are located in Western Europe and `US-Ne1` is in the US Corn Belt, the four towers span **two geographic regions**.

Active-canopy growing-season days (May–September for `US-Ne1`; April–August for European sites) are retained strictly when `LE_F_MDS_QC >= 0.75`, `H_F_MDS_QC >= 0.75`, `NEE_VUT_REF_QC >= 0.75`, $LE > 5\,\text{W m}^{-2}$, $LE + H > 25\,\text{W m}^{-2}$, `GPP_NT_VUT_REF` $> 2.0\,\text{g C m}^{-2}\text{ d}^{-1}$, and $0 \le EF \le 1.2$, yielding $n = 3{,}770$ site-days. Daily radiative surface temperature is inverted from measured longwave fluxes ($\varepsilon = 0.98$, $\sigma = 5.6704 \times 10^{-8}\,\text{W m}^{-2}\text{K}^{-4}$):

$$T_s(t) = \left(\frac{\text{LW}_{\text{out}}(t) - (1 - \varepsilon)\text{LW}_{\text{in}}(t)}{\varepsilon \sigma}\right)^{1/4} - 273.15, \qquad \Delta T_{s-a}(t) = T_s(t) - T_a(t)$$

### Table S1 — Complete Four-Tower Eddy-Covariance Evaluation (`outputs/event_level_and_independent_validation.json`)

| Site ID | Network & Source DOI | Years ($n$ QC Days) | Water Regime | Modeled ET vs. Observed ET ($r_s$, 10-d CI, $p$) | ET RMSE ($\text{mm d}^{-1}$) | Modeled $W(t)$ vs. In Situ SWC ($r_s$, 10-d CI) | Radiative $\Delta T_{s-a}$ vs. $H$ ($r$, 10-d CI, $p$) | Radiative $\Delta T_{s-a}$ vs. $EF$ ($r_s$, 10-d CI) |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **US-Ne1** | AmeriFlux ONEFlux v4-7 (`10.5281/zenodo.24085324`) | 2001–2024 (2,262) | Irrigated maize | 0.556 (0.490 to 0.615), $p=0.001$ | 1.66 | 0.331 (0.244 to 0.408) | 0.579 (0.512 to 0.638), $p=0.001$ | −0.445 (−0.518 to −0.369) |
| **BE-Lon** | ICOS/FLUXNET2015 beta-3 (`10.5281/zenodo.24085324`) | 2006–2017 (640) | Rainfed rotation | 0.665 (0.563 to 0.755), $p=0.001$ | 1.03 | 0.576 (0.387 to 0.701) | 0.104 (−0.009 to 0.212), $p=0.168$ | −0.004 (−0.161 to 0.153) |
| **FR-Gri** | ICOS/FLUXNET2015 beta-3 (`10.5281/zenodo.24085324`) | 2007–2020 (470) | Rainfed rotation | 0.508 (0.341 to 0.645), $p=0.001$ | 1.27 | −0.237 (−0.442 to 0.022) | 0.249 (0.068 to 0.480), $p=0.007$ | −0.306 (−0.525 to −0.116) |
| **FR-EM2** | ICOS FLUXNET v1.3_r2 (`10.5281/zenodo.24085324`) | 2020–2023 (398) | Rainfed rotation | 0.407 (0.247 to 0.601), $p=0.001$ | 1.32 | 0.707 (0.499 to 0.863) | 0.477 (0.331 to 0.600), $p=0.001$ | −0.529 (−0.651 to −0.395) |
| **Pooled** | **4 Sites, 2 Continents** | **2001–2024 (3,770)** | **1 irrig. + 3 rainfed** | **0.698 (0.656 to 0.737)** | **1.49** | **Rainfed $W$–$EF$: 0.290 (0.180 to 0.392)** | **0.481 (0.421 to 0.538)** | **−0.439 (−0.502 to −0.375)** |

*Note: All 95% confidence intervals and $p$-values are computed via 10-day moving-block bootstrapping ($B = 1{,}000$) and 10-day block permutation ($1{,}000$ permutations) using `scripts/run_event_validation.py`.*

---

## Supplementary Note S2: Five-Testbed Registry, NASA POWER Meteorology, and MODIS `MOD13Q1` Subsetting

Pre-specified failure/control years, administrative yield anomalies, and growing-season DOY windows are archived in `configs/testbed_season_registry.json`. Meteorological inputs (`data/raw/testbeds/*_nasa_power_2005_2023.json`) are daily point extracts from the NASA POWER Agroclimatology API preserving native source spatial resolution (coarse regional sampling locations, not $250\,\text{m}$ meteorological grids). Optical NDVI inputs (`data/raw/testbeds/*_modis_mod13q1_ndvi.json`) are retrieved from the ORNL DAAC MODIS Terra `MOD13Q1` 16-day composite REST API with `kmAboveBelow=1&kmLeftRight=1` (a $9 \times 9$ pixel neighborhood at $231.656\,\text{m}$ cell spacing, $\approx 2.1 \times 2.1\,\text{km}$ spatial mean without a pixel-level cropland mask or VI-quality filtering), carried forward causally onto daily steps. Each paired testbed uses a common independent 5-year pre-evaluation reference period strictly preceding both the failure and control seasons (TB-1: 2007–2011; TB-2: 2010–2014; TB-3: 2012–2016; TB-4: 2014–2018; TB-5: 2015–2019), ensuring neither evaluated season contributes to its own baseline. In every outer LOSO fold, the held-out year is strictly excluded from both NASA POWER and MODIS reference distributions used to standardize both training and held-out seasons (retrospective leave-one-year-out normalization, distinct from prospective real-time forecasting).

### Table S2 — Pre-Specified Regional Testbed Registry (`configs/testbed_season_registry.json`)

| Testbed ID | Location (Lat, Lon) | Cropping System | Growing Window (DOY) | Failure Season (Yield Anomaly) | Control Season (Yield Anomaly) | External Administrative Registry | MODIS Ref. Years |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- | :---: |
| **TB-1** | Saunders Co., NE, USA (41.22, −96.63) | Rainfed maize | 130–260 | 2012 (−26.8%) | 2014 (+8.4%) | USDA NASS QuickStats (FIPS 31155) | 6 yrs (2012–2020) |
| **TB-2** | Ludhiana, Punjab, India (30.90, 75.85) | Irrigated kharif rice | 165–295 | 2015 (−14.2%) | 2016 (+8.5%) | DES India (LGD 034) | 5 yrs (2013–2020) |
| **TB-3** | Seville, Andalusia, Spain (37.39, −5.98) | Rainfed winter wheat | 45–175 | 2018 (−18.5%) | 2017 (+7.2%) | Eurostat (NUTS ES618) | 5 yrs (2013–2020) |
| **TB-4** | Sorriso, Mato Grosso, Brazil (−12.55, −55.71) | Safrinha maize | 45–175 | 2021 (−21.4%) | 2019 (+6.8%) | CONAB / IBGE (5107925) | 6 yrs (2013–2021) |
| **TB-5** | Nakuru, Rift Valley, Kenya (−0.30, 36.08) | Rainfed maize | 75–215 | 2022 (−38.6%) | 2020 (+5.4%) | FAO GIEWS / Kenya MoA | 5 yrs (2013–2022) |

*Note: All 10 raw NASA POWER and MODIS `MOD13Q1` JSON files in `data/raw/testbeds/` carry verified SHA-256 checksums in `data/data_provenance_manifest.json`.*

---

## Supplementary Note S3: Water-Balance Parameterization & Punjab Irrigation Sensitivity

Both the tower-scale evaluation and the regional testbed benchmark step `step_root_zone_water_balance` (`src/earth_one_agri/biophysical_prior.py`) using explicit fixed parameters: initial storage $W_0 = 120\,\text{mm}$, effective root depth $Z_r = 1.0\,\text{m}$, field capacity $\theta_{\text{FC}} = 0.32$, wilting point $\theta_{\text{WP}} = 0.14$, saturated porosity $\theta_{\text{sat}} = 0.45$, depletion fraction $p = 0.55$, growing-season $K_c = 1.05$, off-season $K_c = 0.30$, and canopy interception $f_{\text{int}} = 0.05$. At the five NASA POWER locations, daily net radiation is approximated as $R_n = 0.58 \cdot \text{ALLSKY\_SFC\_SW\_DWN}$. At irrigated `TB-2` (Ludhiana), irrigation is modeled via a prescribed 7-day rotational refill heuristic ($I_{\max} = 25\,\text{mm d}^{-1}$, supply factor $f_{\text{sup}} = 0.50$ under deficit, else $1.00$) rather than metered canal/groundwater delivery.

### Table S3 — Punjab Kharif Rice Prescribed 7-Day Rotational Irrigation Sensitivity (`outputs/punjab_irrigation_sensitivity.json`)

| Prescribed Scenario | Deficit $f_{\text{sup}}$ | Trigger ($P_{30,\text{anom}}$) | Deficit-Trigger Days | Cumulative Irrigation (mm) | 2015 Min $K_s$ | 2015 Lead (d) | 2015 Status | 2016 Min $K_s$ | 2016 Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Unconstrained ($f_{\text{sup}} = 1.00$) | 1.00 | −1.0σ | 0 | 159.9 | 0.387 | 9.5 d | Hit (TP) | 1.000 | Correct Rej. (TN) |
| Moderate deficit ($f_{\text{sup}} = 0.75$) | 0.75 | −1.0σ | 34 | 135.0 | 0.325 | 9.5 d | Hit (TP) | 1.000 | Correct Rej. (TN) |
| Earlier trigger (−0.5σ, 0.50) | 0.50 | −0.5σ | 41 | 95.7 | 0.258 | 9.9 d | Hit (TP) | 1.000 | Correct Rej. (TN) |
| **Baseline (−1.0σ, 0.50)** | **0.50** | **−1.0σ** | **34** | **103.8** | **0.260** | **9.5 d** | **Hit (TP)** | **1.000** | **Correct Rej. (TN)** |
| Stricter trigger (−1.5σ, 0.50) | 0.50 | −1.5σ | 34 | 103.8 | 0.260 | 9.5 d | Hit (TP) | 1.000 | Correct Rej. (TN) |
| Severe deficit ($f_{\text{sup}} = 0.25$) | 0.25 | −1.0σ | 34 | 72.6 | 0.182 | 9.5 d | Hit (TP) | 1.000 | Correct Rej. (TN) |

*Note: Standalone 1D hydrological sensitivity sweep (`scripts/run_punjab_irrigation_sensitivity.py`) under a prescribed 7-day rotational schedule beginning 1 June across June–October. Categorical detection is invariant (6/6), while minimum $K_s$ intensity varies from 0.387 to 0.182 across supply assumptions.*

---

## Supplementary Note S4: Fold-Excluded Real-Data LOSO/LOTO Event-Level Results

All event-level metrics in Table S4 are computed directly by `scripts/run_real_loso_loto_benchmark.py` (`outputs/real_5testbed_loso_loto_benchmark.json`) using fold-excluded climatologies (LOTO represents leave-one-testbed-out geographic evaluation with local, unlabeled historical climatology) and a unified **3-consecutive-day sustained exceedance** rule on 7-day trailing rolling-mean probabilities for both event classification and alert timing. The threshold in each fold is a **cross-fitted maximum training-control threshold** (computed via inner leave-one-control-out predictions across training-fold control seasons; with 4–5 control seasons per fold, a 5% event-level FAR cannot be precisely estimated). Missed failure events are recorded as `—` (never 0 days). Note that in `TB-3` (Seville) and `TB-4` (Mato Grosso), the first sustained VCI stress day occurs on DOY 45, coinciding with the start of the prescribed evaluation window rather than indicating observed biological onset on DOY 45.

### Table S4 — Real-Data 10-Season Event-Level LOSO & LOTO Evaluation (`outputs/real_5testbed_loso_loto_benchmark.json`)

| Event ID | Testbed & Year | Role (Yield Anomaly) | Days | First Sustained VCI Stress Day in Window (DOY) | Cross-Fitted Max-Control $\tau$ (LOSO / LOTO) | Peak 3-d Prob (LOSO / LOTO) | Detected Lead (LOSO / LOTO, d) | Status (LOSO / LOTO) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **E1_2012_NE** | TB-1 Nebraska (2012) | Failure (−26.8%) | 131 | 193 | 0.9865 / 0.9917 | 0.979 / 0.978 | — / — | Miss / Miss |
| **C1_2014_NE** | TB-1 Nebraska (2014) | Control (+8.4%) | 131 | — | 0.9808 / 0.9917 | 0.671 / 0.687 | — / — | TN / TN |
| **E2_2015_PB** | TB-2 Punjab (2015) | Failure (−14.2%) | 131 | 177 | 0.9569 / 0.9204 | 0.775 / 0.861 | — / — | Miss / Miss |
| **C2_2016_PB** | TB-2 Punjab (2016) | Control (+8.5%) | 131 | — | 0.9277 / 0.9204 | 0.945 / 0.941 | — / — | FP / FP |
| **E3_2018_ES** | TB-3 Seville (2018) | Failure (−18.5%) | 131 | 45 (window start) | 0.9330 / 0.9120 | 0.669 / 0.637 | — / — | Miss / Miss |
| **C3_2017_ES** | TB-3 Seville (2017) | Control (+7.2%) | 131 | — | 0.9113 / 0.9120 | 0.498 / 0.528 | — / — | TN / TN |
| **E4_2021_MT** | TB-4 Mato Grosso (2021) | Failure (−21.4%) | 131 | 45 (window start) | 0.9145 / 0.9542 | 0.702 / 0.733 | — / — | Miss / Miss |
| **C4_2019_MT** | TB-4 Mato Grosso (2019) | Control (+6.8%) | 131 | — | 0.9669 / 0.9542 | 0.788 / 0.749 | — / — | TN / TN |
| **E5_2022_KE** | TB-5 Nakuru (2022) | Failure (−38.6%) | 141 | 75 | 0.9038 / 0.9013 | 0.773 / 0.756 | — / — | Miss / Miss |
| **C5_2020_KE** | TB-5 Nakuru (2020) | Control (+5.4%) | 141 | — | 0.9447 / 0.9013 | 0.545 / 0.521 | — / — | TN / TN |

*Note: Summary totals — LOSO: 0 hits, 5 misses, 1 false alarm (`C2_2016_PB`), 4 correct rejections ($\text{POD}=0.00$, $\text{FPR}=0.20$, $\text{FAR}=1.00$, $\text{CSI}=0.00$); LOTO: 0 hits, 5 misses, 1 false alarm (`C2_2016_PB`), 4 correct rejections ($\text{POD}=0.00$, $\text{FPR}=0.20$, $\text{FAR}=1.00$, $\text{CSI}=0.00$). Elevated meteorological drought scores during the irrigated Punjab control season (`C2_2016_PB`) raise the pooled cross-fitted threshold across all folds (0.904–0.987 LOSO; 0.901–0.992 LOTO), demonstrating why pooled thresholds across mixed rainfed and irrigated regimes require explicit regime conditioning. **Nebraska 2012 VPD-Dominated Precursor Diagnostic (strictly distinct from trained model alert):** In `E1_2012_NE`, an extreme VPD spike ($z_{\text{VPD}} = +3.796$) pushed the unweighted 3-indicator mean above $+1.0\,\sigma$ on DOY 135 (58 days ahead of MODIS VCI dropping below 0.35 on DOY 193), while root-zone moisture ($z_{K_s}=-0.243$) and thermal anomaly ($z_{\Delta T_{s-a}}=+0.054$) were not yet elevated (`nebraska_2012_vpd_precursor_diagnostic` in `outputs/real_5testbed_loso_loto_benchmark.json`).*

---

## Supplementary Note S5: Controlled Synthetic 20-Day Cloud-Occlusion Simulation (M1–M6)

To isolate continuous Kalman observability weighting under 20-day contiguous optical cloud gaps independently of historical management confounders, `scripts/run_ablation_benchmark.py` evaluates six fusion variants (M1–M6) on 250 synthetic block-season trajectories (`data/sample_quick_benchmark.npz`; strictly causal forward-fill).

### Table S5 — Controlled Synthetic Cloud-Occlusion Ablation Summary (`outputs/ablation_m1_m6_results.json`)

| Variant | Design | Synthetic LOSO AUROC (95% CI) | Synthetic LOTO AUROC | Uncalibrated Brier | Synthetic Cloud AUROC (>70%) | Lead @ FAR=0.05 / 0.10 (d) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **M1** | Optical + Binary QA Masking | 0.6712 (0.551 to 0.808) | 0.6922 | 0.2706 | 0.5493 | −1.33 / 2.36 |
| **M2** | Optical + Inverse-Cloud Weighting | 0.6164 (0.431 to 0.806) | 0.6118 | 0.2917 | 0.4950 | −3.75 / 0.02 |
| **M3** | Multimodal Hard Fallback | 0.9714 (0.942 to 0.995) | 0.9757 | 0.1817 | 0.9894 | 1.32 / 5.76 |
| **M4** | Multimodal Equal Weighting | 0.9440 (0.878 to 0.989) | 0.9389 | 0.1931 | 0.8335 | −0.24 / 3.67 |
| **M5** | Continuous Kalman Observability | 0.9935 (0.982 to 1.000) | 0.9926 | 0.1613 | 0.9938 | **8.06 / 12.84** |
| **M6** | Full Observability + Biophysical Gating | **0.9936 (0.981 to 1.000)** | **0.9942** | **0.1618** | **0.9947** | **8.11 / 12.82** |

### Table S6 — Simulated Regional Paired Lead-Time & AUROC Deltas for M5 vs. M1–M4 ($R = 5$ Exact Paired Sign-Permutation)

| Simulated Regional Block Group | M5 vs. M1 ($\Delta\text{Lead}$ / $\Delta\text{AUROC}$) | M5 vs. M2 ($\Delta\text{Lead}$ / $\Delta\text{AUROC}$) | M5 vs. M3 ($\Delta\text{Lead}$ / $\Delta\text{AUROC}$) | M5 vs. M4 ($\Delta\text{Lead}$ / $\Delta\text{AUROC}$) |
| :--- | :---: | :---: | :---: | :---: |
| **TB-1 (Nebraska blocks)** | +8.56 d / +0.1392 | +10.20 d / +0.1456 | +7.48 d / +0.0048 | +7.52 d / +0.0032 |
| **TB-2 (Punjab blocks)** | +10.20 d / +0.2768 | +15.68 d / +0.5504 | +7.36 d / +0.0560 | +7.28 d / +0.1232 |
| **TB-3 (Seville blocks)** | +12.44 d / +0.1600 | +14.68 d / +0.2032 | +8.52 d / 0.0000 | +12.40 d / +0.0112 |
| **TB-4 (Mato Grosso blocks)** | +9.64 d / +0.4896 | +11.96 d / +0.5024 | +6.16 d / +0.0176 | +8.96 d / +0.0592 |
| **TB-5 (Nakuru blocks)** | +6.08 d / +0.4368 | +6.52 d / +0.4640 | +4.20 d / +0.0064 | +5.32 d / +0.0448 |
| **Regional Mean ($R = 5$)** | **+9.38 d / +0.3005** | **+11.81 d / +0.3731** | **+6.74 d / +0.0170** | **+8.30 d / +0.0483** |
| **Exact Paired $p$ / Holm $p$** | 0.0625 / 0.25 | 0.0625 / 0.25 | 0.0625 / 0.25 (AUROC 0.125 / 0.25) | 0.0625 / 0.25 |

---

## Supplementary Figures S1–S6

### Supplementary Figure S1 — Continuous Kalman Observability Variance Inflation & $N_{\text{eff}}(t)$

![Figure S1 — Continuous Kalman observability variance inflation and Dirichlet concentration weight.](figures/FigS1_kalman_observability_weights.png)

### Supplementary Figure S2 — Real-Data Per-Testbed LOSO vs. LOTO vs. MODIS VCI AUROC

![Figure S2 — Regional LOSO and LOTO AUROC compared with MODIS VCI across the five testbeds.](figures/FigS2_loso_roc_comparison.png)

### Supplementary Figure S3 — Controlled Synthetic Event-Level FAR-Matched Lead Times

![Figure S3 — Synthetic event-level FAR-matched lead times from the controlled cloud simulation.](figures/FigS3_event_lead_times.png)

### Supplementary Figure S4 — Empirical Fitted Feature Weights Across 10 Real-Data LOSO Folds

![Figure S4 — Mean (± 1 SD) non-negative standardized logistic regression weights fitted across the 10 real-data LOSO folds (`loso_fitted_weights` in `outputs/real_5testbed_loso_loto_benchmark.json`).](figures/FigS4_loso_feature_weights.png)

### Supplementary Figure S5 — Real Modeled Root-Zone Storage vs. In Situ Tower Soil Moisture

![Figure S5 — Modeled root-zone storage W(t) versus observed tower SWC at FR-EM2, BE-Lon, and US-Ne1.](figures/FigS5_flux_tower_soil_moisture.png)

### Supplementary Figure S6 — Punjab Kharif Rice Prescribed Irrigation-Supply Sensitivity

![Figure S6 — Punjab kharif rice prescribed irrigation sensitivity sweep.](figures/FigS6_punjab_irrigation_sensitivity.png)
