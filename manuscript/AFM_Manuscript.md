# Regime-dependent performance of land–atmosphere indicators for agricultural stress detection

**Author:** Shubham Sharma  
**Affiliation:** School of Studies in Environmental Science, Pandit Ravishankar Shukla University, Raipur, Chhattisgarh, India  
**Corresponding Author:** Shubham Sharma (`ss677997@gmail.com`)  
**Target Journal:** *Agricultural and Forest Meteorology*

---

## Abstract

Operational crop stress monitoring relies heavily on optical vegetation indices that detect canopy deterioration only after chlorophyll breakdown progresses. Here, we investigate when coupled land–atmosphere indicators—atmospheric evaporative demand, root-zone water balance, surface energy partitioning, and radiometric surface-to-air temperature difference ($\Delta T_{s-a} = T_s - T_a$)—improve agricultural stress detection, and when irrigation or non-drought conditions decouple these signals. We couple a strictly mass-conservative FAO-56 Penman–Monteith root-zone water balance ($K_s$, realized evapotranspiration $\text{ET}_{a,\text{realized}}$) with $\Delta T_{s-a}$ and optical NDVI across two reproducible empirical tiers: (i) four public CC-BY-4.0 eddy-covariance cropland towers across North America and Western Europe (`US-Ne1`, `BE-Lon`, `FR-Gri`, `FR-EM2`; $n = 3{,}770$ quality-controlled growing-season days), and (ii) five regional sampling locations (10 historical seasons; $n = 1{,}330$ daily observations) evaluated from real NASA POWER agroclimatology (2005–2023) and ORNL DAAC MODIS Terra `MOD13Q1` $9 \times 9$ pixel NDVI subsets using fold-excluded climatologies and genuine out-of-sample leave-one-season-out (LOSO) and leave-one-testbed-out (LOTO) training. Across the four towers, modeled $\text{ET}_{a,\text{realized}}$ tracked observed evapotranspiration (pooled Spearman $r_s = 0.698$, 10-day block CI $0.656$ to $0.737$, $\text{RMSE} = 1.49\,\text{mm d}^{-1}$; $p = 0.001$ at all sites), while radiative $\Delta T_{s-a}$ correlated positively with sensible heat ($r = 0.481$) and negatively with evaporative fraction ($r_s = -0.439$). Within the two paired rainfed-drought testbeds, multimodal predictions showed higher within-testbed daily AUROC than MODIS VCI (Nakuru 2022: 0.984 vs. 0.859; Nebraska 2012: 0.702 vs. 0.670) and achieved an exploratory 10-season group-level LOTO AUROC of 0.720, but decoupled under irrigated rice (Punjab 2015) and wet-spring anomalies (Seville 2018), yielding pooled daily AUROC of 0.546 (LOSO) and 0.596 (LOTO). However, the sustained event-alert protocol detected none of the five failure seasons in either LOSO or LOTO, highlighting the distinction between daily score discrimination and reliable event-level detection. A separate controlled synthetic cloud-occlusion simulation (M1–M6) isolates continuous Kalman observability weighting under 20-day cloud gaps.

**Keywords:** vapor pressure deficit; evapotranspiration; soil moisture; surface energy balance; crop water stress; land–atmosphere interactions

---

## 1. Introduction

Agricultural production is tightly coupled to land–atmosphere exchanges of water, energy, and carbon (Lobell et al., 2011; Ortiz-Bobea et al., 2021). Intensifying vapor pressure deficit (VPD), compound heat–drought extremes, and rapid-onset flash droughts accelerate root-zone soil moisture depletion during crop reproductive stages (Seneviratne et al., 2012; Christian et al., 2019). Yet operational agricultural monitoring still relies primarily on satellite optical vegetation indices such as NDVI and the Vegetation Condition Index (VCI), which respond mainly after pigment degradation and structural canopy decline occur (Kogan, 1995; Tucker et al., 2005; Zeng et al., 2022).

In water-limited rainfed croplands, crop stress follows a well-established physical cascade (Fig. 1a). Elevated atmospheric evaporative demand—driven by VPD, incoming radiation, air temperature ($T_a$), and wind speed—raises reference evapotranspiration ($\text{ET}_0$; Allen et al., 1998). When root-zone plant-available water $W(t)$ falls below the readily available threshold $(1 - p)W_{\text{cap}}$, transpiration becomes water-limited ($K_s(t) < 1$), lowering realized evapotranspiration ($\text{ET}_{a,\text{realized}}$). Surface energy conservation then shifts turbulent partitioning from latent heat ($LE$) toward sensible heat ($H$), reducing evaporative fraction ($EF = LE/(LE+H)$) and raising the radiometric surface-to-air temperature difference ($\Delta T_{s-a} = T_s - T_a$; Anderson et al., 2011; Hain et al., 2011). Because radiometric $T_s$ integrates foliage and exposed soil across coarse footprints, $\Delta T_{s-a}$ is a composite surface energy-balance indicator shaped by fractional cover, emissivity, radiation, and wind rather than a direct measurement of leaf temperature or stomatal closure.

Crucially, however, real agricultural landscapes are not uniformly rainfed or drought-limited: active irrigation buffers root-zone depletion, multi-crop rotations alter canopy structure, and non-drought weather anomalies (such as cold, wet springs) can depress yields without water deficit. This study therefore asks: **When do coupled land–atmosphere indicators improve crop stress detection before optical canopy decline, and when do management and hydroclimatic regimes cause them to decouple?** To answer this transparently, every tower-scale and regional historical result is computed directly from archived public observations (AmeriFlux/ICOS flux towers, NASA POWER agroclimatology, and ORNL DAAC MODIS `MOD13Q1` NDVI) using fold-excluded climatologies, while a six-variant cloud-occlusion ablation (M1–M6) is explicitly separated as a controlled synthetic simulation.

![Figure 1. (a) Physical land–atmosphere coupling pathway linking atmospheric demand, root-zone water limitation, surface energy partitioning, radiometric and optical signals, and crop stress detection. (b) Locations of the five NASA POWER / MODIS regional sampling testbeds (squares) and four CC-BY-4.0 eddy-covariance cropland towers across two continents (triangles).](figures/Fig1_land_atmosphere_coupling_overview.png)

---

## 2. Materials and methods

### 2.1 Empirical datasets and pre-specified season registry

We evaluate the same mass-conservative FAO-56 water-balance engine (`src/earth_one_agri/biophysical_prior.py`) across two real empirical tiers plus one controlled synthetic cloud-occlusion simulation:

1. **Tower-scale empirical evaluation (4 CC-BY-4.0 cropland sites across 2 continents):** Daily ONEFlux/ICOS eddy-covariance observations (`TA_F`, `VPD_F`, `NETRAD`, `SW_IN_F`, `LW_OUT`, `LW_IN_F`, `P_F`, `WS_F`, `PA_F`, `LE_F_MDS`, `H_F_MDS`, `GPP_NT_VUT_REF`, `SWC_F_MDS_1`) for `US-Ne1` (Mead, Nebraska, USA, irrigated maize, 2001–2024), `BE-Lon` (Lonzee, Belgium, rainfed rotation, 2004–2020), `FR-Gri` (Grignon, France, rainfed rotation, 2004–2020), and `FR-EM2` (Estrees-Mons, France, rainfed rotation, 2017–2024), archived at Zenodo DOI `10.5281/zenodo.24085324` (`scripts/fetch_flux_tower_data.py`). These four towers span **two geographic regions** (North America and Western Europe).
2. **Regional testbed empirical benchmark (5 sampling locations, 10 historical seasons):** Pre-specified failure/control years, administrative yield anomalies, and growing-season DOY windows are documented in `configs/testbed_season_registry.json` (Supplementary Table S2). Daily meteorological forcing (`T2M`, `T2M_MAX`, `T2M_MIN`, `T2MDEW`, `PRECTOTCORR`, `ALLSKY_SFC_SW_DWN`, `WS2M`, `PS`, `TS`, `GWETROOT`, `GWETTOP`; 2005–2023, 34,695 site-days) is retrieved from the NASA POWER Agroclimatology API at native source spatial resolution (coarse point sampling locations, **not** $250\,\text{m}$ meteorological grids). Optical NDVI is retrieved from the ORNL DAAC MODIS Terra `MOD13Q1` 16-day composite REST API using `kmAboveBelow=1&kmLeftRight=1` (a $9 \times 9$ pixel neighborhood at $231.656\,\text{m}$ cell spacing, $\approx 2.1 \times 2.1\,\text{km}$ spatial average without a pixel-level cropland mask or VI-quality filtering; 5–6 reference years per testbed, carried forward causally to daily steps).
3. **Controlled synthetic cloud-occlusion simulation (M1–M6):** `scripts/run_ablation_benchmark.py` evaluates six fusion variants (M1–M6) under a 20-day contiguous cloud mask on 250 synthetic block-season trajectories (`data/sample_quick_benchmark.npz`). This experiment is strictly a controlled simulation and is never pooled with real historical observations.

### 2.2 Tower-scale and regional-scale root-zone water balance

Both tiers execute the identical strictly mass-conservative FAO-56 Penman–Monteith water balance (`step_root_zone_water_balance`). At the four flux towers, $\text{ET}_0$ uses measured tower `NETRAD`, `TA_F`, `VPD_F`, `WS_F`, and `PA_F`. At the five regional NASA POWER locations, net radiation is approximated from incoming shortwave radiation as $R_n \approx 0.58 \cdot \text{SW}_{\text{in}}$ (a standard clear-to-partly-cloudy cropland shortwave proxy documented in Supplementary Note S3 rather than a full longwave energy-balance calculation). Both tiers use explicit, fixed soil-water parameters ($W_0 = 120\,\text{mm}$, $Z_r = 1.0\,\text{m}$, $\theta_{\text{FC}} = 0.32$, $\theta_{\text{WP}} = 0.14$, $\theta_{\text{sat}} = 0.45$, $p = 0.55$, growing-season $K_c = 1.05$, off-season $K_c = 0.30$, canopy interception $f_{\text{int}} = 0.05$). For irrigated sites (`US-Ne1` and `TB-2` Ludhiana), irrigation $I(t)$ is represented by a prescribed refill heuristic ($I_{\max} = 25\,\text{mm d}^{-1}$; throttled to $f_{\text{sup}} = 0.50$ at Ludhiana when 30-day rainfall $< 80\,\text{mm}$) rather than metered canal or groundwater pumping.

Daily demand uses the lagged transpiration factor $K_s(t-1)$ to prevent circularity:

$$\text{ET}_{a,\text{demand}}(t) = K_s(t-1) \cdot K_c(t) \cdot \text{ET}_0(t), \qquad \text{ET}_{a,\text{realized}}(t) = \min\!\left(\text{ET}_{a,\text{demand}}(t),\; A_t\right)$$

where $A_t = W(t-1) + \Delta W_{\text{grow}}(t) + P_{\text{eff}}(t) + I(t)$. Pre-runoff storage $W_{\text{raw}}(t) = A_t - \text{ET}_{a,\text{realized}}(t) \ge 0$ partitions into saturation-excess runoff $Q_{\text{runoff}}(t) = \max(0, W_{\text{raw}}(t) - W_{\text{sat}})$, total storage $W_{\text{total}}(t) = W_{\text{raw}}(t) - Q_{\text{runoff}}(t)$, drainage $D(t) = \max(0, W_{\text{total}}(t) - W_{\text{cap}})$, and plant-available storage $W(t) = W_{\text{total}}(t) - D(t) \le W_{\text{cap}}$, closing the daily mass balance identically.

### 2.3 Radiometric $\Delta T_{s-a}$, leakage-free climatologies, and validation protocol

At the four flux towers, radiative surface temperature is inverted from measured longwave fluxes ($\varepsilon = 0.98$, $\sigma = 5.6704 \times 10^{-8}\,\text{W m}^{-2}\text{K}^{-4}$):

$$T_s(t) = \left(\frac{\text{LW}_{\text{out}}(t) - (1 - \varepsilon)\text{LW}_{\text{in}}(t)}{\varepsilon \sigma}\right)^{1/4} - 273.15, \qquad \Delta T_{s-a}(t) = T_s(t) - T_a(t)$$

Strict ONEFlux QC filters retain active-canopy growing-season days (`LE_F_MDS_QC`, `H_F_MDS_QC`, `NEE_VUT_REF_QC` $\ge 0.75$, $LE > 5\,\text{W m}^{-2}$, $LE + H > 25\,\text{W m}^{-2}$, `GPP_NT_VUT_REF` $> 2.0\,\text{g C m}^{-2}\text{ d}^{-1}$, $0 \le EF \le 1.2$; $n = 3{,}770$ days). Tower-scale uncertainty uses 10-day moving-block bootstrapping ($B = 1{,}000$) and 10-day block permutation ($1{,}000$ permutations).

At the five regional testbeds (`scripts/run_real_loso_loto_benchmark.py`), outer-fold LOSO climatologies are **strictly outer-fold isolated**: in every outer LOSO fold (and inner cross-fitting fold), the held-out year is excluded from both the NASA POWER 2005–2023 DOY climatology and the MODIS 4–5 year reference NDVI climatology used to standardize **both** training and held-out seasons (preventing outer-fold covariate leakage; because post-event years remain in the 2005–2023 retrospective reference pool, this constitutes retrospective leave-one-year-out normalization rather than prospective real-time forecasting). Similarly, LOTO represents a **leave-one-testbed-out geographic evaluation with retrospective local, unlabeled historical climatology** (never using held-out labels or held-out test-year observations). Each paired testbed in `configs/testbed_season_registry.json` uses a common independent 5-year pre-evaluation reference period strictly preceding both the failure and control seasons so neither outcome contributes to its own baseline. The precipitation comparator is a standardized 30-day precipitation-anomaly index (`P30-Anom`, not Gamma-fitted SPI-30). Genuine class-balanced, sign-constrained ($w_m \ge 0$) L2-regularized logistic regression ($\lambda = 5.0$) is fitted strictly on training folds across 10-fold LOSO and 5-fold LOTO splits. Because all days within a season inherit one binary label (10 labeled outcome groups paired within 5 testbeds), we report: (i) season-level 10-group AUROC calculated using the **maximum sustained 3-day statistic of the trailing 7-day rolling-mean prediction scores**, (ii) pooled daily AUROC with **5-testbed cluster-bootstrap 95% CIs** ($B = 1{,}000$), (iii) all 5 paired testbed AUROC comparisons explicitly, and (iv) a unified event-level persistence protocol where both event classification and alert timing require **3 consecutive days** exceeding a **cross-fitted maximum training-control threshold** (the maximum inner leave-one-control-out sustained 3-day 7-day rolling-mean score across training-fold control seasons; because each fold contains only 4–5 control seasons, a 5% event-level false-alarm rate cannot be precisely estimated). Missed events are recorded as misses (`None`), never 0 days, and detected lead times are reported strictly over detected hits. Software refactoring, pipeline verification, and automated test-suite checks were assisted by Google Antigravity (Gemini AI coding assistant; exact internal model version not exposed in the user interface) under full author review and verification of all equations, data inputs, and outputs.

---

## 3. Results

### 3.1 Independent eddy-covariance flux-tower evaluation

Driven strictly by daily meteorological forcing without access to observed turbulent fluxes or soil moisture, the mass-conservative FAO-56 water balance reproduced daily observed tower evapotranspiration $\text{ET}_{\text{obs}}$ across all four CC-BY-4.0 cropland towers (Fig. 2a; Table 1). Pooled across all 3,770 active-canopy days, modeled $\text{ET}_{a,\text{realized}}$ achieved $r_s = 0.698$ (10-day block 95% CI $0.656$ to $0.737$) and $\text{RMSE} = 1.49\,\text{mm d}^{-1}$, with block-permutation $p = 0.001$ at every individual tower (`US-Ne1`: $r_s = 0.556$, RMSE $1.66\,\text{mm d}^{-1}$; `BE-Lon`: $r_s = 0.665$, RMSE $1.03\,\text{mm d}^{-1}$; `FR-Gri`: $r_s = 0.508$, RMSE $1.27\,\text{mm d}^{-1}$; `FR-EM2`: $r_s = 0.407$, RMSE $1.32\,\text{mm d}^{-1}$).

### 3.2 Surface-temperature and energy-partitioning responses

Across the 3,770 quality-controlled tower-days, radiative $\Delta T_{s-a}$ correlated positively with sensible heat flux $H$ (pooled Pearson $r = 0.481$, 95% CI $0.421$ to $0.538$) and negatively with evaporative fraction $EF = LE/(LE+H)$ (pooled Spearman $r_s = -0.439$, 95% CI $-0.502$ to $-0.375$; Fig. 2b–c). Management and crop-rotation contrasts were prominent (Table 1 and Fig. 2d): at irrigated continuous maize (`US-Ne1`, $n = 2{,}262$ d), center-pivot watering buffered root-zone depletion while preserving strong radiative coupling ($\Delta T_{s-a}$ vs. $H$: $r = 0.579$, $p = 0.001$; $\Delta T_{s-a}$ vs. $EF$: $r_s = -0.445$). Across the three rainfed European rotational sites (`BE-Lon`, `FR-Gri`, `FR-EM2`, $n = 1{,}508$ d), modeled storage $W(t)$ correlated positively with $EF$ (pooled rainfed $r_s = 0.290$, 95% CI $0.180$ to $0.392$) and tracked in situ shallow soil moisture `SWC_F_MDS_1` strongly at `FR-EM2` ($r_s = 0.707$) and `BE-Lon` ($r_s = 0.576$; Supplementary Fig. S5), whereas multi-crop rotation heterogeneity at `BE-Lon` attenuated unstratified $\Delta T_{s-a}$–$H$ coupling ($r = 0.104$, 95% CI $-0.009$ to $0.212$, $p = 0.168$).

### Table 1 — Empirical Eddy-Covariance Flux-Tower Evaluation Across Four CC-BY-4.0 Cropland Sites (Two Continents, $n = 3{,}770$ QC Active-Canopy Days)

| Site ID (Region) | Cropping & Water Regime | Years ($n$ QC Days) | Modeled ET vs. Observed ET ($r_s$, 10-d 95% CI, $p$) | ET RMSE ($\text{mm d}^{-1}$) | Modeled $W(t)$ vs. In Situ SWC ($r_s$, 10-d 95% CI) | Radiative $\Delta T_{s-a}$ vs. $H$ ($r$, 10-d 95% CI, $p$) | Radiative $\Delta T_{s-a}$ vs. $EF$ ($r_s$, 10-d 95% CI) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **US-Ne1** (Nebraska, USA) | Irrigated continuous maize | 2001–2024 (2,262) | 0.556 (0.490 to 0.615), $p=0.001$ | 1.66 | 0.331 (0.244 to 0.408) | 0.579 (0.512 to 0.638), $p=0.001$ | −0.445 (−0.518 to −0.369) |
| **BE-Lon** (Lonzee, Belgium) | Rainfed rotation (wheat/beet/maize) | 2006–2017 (640) | 0.665 (0.563 to 0.755), $p=0.001$ | 1.03 | 0.576 (0.387 to 0.701) | 0.104 (−0.009 to 0.212), $p=0.168$ | −0.004 (−0.161 to 0.153) |
| **FR-Gri** (Grignon, France) | Rainfed rotation (wheat/maize/barley) | 2007–2020 (470) | 0.508 (0.341 to 0.645), $p=0.001$ | 1.27 | −0.237 (−0.442 to 0.022) | 0.249 (0.068 to 0.480), $p=0.007$ | −0.306 (−0.525 to −0.116) |
| **FR-EM2** (Estrees-Mons, France) | Rainfed temperate rotation | 2020–2023 (398) | 0.407 (0.247 to 0.601), $p=0.001$ | 1.32 | 0.707 (0.499 to 0.863) | 0.477 (0.331 to 0.600), $p=0.001$ | −0.529 (−0.651 to −0.395) |
| **Pooled (4 Sites, 2 Regions)** | **1 irrigated + 3 rainfed** | **2001–2024 (3,770)** | **0.698 (0.656 to 0.737)** | **1.49** | **Rainfed $W$ vs. $EF$: 0.290 (0.180 to 0.392)** | **0.481 (0.421 to 0.538)** | **−0.439 (−0.502 to −0.375)** |

*Note: Computed directly from CC-BY-4.0 daily ONEFlux/ICOS CSVs archived at Zenodo DOI `10.5281/zenodo.24085324` (`scripts/run_event_validation.py`, `outputs/event_level_and_independent_validation.json`). CIs use 10-day moving-block bootstrapping ($B = 1{,}000$); $p$-values use 10-day block permutation ($1{,}000$ permutations).*

![Figure 2. Real empirical eddy-covariance validation across four CC-BY-4.0 cropland flux towers (`US-Ne1`, `BE-Lon`, `FR-Gri`, `FR-EM2`; $n = 3{,}770$ QC active-canopy growing-season days). (a) Modeled daily $\text{ET}_{a,\text{realized}}$ versus observed tower $\text{ET}_{\text{obs}}$. (b) Observed radiative $\Delta T_{s-a}$ versus sensible heat flux $H$. (c) Observed $\Delta T_{s-a}$ versus evaporative fraction $EF$. (d) Site-level correlations with 10-day moving-block bootstrap 95% confidence intervals.](figures/Fig2_flux_tower_validation.png)

### 3.3 Real-data 5-testbed LOSO and LOTO benchmark: regime-dependent performance

Evaluating genuine fold-excluded L2-regularized logistic regression on real NASA POWER agroclimatology and ORNL DAAC MODIS `MOD13Q1` $9 \times 9$ pixel NDVI subsets across the 10 historical seasons ($n = 1{,}330$ growing-season days; Table 2 and Fig. 3; fitted LOSO feature weights in Supplementary Fig. S4) confirmed a clear **regime-dependent split**:

- **Season-level 10-group discrimination:** Using the maximum sustained 3-day statistic of the trailing 7-day rolling-mean prediction scores across the 10 labeled outcome groups, exploratory geographic transfer (`Multimodal LOTO`) achieved **0.7200** AUROC (versus 0.7000 for MODIS VCI, 0.6800 for `P30-Anom`, 0.6400 for `Multimodal LOSO` and TCI, and 0.6000 for VHI).
- **Rainfed agricultural droughts (`TB-5` Nakuru & `TB-1` Nebraska):** Coupled land–atmosphere indicators outperformed MODIS VCI in both rainfed droughts: `TB-5` Nakuru LOSO AUROC **0.9840** (LOTO 0.9779) vs. MODIS VCI **0.8588** (+0.1252); `TB-1` Nebraska LOSO AUROC **0.7017** (LOTO 0.7351) vs. MODIS VCI **0.6699** (+0.0318). As a separate descriptive atmospheric-demand diagnostic for Nebraska 2012 (strictly distinct from the trained model's sustained alert), an extreme VPD spike ($z_{\text{VPD}} = +3.796$, while $z_{K_s} = -0.243$ and $z_{\Delta T_{s-a}} = +0.054$ were not yet elevated) pushed the unweighted 3-indicator mean above $+1.0\,\sigma$ on DOY 135 (58 days ahead of MODIS VCI dropping below 0.35 on DOY 193; `outputs/real_5testbed_loso_loto_benchmark.json`). Because root-zone and thermal anomalies were not yet elevated on DOY 135, this represents a **VPD-dominated atmospheric-demand precursor** rather than a coupled soil–plant–atmosphere alert.
- **Physically decoupled regimes (`TB-2` Ludhiana, `TB-3` Seville, `TB-4` Sorriso) and event-level alert timing:** In groundwater/canal-irrigated Ludhiana (`TB-2`), irrigation buffered drought signals (LOSO 0.2255 vs. VCI 0.2876). In Seville (`TB-3`), NASA POWER confirms spring 2018 was anomalously wet and cool ($z_{K_s} = -0.95$, $z_{\text{VPD}} = -0.67$) relative to dry 2017, causing a drought-sign-constrained classifier to underperform MODIS VCI (0.2728 vs. 0.9254). In Sorriso (`TB-4`), the fixed early-window DOY 45–175 overlapped wet-season establishment (0.3104 vs. 0.7389). Consequently, pooled daily AUROC was 0.5460 (LOSO) and 0.5964 (LOTO) versus 0.6952 for MODIS VCI. Under the unified 3-day sustained persistence protocol with cross-fitted maximum training-control thresholding, elevated meteorological scores during the irrigated Punjab control season (`C2_2016_PB`) pushed pooled cross-fitted thresholds to 0.904–0.987 (LOSO) and 0.901–0.992 (LOTO), yielding 0 hits, 5 misses, 1 false alarm (`C2_2016_PB`), and 4 correct rejections in both LOSO and LOTO ($\text{POD} = 0.00$, $\text{FPR} = 0.20$, $\text{FAR} = 1.00$, $\text{CSI} = 0.00$; Supplementary Table S4).

### Table 2 — Real-Data 5-Testbed (10-Season) Out-of-Sample LOSO & LOTO Benchmark (NASA POWER Point Meteorology + MODIS `MOD13Q1` $9 \times 9$ Pixel NDVI; Fold-Excluded Climatologies)

| Model / Protocol | Primary Data Inputs | 10-Season Group AUROC | Pooled Daily AUROC (5-Testbed Cluster 95% CI) | Daily Brier Score | Per-Testbed Daily LOSO AUROC vs. MODIS VCI |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **P30-Anom** | NASA POWER 30-day rainfall anomaly | 0.6800 | 0.6356 (0.366 to 0.855) | 0.2475 | Meteorological drought baseline |
| **TCI** | NASA POWER skin temp. ($T_s$) | 0.6400 | 0.5325 (0.307 to 0.736) | 0.3079 | Thermal skin-temperature baseline |
| **VHI** | MODIS VCI + NASA POWER TCI | 0.6000 | 0.6489 (0.443 to 0.827) | 0.2467 | Optical–thermal baseline |
| **VCI (MODIS $9 \times 9$)** | ORNL DAAC `MOD13Q1` NDVI | 0.7000 | 0.6952 (0.488 to 0.853) | 0.2864 | Optical baseline (5–6 yr ref., fold-excluded) |
| **Multimodal (LOSO)** | Genuine L2-logistic (10 folds, $w \ge 0$) | 0.6400 | 0.5460 (0.321 to 0.787) | 0.2791 | **TB-5: 0.984 vs. 0.859 (+0.125); TB-1: 0.702 vs. 0.670 (+0.032)** |
| **Multimodal (LOTO)** | Genuine L2-logistic (5 folds, $w \ge 0$) | **0.7200** | 0.5964 (0.416 to 0.789) | 0.2612 | *Decoupled: TB-2 0.226 vs. 0.288; TB-3 0.273 vs. 0.925; TB-4 0.310 vs. 0.739* |

*Note: Computed 100% from real NASA POWER and ORNL DAAC MODIS `MOD13Q1` archives (`data/raw/testbeds/`) via `scripts/run_real_loso_loto_benchmark.py` (`outputs/real_5testbed_loso_loto_benchmark.json`). Held-out years are strictly excluded from all DOY climatologies.*

![Figure 3. Real-data 5-testbed empirical benchmark (`outputs/real_5testbed_loso_loto_benchmark.json`): (a) pooled 10-season daily AUROC with 5-testbed cluster-bootstrap 95% CIs; (b) per-testbed Multimodal LOSO vs. MODIS VCI AUROC illustrating gains in rainfed droughts (TB-5 Nakuru, TB-1 Nebraska) and physical decoupling in irrigated (TB-2) and wet-spring (TB-3) regimes.](figures/Fig3_real_loso_loto_benchmark.png)

### 3.4 Controlled synthetic 20-day cloud-occlusion simulation (M1–M6)

Independently of the real-data regional benchmark above, we evaluated a **controlled synthetic simulation** (`scripts/run_ablation_benchmark.py`, 250 synthetic trajectories in `data/sample_quick_benchmark.npz`) to isolate how continuous Kalman observability weighting behaves under a 20-day contiguous optical cloud mask with strictly causal forward-fill (Table 3, Fig. 4, Fig. 5). Optical-only binary QA masking (M1) and inverse-cloud weighting (M2) degraded severely (synthetic cloud AUROC 0.5493 and 0.4950; FAR-matched lead times $-1.33\,\text{d}$ and $-3.75\,\text{d}$), whereas continuous Kalman observability weighting (M5/M6) maintained cloud-occluded AUROC (0.9938 / 0.9947) and extended synthetic lead time to $+8.06 / +8.11\,\text{d}$ across 5/5 simulated regional blocks (unadjusted exact $p = 0.0625$, Holm $p = 0.25$; Supplementary Note S5).

![Figure 4. Controlled synthetic benchmark trajectories (`data/sample_quick_benchmark.npz`, explicitly separated from real NASA POWER/MODIS results): (a) synthetic stress-positive physical precursors preceding lagged optical decline; (b) fused stress index separation at $\tau_{\text{FAR}=0.05} = 0.3667$.](figures/Fig4_synthetic_stress_trajectories.png)

### Table 3 — Controlled Synthetic 20-Day Cloud-Occlusion Simulation (M1–M6 Ablation Ladder on 250 Synthetic Block-Season Trajectories)

| Variant | Fusion & Quality-Handling Design | Synthetic LOSO AUROC (95% CI) | Synthetic LOTO AUROC | Uncalibrated Block Brier | Synthetic FAR-Matched Lead (FAR 0.05 / 0.10) | Synthetic Cloud AUROC (>70%) | $R=5$ M5 Lead Gain (Unadj. / Holm $p$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **M1** | Optical + Binary QA Masking | 0.6712 (0.551 to 0.808) | 0.6922 | 0.2706 | −1.33 d / 2.36 d | 0.5493 | 5/5: +9.38 d (0.0625 / 0.25) |
| **M2** | Optical + Inverse-Cloud Weighting | 0.6164 (0.431 to 0.806) | 0.6118 | 0.2917 | −3.75 d / 0.02 d | 0.4950 | 5/5: +11.81 d (0.0625 / 0.25) |
| **M3** | Multimodal Hard Fallback | 0.9714 (0.942 to 0.995) | 0.9757 | 0.1817 | 1.32 d / 5.76 d | 0.9894 | 5/5: +6.74 d (0.0625 / 0.25) |
| **M4** | Multimodal Equal Weighting | 0.9440 (0.878 to 0.989) | 0.9389 | 0.1931 | −0.24 d / 3.67 d | 0.8335 | 5/5: +8.30 d (0.0625 / 0.25) |
| **M5** | Continuous Kalman Observability | 0.9935 (0.982 to 1.000) | 0.9926 | 0.1613 | **8.06 d / 12.84 d** | 0.9938 | Reference variant |
| **M6** | Full Observability + Biophysical Gating | **0.9936 (0.981 to 1.000)** | **0.9942** | **0.1618** | **8.11 d / 12.82 d** | **0.9947** | vs. M5: +0.05 d |

*Note: Controlled synthetic simulation (`scripts/run_ablation_benchmark.py`, `outputs/ablation_m1_m6_results.json`) isolating Kalman observability weighting under 20-day cloud occlusion; strictly separate from the real-data empirical evaluation in Table 2.*

![Figure 5. Controlled synthetic 20-day cloud-occlusion ablation (M1–M6; `outputs/ablation_m1_m6_results.json`): (a) synthetic cloud-occluded AUROC; (b) FAR-matched pre-optical lead time at FAR = 0.05.](figures/Fig5_cloud_ablation_m1_m6.png)

---

## 4. Discussion

Evaluating the identical water-balance and surface-energy framework directly against real eddy-covariance observations (`US-Ne1`, `BE-Lon`, `FR-Gri`, `FR-EM2`) and real NASA POWER + MODIS `MOD13Q1` records demonstrates that land–atmosphere crop stress indicators are **strongly regime-dependent**:

1. **Rainfed water-limited regimes show clear physical fidelity and discrimination gains:** Across 3,770 real active-canopy tower-days, the meteorology-driven FAO-56 water balance tracks daily observed ET ($r_s = 0.698$, $\text{RMSE} = 1.49\,\text{mm d}^{-1}$), radiative $\Delta T_{s-a}$ tracks $H$ ($r = 0.481$) and $EF$ ($r_s = -0.439$), and rainfed root-zone storage tracks in situ soil moisture (`FR-EM2` $r_s = 0.707$, `BE-Lon` $r_s = 0.576$). In real rainfed regional droughts, genuinely trained multimodal models outperformed MODIS VCI (`TB-5` Nakuru 0.984 vs. 0.859; `TB-1` Nebraska 0.702 vs. 0.670).
2. **Irrigation and non-drought failures decouple drought-sign classifiers:** Center-pivot irrigation at `US-Ne1` and groundwater/canal irrigation in `TB-2` Ludhiana buffer meteorological drought from root-zone moisture depletion (Supplementary Note S3 and Fig. S6). Similarly, spring 2018 in `TB-3` Seville was anomalously wet and cool ($z_{K_s} = -0.95$, $z_{\text{VPD}} = -0.67$), meaning a drought-only classifier cannot separate excess-water planting delays from favorable seasons without explicit two-sided waterlogging detection.
3. **Fitted feature weights and the negligible independent VPD coefficient:** Across all 10 outer-fold-isolated real-data LOSO folds, the fitted sign-constrained L2-logistic classifier assigned negligible independent predictive weight to VPD ($w_{\text{VPD}} = 0.0005 \pm 0.0017$), while the largest contributions arose from optical NDVI ($0.6471 \pm 0.2312$) and MERRA-2 root-zone wetness ($0.5717 \pm 0.2844$), followed by surface-to-air temperature difference ($0.3154 \pm 0.1008$) and water-balance stress ($0.0299 \pm 0.0770$; Supplementary Fig. S4). Consequently, the VPD-dominated Nebraska precursor diagnostic on DOY 135 must be interpreted separately from the fitted multimodal model and does not establish an independent VPD contribution to its classification performance.
4. **Observational and spatial-support limitations:** Our regional benchmark uses coarse NASA POWER point meteorology (not $250\,\text{m}$ weather grids), a $0.58\,\text{SW}_{\text{in}}$ net-radiation proxy, fixed soil hydraulics ($W_0 = 120\,\text{mm}$, $Z_r = 1.0\,\text{m}$), and an unmasked $9 \times 9$ pixel ($\approx 2.1 \times 2.1\,\text{km}$) 16-day MODIS `MOD13Q1` average over 5–6 reference years without VI-quality filtering. Incorporating multi-decade quality-filtered MODIS/Sentinel-2 cropland-masked stacks, parcel-level irrigation records, and explicit excess-water gates are clear priorities for operational translation.

---

## 5. Conclusions

Empirical evaluation across four CC-BY-4.0 cropland eddy-covariance towers ($n = 3{,}770$ QC days across two continents) confirms that a strictly mass-conservative FAO-56 water balance tracks daily cropland evapotranspiration ($r_s = 0.698$, $\text{RMSE} = 1.49\,\text{mm d}^{-1}$) and that radiative $\Delta T_{s-a}$ tracks sensible heat ($r = 0.481$) and evaporative fraction ($r_s = -0.439$). Within the two paired rainfed-drought testbeds evaluated from real NASA POWER meteorology and ORNL DAAC MODIS `MOD13Q1` NDVI under strictly outer-fold-isolated retrospective climatologies, genuinely trained multimodal models showed higher within-testbed daily AUROC than MODIS VCI (`TB-5` Nakuru 0.984 vs. 0.859; `TB-1` Nebraska 0.702 vs. 0.670; exploratory 10-season group-level LOTO AUROC 0.720) but decoupled under groundwater-buffered irrigation and wet-spring crop failures. Critically, under the sustained cross-fitted maximum training-control alert protocol, zero of the five held-out failure seasons were detected in either LOSO or LOTO ($\text{POD} = 0.00$, $\text{FPR} = 0.20$), highlighting the gap between daily score discrimination and operational event-level detection and demonstrating that agricultural stress monitoring must explicitly condition on water-management regime and two-sided hydroclimatic anomalies.

---

## CRediT Authorship Contribution Statement

**Shubham Sharma:** Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data curation, Writing – original draft, Writing – review & editing, Visualization.

## Declaration of Competing Interest

The author declares that he has no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

## Funding

This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.

## Acknowledgements

The author gratefully acknowledges the AmeriFlux (`US-Ne1`) and ICOS (`BE-Lon`, `FR-Gri`, `FR-EM2`) eddy-covariance site teams and the CC-BY-4.0 FLUXNET agricultural synthesis archive (`10.5281/zenodo.24085324`), NASA Langley Research Center POWER Agroclimatology, ORNL DAAC MODIS Fixed Sites Subsetting Service, and national agricultural statistics agencies.

## Declaration of Generative AI and AI-Assisted Technologies in the Writing Process

During the preparation of this work, the author used **Google Antigravity (Gemini AI coding and writing assistant; exact internal model version not exposed in the user interface)** to assist with Python code refactoring, reproducible pipeline structuring, automated verification checks, and editorial clarity during manuscript drafting. After using this tool, the author reviewed, verified, and edited all scientific content, mathematical derivations, empirical analyses, figures, and code, and takes full responsibility for the content of the published article.

## Data and Code Availability

All source code (`src/earth_one_agri/`), canonical pre-specified season registry (`configs/testbed_season_registry.json`), data-retrieval scripts (`scripts/fetch_flux_tower_data.py`, `scripts/fetch_real_testbed_observations.py`), real empirical evaluation scripts (`scripts/run_event_validation.py`, `scripts/run_real_loso_loto_benchmark.py`), controlled synthetic cloud-ablation script (`scripts/run_ablation_benchmark.py`), figure generator (`scripts/generate_figures.py`), single-command runner (`reproduce_paper.py`), raw NASA POWER and MODIS inputs (`data/raw/testbeds/`), 300 DPI figures (`figures/`), automated test reports (`outputs/pytest_v2.1.7_report.txt`, `outputs/pytest_v2.1.7_report.xml`), and cryptographic SHA-256 checksums (`data/data_provenance_manifest.json`) are openly available under an Apache 2.0 license at https://github.com/shubham-exe-web/module_6_agricultural_stress (reconciled AFM release `v2.1.7`) and archived on Zenodo under concept DOI `10.5281/zenodo.10842911` (version-specific `v2.1.7` DOI pending final Zenodo minting). Daily CC-BY-4.0 eddy-covariance datasets are retrieved reproducibly from Zenodo DOI `10.5281/zenodo.24085324`.

---

## References

Allen, R. G., Pereira, L. S., Raes, D., Smith, M., 1998. Crop evapotranspiration: Guidelines for computing crop water requirements. FAO Irrigation and Drainage Paper 56, Food and Agriculture Organization of the United Nations, Rome.

Anderson, M. C., Hain, C., Wardlow, B., Pimstein, A., Mecikalski, J. R., Kustas, W. P., 2011. Evaluation of drought indices based on thermal remote sensing of evapotranspiration over the continental United States. *Journal of Climate* 24, 2025–2044.

Christian, J. I., Basara, J. B., Otkin, J. A., Hunt, E. D., Wakefield, R. A., Flanagan, P. X., Xiao, X., 2019. A methodology for flash drought identification: Application of flash drought frequency across the United States. *Journal of Hydrometeorology* 20, 833–846.

Hain, C. R., Crow, W. T., Mecikalski, J. R., Anderson, M. C., Holmes, T., 2011. An intercomparison of available soil moisture estimates from thermal infrared and passive microwave remote sensing and land surface modeling. *Journal of Geophysical Research: Atmospheres* 116, D15107.

Kogan, F. N., 1995. Application of vegetation index and brightness temperature for drought detection. *Advances in Space Research* 15, 91–100.

Lobell, D. B., Schlenker, W., Costa-Roberts, J., 2011. Climate trends and global crop production since 1980. *Science* 333, 616–620.

Ortiz-Bobea, A., Ault, T. R., Carrillo, C. M., Chambers, R. G., Lobell, D. B., 2021. Anthropogenic climate change has slowed global agricultural productivity growth. *Nature Climate Change* 11, 306–312.

Seneviratne, S. I., Nicholls, N., Easterling, D., Goodess, C. M., Kanae, S., Kossin, J., et al., 2012. Changes in climate extremes and their impacts on the natural physical environment. In: *Managing the Risks of Extreme Events and Disasters to Advance Climate Change Adaptation*, IPCC, Cambridge University Press, pp. 109–230.

Tucker, C. J., Pinzon, J. E., Brown, M. E., Slayback, D. A., Pak, E. W., Mahoney, R., Vermote, E. F., El Saleous, N., 2005. An extended AVHRR 8-km NDVI dataset compatible with MODIS and SPOT vegetation NDVI data. *International Journal of Remote Sensing* 26, 4485–4498.

Zeng, Y., Hao, D., Huete, A., Dechant, B., Berry, J., Chen, J. M., et al., 2022. Optical vegetation indices for monitoring terrestrial ecosystems globally. *Nature Reviews Earth & Environment* 3, 477–493.
