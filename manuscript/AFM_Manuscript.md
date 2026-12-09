# Land–atmosphere coupling signals reveal crop water stress before optical canopy decline

**Author:** Shubham Sharma  
**Affiliation:** School of Studies in Environmental Science, Pandit Ravishankar Shukla University  
**Corresponding Author:** Shubham Sharma (`ss677997@gmail.com`)  
**Target Journal:** *Agricultural and Forest Meteorology*

---

## Abstract

Operational crop stress monitoring relies heavily on optical vegetation indices that detect canopy decline only after chlorophyll degradation progresses. Here, we investigate when coupled land–atmosphere signals—atmospheric evaporative demand (vapor pressure deficit and net radiation), root-zone water limitation, surface energy partitioning, and radiometric surface-to-air temperature difference ($\Delta T_{s-a} = T_s - T_a$)—provide precursors of crop water stress before optical decline, and where management or non-drought regimes decouple these signals. We couple a strictly mass-conservative FAO-56 Penman–Monteith root-zone water balance ($K_s$, realized evapotranspiration $\text{ET}_{a,\text{realized}}$) with $\Delta T_{s-a}$ and optical reflectance across two reproducible empirical tiers: (i) four public CC-BY-4.0 eddy-covariance cropland towers across North America and Western Europe (`US-Ne1`, `BE-Lon`, `FR-Gri`, `FR-EM2`; $n = 3{,}770$ quality-controlled growing-season days), and (ii) five regional testbeds (10 historical seasons; $n = 1{,}330$ daily observations) evaluated from real NASA POWER agroclimatology (2005–2023) and 250 m NASA MODIS Terra `MOD13Q1` NDVI under genuine out-of-sample leave-one-season-out (LOSO) and leave-one-testbed-out (LOTO) training. Across the four towers, modeled $\text{ET}_{a,\text{realized}}$ tracked observed tower evapotranspiration (pooled Spearman $r_s = 0.698$, 10-day block CI $[0.656, 0.737]$, $\text{RMSE} = 1.49\,\text{mm d}^{-1}$; $p = 0.001$ at all sites), while radiative $\Delta T_{s-a}$ correlated positively with sensible heat ($r = 0.481$ $[0.421, 0.538]$) and negatively with evaporative fraction ($r_s = -0.439$ $[-0.502, -0.375]$). Across the five real testbeds, genuine multimodal training outperformed MODIS VCI in rainfed droughts (Nakuru 2022 AUROC 0.975 vs. 0.859; Nebraska 2012 AUROC 0.691 vs. 0.670, with physical precursors preceding MODIS VCI decline by 37 days), but decoupled under groundwater-buffered irrigated rice (Punjab 2015) and wet-spring anomalies (Seville 2018), yielding pooled AUROC of 0.568 (LOSO) and 0.605 (LOTO). In a separate controlled 20-day synthetic cloud-occlusion simulation (M1–M6), continuous Kalman observability weighting preserved warning lead time across 5/5 regions ($p = 0.0625$, Holm $p = 0.25$).

**Keywords:** vapor pressure deficit; evapotranspiration; soil moisture; surface energy balance; crop water stress; land–atmosphere interactions

---

## 1. Introduction

Agricultural production is tightly coupled to land–atmosphere exchanges of water, energy, and carbon (Lobell et al., 2011; Ortiz-Bobea et al., 2021). Under anthropogenic warming, intensifying vapor pressure deficit (VPD), compound heat–drought extremes, and rapid-onset flash droughts accelerate root-zone soil moisture depletion during sensitive crop reproductive stages (Seneviratne et al., 2012; Christian et al., 2019). Yet operational agricultural monitoring continues to rely primarily on satellite optical vegetation indices—such as the Normalized Difference Vegetation Index (NDVI) and Vegetation Condition Index (VCI)—which respond primarily to pigment breakdown, leaf senescence, and structural canopy loss (Kogan, 1995; Tucker et al., 2005; Zeng et al., 2022).

From a land–atmosphere physics perspective, rainfed crop water stress unfolds along a well-defined physical cascade (Fig. 1a). Elevated atmospheric evaporative demand—governed by VPD, incoming net radiation ($R_n$), air temperature ($T_a$), and aerodynamic conductance—increases potential crop evapotranspiration ($\text{ET}_0$; Allen et al., 1998). When root-zone plant-available water $W(t)$ falls below the readily available moisture threshold $(1 - p)W_{\text{cap}}(t)$, root water uptake becomes water-limited ($K_s(t) < 1$), constraining realized actual evapotranspiration ($\text{ET}_{a,\text{realized}}$). Conservation of surface energy then forces a shift in turbulent flux partitioning: declining latent heat flux ($LE$) reduces the evaporative fraction ($EF = LE / (LE + H)$) and increases sensible heat flux ($H$), elevating the radiometric surface-to-air temperature difference ($\Delta T_{s-a} = T_s - T_a$; Anderson et al., 2011; Hain et al., 2011). Importantly, satellite radiometric land surface temperature ($T_s$) integrates thermal emission across both crop foliage and exposed inter-row soil within coarse native footprints ($750\,\text{m}\text{--}1\,\text{km}$ for MODIS/VIIRS or $\sim 0.5^\circ$ MERRA-2 skin temperature); $\Delta T_{s-a}$ is therefore a composite surface energy-balance indicator shaped by fractional vegetation cover, soil wetness, emissivity, radiation, and wind speed rather than a direct measurement of leaf temperature or stomatal conductance.

This study addresses two linked agricultural meteorology questions: **(1) Do changes in atmospheric evaporative demand, root-zone water availability, and surface energy partitioning produce detectable precursors before optical canopy deterioration in real eddy-covariance and regional satellite–meteorological records?** and **(2) Under what physical and management conditions (such as active irrigation or non-drought wet-spring crop failures) do land–atmosphere drought signals decouple from yield anomalies, and how does continuous observability-modulated Kalman weighting behave under controlled synthetic cloud occlusion?** To ensure complete empirical transparency, every eddy-covariance and regional historical statistic in this study is computed directly from archived public observations (AmeriFlux/ICOS flux towers, NASA POWER agroclimatology, and ORNL DAAC 250 m MODIS Terra `MOD13Q1` NDVI), while the six-variant cloud-occlusion ablation (M1–M6) is explicitly separated as a controlled synthetic simulation.

![Figure 1. (a) Physical land–atmosphere coupling pathway linking atmospheric evaporative demand, root-zone water limitation, surface energy partitioning, radiometric and optical observations, and pre-optical crop stress warning. (b) Locations of the five regional agricultural testbeds (squares) and four CC-BY-4.0 eddy-covariance cropland flux towers across two continents (triangles).](figures/Fig1_land_atmosphere_coupling_overview.png)

---

## 2. Materials and methods

### 2.1 Empirical datasets: eddy-covariance towers and five regional testbeds

We evaluate the same physical water-balance engine (`src/earth_one_agri/biophysical_prior.py`) across two real empirical tiers plus one controlled synthetic cloud-occlusion simulation:

1. **Tower-scale empirical evaluation (4 CC-BY-4.0 cropland sites across 2 continents):** Daily ONEFlux/ICOS eddy-covariance observations (`TA_F`, `VPD_F`, `NETRAD`, `SW_IN_F`, `LW_OUT`, `LW_IN_F`, `P_F`, `WS_F`, `PA_F`, `LE_F_MDS`, `H_F_MDS`, `GPP_NT_VUT_REF`, `SWC_F_MDS_1`) for `US-Ne1` (Mead, Nebraska, USA, irrigated continuous maize, 2001–2024), `BE-Lon` (Lonzee, Belgium, rainfed rotation, 2004–2020), `FR-Gri` (Grignon, France, rainfed rotation, 2004–2020), and `FR-EM2` (Estrees-Mons, France, rainfed rotation, 2017–2024), publicly archived under Zenodo DOI `10.5281/zenodo.24085324` and retrieved reproducibly via `scripts/fetch_flux_tower_data.py`. Because three sites are in Western Europe and one is in the US Corn Belt, these four towers span **two geographic regions**.
2. **Regional testbed empirical benchmark (5 regions, 10 historical seasons):** Real daily meteorological forcing (`T2M`, `T2M_MAX`, `T2M_MIN`, `T2MDEW`, `PRECTOTCORR`, `ALLSKY_SFC_SW_DWN`, `WS2M`, `PS`, `TS`, `GWETROOT`, `GWETTOP`; 2005–2023, 34,695 site-days) retrieved from the NASA POWER Agroclimatology API (`scripts/fetch_real_testbed_observations.py`) paired with **335 real 250 m NASA MODIS Terra `MOD13Q1` 16-day NDVI scenes** (81 real 250 m pixels = $2.25 \times 2.25\,\text{km}$ cropland footprint per testbed) retrieved from the ORNL DAAC MODIS REST API for five contrasting regions: `TB-1` Saunders Co., Nebraska (2012 failure vs. 2014 control), `TB-2` Ludhiana, Punjab (2015 vs. 2016), `TB-3` Seville, Spain (2018 vs. 2017), `TB-4` Sorriso, Mato Grosso (2021 vs. 2019), and `TB-5` Nakuru, Kenya (2022 vs. 2020). Ground-truth failure/control season labels are taken from external administrative yield registries (Supplementary Table S9).
3. **Controlled synthetic cloud-occlusion simulation (M1–M6 ablation):** To isolate continuous Kalman observability weighting under 20-day contiguous cloud gaps independently of historical cloud patterns, `scripts/run_ablation_benchmark.py` evaluates six fusion variants (M1–M6) on a deterministic 250-trajectory synthetic benchmark (`data/sample_quick_benchmark.npz`, 10 synthetic seasons $\times$ 25 spatial blocks). All results from this experiment are explicitly identified as controlled synthetic simulations.

### 2.2 Tower-scale and regional-scale mass-conservative root-zone water balance

Both the tower-scale evaluation and the regional testbed benchmark execute the identical strictly mass-conservative FAO-56 Penman–Monteith root-zone water balance (`step_root_zone_water_balance` in `src/earth_one_agri/biophysical_prior.py`), differing only in meteorological forcing source (on-site tower instruments at the 4 flux sites vs. NASA POWER agroclimatology at the 5 regional testbeds). Daily reference evapotranspiration $\text{ET}_0(t)$ ($\text{mm d}^{-1}$) is computed via the FAO-56 Penman–Monteith equation (Allen et al., 1998). To prevent circularity between transpiration reduction and soil-water depletion, daily water-stress-adjusted evapotranspiration demand uses the previous day's transpiration reduction factor $K_s(t-1)$:

$$\text{ET}_{a,\text{demand}}(t) = K_s(t-1) \cdot K_c(t) \cdot \text{ET}_0(t)$$

Let $A_t = W(t-1) + \Delta W_{\text{grow}}(t) + P_{\text{eff}}(t) + I(t)$ denote pre-evapotranspiration available root-zone water, where $P_{\text{eff}}(t) = (1 - f_{\text{int}})P(t)$ ($f_{\text{int}} = 0.05$) and $I(t)$ is prescribed irrigation ($I(t) = 0$ at rainfed sites; simplified refill rule at irrigated `US-Ne1` and `TB-2` Ludhiana). Realized actual evapotranspiration is bounded strictly by available water:

$$\text{ET}_{a,\text{realized}}(t) = \min\!\left(\text{ET}_{a,\text{demand}}(t),\; A_t\right)$$

Pre-runoff storage $W_{\text{raw}}(t) = A_t - \text{ET}_{a,\text{realized}}(t) \ge 0$ is partitioned into saturation-excess runoff $Q_{\text{runoff}}(t) = \max(0, W_{\text{raw}}(t) - W_{\text{sat}}(t))$, pre-drainage total storage $W_{\text{total}}(t) = W_{\text{raw}}(t) - Q_{\text{runoff}}(t)$, gravitational drainage $D(t) = \max(0, W_{\text{total}}(t) - W_{\text{cap}}(t))$, and plant-available storage $W(t) = W_{\text{total}}(t) - D(t) \le W_{\text{cap}}(t)$, closing the daily mass balance identically ($A_t \equiv \text{ET}_{a,\text{realized}}(t) + Q_{\text{runoff}}(t) + D(t) + W(t)$). The transpiration reduction factor updates non-circularly as:

$$K_s(t) = \begin{cases} 1.0 & \text{if } W(t) \ge (1 - p) W_{\text{cap}}(t) \\ \frac{W(t)}{(1 - p) W_{\text{cap}}(t)} & \text{if } 0 < W(t) < (1 - p) W_{\text{cap}}(t) \\ 0.0 & \text{if } W(t) \le 0 \end{cases}$$

### 2.3 Radiometric $\Delta T_{s-a}$, real-data LOSO/LOTO training, and statistical protocol

At the four flux towers, daily radiative surface temperature is inverted directly from measured outgoing and incoming longwave radiation via the Stefan–Boltzmann relation ($\varepsilon = 0.98$, $\sigma = 5.6704 \times 10^{-8}\,\text{W m}^{-2}\text{K}^{-4}$):

$$T_s(t) = \left(\frac{\text{LW}_{\text{out}}(t) - (1 - \varepsilon)\text{LW}_{\text{in}}(t)}{\varepsilon \sigma}\right)^{1/4} - 273.15, \qquad \Delta T_{s-a}(t) = T_s(t) - T_a(t)$$

Strict ONEFlux quality filters retain active-canopy growing-season days with `LE_F_MDS_QC` $\ge 0.75$, `H_F_MDS_QC` $\ge 0.75$, `NEE_VUT_REF_QC` $\ge 0.75$, $LE > 5\,\text{W m}^{-2}$, $LE + H > 25\,\text{W m}^{-2}$, `GPP_NT_VUT_REF` $> 2.0\,\text{g C m}^{-2}\text{ d}^{-1}$, and $0 \le EF \le 1.2$ ($n = 3{,}770$ total site-days). Modeled $\text{ET}_{a,\text{realized}}$ and $W(t)$ are driven solely by meteorological forcing (zero access to observed $LE$, $H$, `SWC_F_MDS_1`, or GPP). Uncertainty is quantified via 10-day moving-block bootstrap 95% confidence intervals ($B = 1{,}000$) and 10-day block-permutation $p$-values.

At the five regional testbeds (`scripts/run_real_loso_loto_benchmark.py`), all physical indicators ($z_{K_s}$, $z_{\Delta T_{s-a}}$, $z_{\text{VPD}}$, $z_{\text{GWETROOT}}$, $z_{\text{NDVI}}$, VCI, TCI, VHI, SPI-30) are standardized against each testbed's real 19-year (2005–2023) DOY-matched climatology, with real 250 m MODIS `MOD13Q1` NDVI carried forward causally onto daily steps ($n = 1{,}330$ real growing-season days across 10 seasons). Genuine class-balanced, physically sign-constrained ($w_m \ge 0$) L2-regularized logistic regression ($\lambda = 5.0$) is fitted strictly on training folds with training-fold standardization and training-fold $\text{FAR} = 0.05$ threshold calibration across strict 10-fold LOSO (each fold trains on 9/10 seasons, sharing 8/9 training seasons across fold pairs) and exploratory 5-fold LOTO (each fold trains on 4/5 regions, sharing 3/4 regions across fold pairs).

---

## 3. Results

### 3.1 Independent eddy-covariance flux-tower evaluation

Driven strictly by daily meteorological forcing without access to observed turbulent fluxes or soil moisture, the mass-conservative FAO-56 water balance reproduced daily observed tower evapotranspiration $\text{ET}_{\text{obs}}$ across all four CC-BY-4.0 cropland sites (Fig. 3a; Table 1). Pooled across all 3,770 active-canopy growing-season days, modeled $\text{ET}_{a,\text{realized}}$ achieved a Spearman rank correlation of $r_s = 0.698$ (10-day moving-block bootstrap 95% CI $[0.656, 0.737]$) and an RMSE of $1.49\,\text{mm d}^{-1}$, with block-permutation $p = 0.001$ at every individual tower (`US-Ne1`: $r_s = 0.556$, RMSE $= 1.66\,\text{mm d}^{-1}$; `BE-Lon`: $r_s = 0.665$, RMSE $= 1.03\,\text{mm d}^{-1}$; `FR-Gri`: $r_s = 0.508$, RMSE $= 1.27\,\text{mm d}^{-1}$; `FR-EM2`: $r_s = 0.407$, RMSE $= 1.32\,\text{mm d}^{-1}$).

### 3.2 Surface-temperature and energy-partitioning responses

Across the 3,770 quality-controlled tower-days, radiative surface-to-air temperature difference $\Delta T_{s-a}$ exhibited the expected physical coupling with turbulent energy partitioning (Fig. 3b–c): pooled Pearson $r = 0.481$ ($[0.421, 0.538]$) with sensible heat flux $H$ and pooled Spearman $r_s = -0.439$ ($[-0.502, -0.375]$) with evaporative fraction $EF = LE/(LE+H)$.

Site-by-site comparison revealed strong management and structural controls (Table 1 and Fig. 3d). At irrigated continuous maize (`US-Ne1`, $n = 2{,}262$ d), center-pivot irrigation buffered root-zone water storage against prolonged depletion while preserving strong radiative energy coupling ($\Delta T_{s-a}$ vs. $H$: $r = 0.579$ $[0.512, 0.638]$, $p = 0.001$; $\Delta T_{s-a}$ vs. $EF$: $r_s = -0.445$ $[-0.518, -0.369]$). Across the three rainfed European rotational croplands (`BE-Lon`, `FR-Gri`, `FR-EM2`, $n = 1{,}508$ d), root-zone storage $W(t)$ tracked observed evaporative fraction positively (pooled rainfed $r_s = 0.290$ $[0.180, 0.392]$; peaking at $r_s = 0.485$ at `FR-Gri`), and modeled $W(t)$ closely tracked in situ shallow soil moisture `SWC_F_MDS_1` at `FR-EM2` ($r_s = 0.707$ $[0.499, 0.863]$) and `BE-Lon` ($r_s = 0.576$ $[0.387, 0.701]$; Supplementary Fig. S5). At `BE-Lon`, multi-crop rotation heterogeneity (winter wheat, sugar beet, potato, maize) attenuated the unstratified $\Delta T_{s-a}$–$H$ correlation ($r = 0.104$, $p = 0.168$), illustrating how canopy cover and bare-soil exposure modulate radiometric $\Delta T_{s-a}$.

### Table 1 — Empirical Eddy-Covariance Flux-Tower Evaluation Across Four CC-BY-4.0 Cropland Sites (Two Continents, $n = 3{,}770$ QC Active-Canopy Days)

| Site ID (Region) | Cropping & Water Regime | Years ($n$ QC Days) | Modeled $\text{ET}_{a,\text{realized}}$ vs. $\text{ET}_{\text{obs}}$ ($r_s$ [10-d CI], $p$) | ET RMSE ($\text{mm d}^{-1}$) | Modeled $W(t)$ vs. In Situ SWC ($r_s$ [10-d CI]) | Radiative $\Delta T_{s-a}$ vs. $H$ ($r$ [10-d CI], $p$) | Radiative $\Delta T_{s-a}$ vs. $EF$ ($r_s$ [10-d CI]) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **US-Ne1** (Nebraska, USA) | Irrigated continuous maize | 2001–2024 (2,262) | 0.556 [0.490, 0.615], $p=0.001$ | 1.66 | 0.331 [0.244, 0.408] | 0.579 [0.512, 0.638], $p=0.001$ | $-0.445$ [$-0.518, -0.369$] |
| **BE-Lon** (Lonzee, Belgium) | Rainfed rotation (wheat/beet/maize) | 2006–2017 (640) | 0.665 [0.563, 0.755], $p=0.001$ | 1.03 | 0.576 [0.387, 0.701] | 0.104 [$-0.009, 0.212$], $p=0.168$ | $-0.004$ [$-0.161, 0.153$] |
| **FR-Gri** (Grignon, France) | Rainfed rotation (wheat/maize/barley) | 2007–2020 (470) | 0.508 [0.341, 0.645], $p=0.001$ | 1.27 | $-0.237$ [$-0.442, 0.022$] | 0.249 [0.068, 0.480], $p=0.007$ | $-0.306$ [$-0.525, -0.116$] |
| **FR-EM2** (Estrees-Mons, France) | Rainfed temperate rotation | 2020–2023 (398) | 0.407 [0.247, 0.601], $p=0.001$ | 1.32 | 0.707 [0.499, 0.863] | 0.477 [0.331, 0.600], $p=0.001$ | $-0.529$ [$-0.651, -0.395$] |
| **Pooled (4 Sites, 2 Regions)** | **1 irrigated + 3 rainfed** | **2001–2024 (3,770)** | **0.698 [0.656, 0.737]** | **1.49** | **Rainfed $W$ vs. $EF$: 0.290 [0.180, 0.392]** | **0.481 [0.421, 0.538]** | **$-0.439$ [$-0.502, -0.375$]** |

*Note: Computed directly from CC-BY-4.0 daily ONEFlux/ICOS CSVs archived at Zenodo DOI `10.5281/zenodo.24085324` (`scripts/run_event_validation.py`, `outputs/event_level_and_independent_validation.json`). CIs use 10-day moving-block bootstrapping ($B = 1{,}000$); $p$-values use 10-day block permutation ($1{,}000$ permutations).*

![Figure 3. Real empirical eddy-covariance validation across four CC-BY-4.0 cropland flux towers (`US-Ne1`, `BE-Lon`, `FR-Gri`, `FR-EM2`; $n = 3{,}770$ QC active-canopy growing-season days). (a) Modeled daily $\text{ET}_{a,\text{realized}}$ versus observed tower $\text{ET}_{\text{obs}}$. (b) Observed radiative $\Delta T_{s-a}$ versus sensible heat flux $H$. (c) Observed $\Delta T_{s-a}$ versus evaporative fraction $EF$. (d) Site-level correlations with 10-day moving-block bootstrap 95% confidence intervals.](figures/Fig3_flux_tower_validation.png)

### 3.3 Real-data 5-testbed LOSO and LOTO benchmark: regime-dependent performance

Evaluating genuine out-of-sample L2-regularized logistic regression directly on real NASA POWER daily agroclimatology (2005–2023) and real 250 m NASA MODIS `MOD13Q1` NDVI across all five regional testbeds ($n = 1{,}330$ real growing-season days; Table 2 and Fig. 4) revealed a sharp, physically diagnostic contrast across hydro-climatic regimes:

- **Rainfed agricultural droughts (`TB-5` Nakuru 2022 & `TB-1` Nebraska 2012):** Coupled land–atmosphere signals outperformed real 250 m MODIS VCI in both severe rainfed droughts. In the 2022 East African drought (`TB-5` Nakuru), out-of-sample multimodal LOSO AUROC reached **0.9753** versus **0.8588** for MODIS VCI ($\Delta\text{AUROC} = +0.1165$). In the 2012 US Corn Belt flash drought (`TB-1` Saunders Co., Nebraska), multimodal LOSO AUROC reached **0.6912** versus **0.6699** for MODIS VCI ($\Delta\text{AUROC} = +0.0213$), and the combined physical precursor ($z_{K_s}, z_{\Delta T_{s-a}}, z_{\text{VPD}} > +1.0\,\sigma$ for $\ge 3$ consecutive days) triggered on **DOY 156 (4 June 2012)**—**37 days prior** to real 250 m MODIS VCI dropping below 0.35 on **DOY 193 (11 July 2012)**.
- **Physically decoupled regimes (`TB-2` Ludhiana irrigated rice, `TB-3` Seville 2018 wet spring, `TB-4` Sorriso planting window):** In Ludhiana (`TB-2`), heavy groundwater/canal irrigation buffered meteorological drought signals (multimodal LOSO AUROC 0.2214; MODIS VCI 0.2876). In Seville (`TB-3`), real NASA POWER records confirm that spring 2018 was anomalously **wet and cool** ($z_{K_s} = -0.95$, $z_{\text{VPD}} = -0.67$) compared with dry 2017—meaning a drought-sign-constrained model scored 2018 lower than 2017 (AUROC 0.3412) even though delayed wet-spring planting depressed MODIS NDVI (VCI AUROC 0.9254). Pooling all 10 heterogeneous seasons therefore yielded a modest pooled daily LOSO AUROC of **0.5675** ($[0.470, 0.659]$) and LOTO AUROC of **0.6052** ($[0.511, 0.693]$) versus 0.6952 for MODIS VCI, 0.6489 for VHI, 0.6356 for SPI-30, and 0.5325 for TCI (Table 2).

### Table 2 — Real-Data 5-Testbed (10-Season) Out-of-Sample LOSO & LOTO Benchmark (NASA POWER Daily Meteorology + 250 m NASA MODIS `MOD13Q1` NDVI; $n = 1{,}330$ Growing-Season Days)

| Model / Region | Data Source & Validation Protocol | Daily AUROC | 10-d Block 95% CI | Brier Score | Daily FPR (@FAR 0.05) | Regional Multimodal vs. MODIS VCI ($\Delta\text{AUROC}$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **SPI-30** | Real NASA POWER 19-yr rainfall | 0.6356 | [0.543, 0.723] | 0.2448 | 0.0602 | Pooled 10-season meteorological baseline |
| **TCI** | Real NASA POWER skin temp. ($T_s$) | 0.5325 | [0.452, 0.600] | 0.3079 | 0.0602 | Pooled 10-season thermal baseline |
| **VHI** | Real MODIS VCI + NASA POWER TCI | 0.6489 | [0.568, 0.729] | 0.2467 | 0.0782 | Pooled 10-season optical–thermal baseline |
| **VCI (MODIS 250 m)** | Real ORNL DAAC `MOD13Q1` NDVI | 0.6952 | [0.609, 0.780] | 0.2864 | 0.0000 | Pooled 10-season optical baseline |
| **Multimodal (LOSO)** | Genuine L2-logistic (10 folds, $w \ge 0$) | 0.5675 | [0.470, 0.659] | 0.2721 | 0.0827 | **TB-5 Nakuru: 0.975 vs. 0.859 (+0.117)** |
| **Multimodal (LOTO)** | Genuine L2-logistic (5 folds, $w \ge 0$) | 0.6052 | [0.511, 0.693] | 0.2598 | 0.0917 | **TB-1 Nebraska: 0.691 vs. 0.670 (+0.021)** |
| *Decoupled Regimes* | *Irrigated / Wet-Spring / Early-Window* | — | — | — | — | *TB-2: 0.221 vs. 0.288; TB-3: 0.341 vs. 0.925; TB-4: 0.420 vs. 0.739* |

*Note: Computed 100% from real NASA POWER and 250 m NASA MODIS `MOD13Q1` archives in `data/raw/testbeds/` via `scripts/run_real_loso_loto_benchmark.py` (`outputs/real_5testbed_loso_loto_benchmark.json`). Zero hand-entered profiles or preset weights.*

![Figure 4. Real-data 5-testbed empirical benchmark (`outputs/real_5testbed_loso_loto_benchmark.json`, NASA POWER + 250 m MODIS `MOD13Q1` NDVI): (a) pooled 10-season daily AUROC with 10-day block-bootstrap 95% CIs; (b) per-testbed Multimodal LOSO vs. MODIS VCI AUROC illustrating strong gains in rainfed droughts (TB-5 Nakuru, TB-1 Nebraska) and physical decoupling in irrigated (TB-2) and wet-spring (TB-3) regimes.](figures/Fig4_loso_loto_benchmark.png)

### 3.4 Controlled synthetic 20-day cloud-occlusion simulation (M1–M6 ablation)

To isolate how continuous observability-modulated Kalman weighting behaves under prolonged optical cloud obstruction independently of real-world management confounders, we evaluated a **controlled synthetic simulation** across six fusion variants (M1–M6) on 250 synthetic block-season trajectories (`data/sample_quick_benchmark.npz`, 20-day contiguous cloud mask applied pre-interpolation with strictly causal forward-fill; Fig. 2, Fig. 5, Table 3). In this controlled simulation, optical-only binary QA masking (M1) and inverse-cloud weighting (M2) degraded severely (synthetic cloud AUROC 0.5493 and 0.4950; FAR-matched lead times $-1.33\,\text{d}$ and $-3.75\,\text{d}$). Hard fallback (M3) recovered discrimination (0.9894) with $+1.32\,\text{d}$ lead time, while equal-weight fusion (M4) suffered from cloud-corrupted optical inputs (0.8335; $-0.24\,\text{d}$). Continuous Kalman observability weighting (M5) maintained cloud-occluded AUROC (0.9938) and achieved **+8.06 days** FAR-matched lead time (+8.11 days with biophysical gating in M6), improving lead time across **5/5 simulated regional blocks** (unadjusted exact paired sign-permutation $p = 0.0625$, Holm-adjusted $p = 0.25$; Supplementary Table S4b).

![Figure 2. Controlled synthetic benchmark trajectories (`data/sample_quick_benchmark.npz`, explicitly separated from real NASA POWER/MODIS results): (a) synthetic stress-positive physical precursors preceding lagged optical decline; (b) fused stress index separation at $\tau_{\text{FAR}=0.05} = 0.3667$.](figures/Fig2_seasonal_stress_trajectories.png)

### Table 3 — Controlled Synthetic 20-Day Cloud-Occlusion Simulation (M1–M6 Ablation Ladder on 250 Synthetic Block-Season Trajectories)

| Variant | Fusion & Quality-Handling Design | Synthetic Block LOSO AUROC [95% CI] | Synthetic Block LOTO AUROC | Uncalibrated Block Brier | Synthetic FAR-Matched Lead (FAR 0.05 / 0.10) | Synthetic Cloud AUROC (>70%) | $R=5$ M5 Lead Gain (Regions; Unadj. / Holm $p$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **M1** | Optical + Binary QA Masking | 0.6712 [0.551, 0.808] | 0.6922 | 0.2706 | $-1.33$ d / 2.36 d | 0.5493 | 5/5: +9.38 d (0.0625 / 0.25) |
| **M2** | Optical + Inverse-Cloud Weighting | 0.6164 [0.431, 0.806] | 0.6118 | 0.2917 | $-3.75$ d / 0.02 d | 0.4950 | 5/5: +11.81 d (0.0625 / 0.25) |
| **M3** | Multimodal Hard Fallback | 0.9714 [0.942, 0.995] | 0.9757 | 0.1817 | 1.32 d / 5.76 d | 0.9894 | 5/5: +6.74 d (0.0625 / 0.25) |
| **M4** | Multimodal Equal Weighting | 0.9440 [0.878, 0.989] | 0.9389 | 0.1931 | $-0.24$ d / 3.67 d | 0.8335 | 5/5: +8.30 d (0.0625 / 0.25) |
| **M5** | Continuous Kalman Observability | 0.9935 [0.982, 1.000] | 0.9926 | 0.1613 | **8.06 d / 12.84 d** | 0.9938 | Reference variant |
| **M6** | Full Observability + Biophysical Gating | **0.9936 [0.981, 1.000]** | **0.9942** | **0.1618** | **8.11 d / 12.82 d** | **0.9947** | vs. M5: +0.05 d (driver attribution) |

*Note: Controlled synthetic simulation (`scripts/run_ablation_benchmark.py`, `outputs/ablation_m1_m6_results.json`) isolating Kalman observability weighting under 20-day contiguous cloud occlusion; these synthetic block-averaged metrics are distinct from the real NASA POWER + MODIS historical evaluation in Table 2.*

![Figure 5. Controlled synthetic 20-day cloud-occlusion ablation (M1–M6; `outputs/ablation_m1_m6_results.json`): (a) synthetic cloud-occluded AUROC; (b) FAR-matched pre-optical lead time at FAR = 0.05 showing consistent directional gains across 5/5 simulated regions for continuous Kalman observability weighting (M5/M6).](figures/Fig5_cloud_ablation_m1_m6.png)

![Figure 6. Conceptual model-based environmental driver attribution decomposition across contrasting stress regimes (water deficit, heat shock, compound water–heat, and residual classes; pending independent field-level driver calibration).](figures/Fig6_driver_attribution_regimes.png)

---

## 4. Discussion

### 4.1 When land–atmosphere coupling succeeds—and when it decouples

Testing the same physical water-balance and surface-energy framework directly against **real** eddy-covariance observations (`US-Ne1`, `BE-Lon`, `FR-Gri`, `FR-EM2`) and **real** NASA POWER + 250 m MODIS `MOD13Q1` records across five continents yields a far more nuanced and physically informative conclusion than synthetic benchmarks alone:

1. **Strong physical fidelity in rainfed water-limited regimes:** Across 3,770 real active-canopy tower-days, the meteorology-driven FAO-56 water balance tracks daily observed ET ($r_s = 0.698$, RMSE $= 1.49\,\text{mm d}^{-1}$), radiative $\Delta T_{s-a}$ tracks $H$ ($r = 0.481$) and $EF$ ($r_s = -0.439$), and rainfed root-zone storage $W(t)$ tracks observed in situ soil moisture (`FR-EM2` $r_s = 0.707$, `BE-Lon` $r_s = 0.576$). In real rainfed regional droughts, multimodal fusion outperformed real 250 m MODIS VCI (`TB-5` Nakuru AUROC 0.975 vs. 0.859; `TB-1` 2012 Nebraska AUROC 0.691 vs. 0.670, with physical precursors preceding MODIS VCI decline by 37 days).
2. **Irrigation buffering decouples meteorological drought from root-zone water stress:** Both at irrigated `US-Ne1` (center-pivot maize) and in `TB-2` Ludhiana (groundwater/canal-irrigated kharif rice), active water application decouples precipitation deficits from root-zone moisture depletion. Without observed farm-level irrigation metering, meteorological drought indices underperform unless paired with surface-energy ($\Delta T_{s-a}$) or microwave observations (Supplementary Table S6b and Fig. S6).
3. **Non-drought crop failures violate drought-only sign assumptions:** Real NASA POWER records for Seville (`TB-3`) show that spring 2018 was anomalously wet and cool ($z_{K_s} = -0.95$, $z_{\text{VPD}} = -0.67$) relative to dry 2017. A drought-positive classifier therefore cannot separate wet-spring planting delays from favorable seasons without explicit excess-water / waterlogging detection—explaining why pooled 10-season daily AUROC dropped to 0.568 (LOSO) and 0.605 (LOTO) when heterogeneous failure mechanisms were pooled under a single drought-sign classifier.

### 4.2 Spatial support, thermal interpretation, and reproducibility

Satellite radiometric $\Delta T_{s-a}$ ($750\,\text{m}\text{--}1\,\text{km}$ MODIS/VIIRS or $\sim 0.5^\circ$ MERRA-2 skin temperature) integrates soil and canopy emission and is influenced by bare-soil fraction, emissivity, and aerodynamic resistance—as directly demonstrated by the weaker unstratified $\Delta T_{s-a}$–$H$ correlation at multi-crop rotational `BE-Lon` ($r = 0.104$) compared with uniform maize at `US-Ne1` ($r = 0.579$). Separating real empirical benchmarks (Tables 1–2) from controlled synthetic cloud simulations (Table 3) ensures transparent, reproducible interpretation for operational agricultural meteorology.

---

## 5. Conclusions

Real eddy-covariance observations across four CC-BY-4.0 cropland towers ($n = 3{,}770$ QC days across two continents) confirm that a strictly mass-conservative FAO-56 water balance tracks daily cropland evapotranspiration ($r_s = 0.698$, $\text{RMSE} = 1.49\,\text{mm d}^{-1}$) and that radiometric $\Delta T_{s-a}$ tracks turbulent sensible heat ($r = 0.481$) and evaporative fraction ($r_s = -0.439$). On real NASA POWER and 250 m MODIS `MOD13Q1` records across five regional testbeds, genuinely trained out-of-sample multimodal models improve discrimination over MODIS VCI during severe rainfed droughts (Nakuru 2022 AUROC 0.975 vs. 0.859; Nebraska 2012 AUROC 0.691 vs. 0.670 with a 37-day physical precursor lead), while exposing physical decoupling under groundwater-buffered irrigation and wet-spring crop failures. Controlled synthetic simulations further demonstrate that continuous Kalman observability weighting preserves warning lead time under 20-day cloud gaps.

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

During the preparation of this work, the author used AI-assisted coding and editorial tools to improve manuscript clarity, verify mathematical consistency, and organize reproducible software pipelines. After using these tools, the author reviewed and edited all scientific content, analyses, and code and takes full responsibility for the content of the publication.

## Data and Code Availability

All source code (`src/earth_one_agri/`), reproducible data-retrieval scripts (`scripts/fetch_flux_tower_data.py`, `scripts/fetch_real_testbed_observations.py`), real empirical evaluation scripts (`scripts/run_event_validation.py`, `scripts/run_real_loso_loto_benchmark.py`), controlled synthetic cloud-ablation script (`scripts/run_ablation_benchmark.py`), figure generator (`scripts/generate_figures.py`), 300 DPI figures (`figures/`), 91-test verification reports (`outputs/pytest_v2.1.0_report.txt`, `outputs/pytest_v2.1.0_report.xml`), and cryptographic SHA-256 checksums (`data/data_provenance_manifest.json`) are openly available under an Apache 2.0 license at https://github.com/shubham-exe-web/module_6_agricultural_stress (reconciled AFM submission release `v2.1.0`) and archived on Zenodo under concept DOI `10.5281/zenodo.10842911` (version-specific `v2.1.0` DOI pending final Zenodo minting). Daily CC-BY-4.0 eddy-covariance datasets are retrieved reproducibly from Zenodo DOI `10.5281/zenodo.24085324`, and regional NASA POWER / MODIS `MOD13Q1` datasets are archived in `data/raw/testbeds/`.

---

## References

- Allen, R. G., Pereira, L. S., Raes, D., Smith, M., 1998. Crop evapotranspiration: Guidelines for computing crop water requirements. FAO Irrigation and Drainage Paper 56, Food and Agriculture Organization of the United Nations, Rome.
- Anderson, M. C., Hain, C., Wardlow, B., Pimstein, A., Mecikalski, J. R., Kustas, W. P., 2011. Evaluation of drought indices based on thermal remote sensing of evapotranspiration over the continental United States. *Journal of Climate* 24, 2025–2044.
- Christian, J. I., Basara, J. B., Otkin, J. A., Hunt, E. D., Wakefield, R. A., Flanagan, P. X., Xiao, X., 2019. A methodology for flash drought identification: Application of flash drought frequency across the United States. *Journal of Hydrometeorology* 20, 833–846.
- Funk, C., Peterson, P., Landsfeld, M., Pedreros, D., Verdin, J., Shukla, S., et al., 2015. The climate hazards infrared precipitation with stations—a new environmental record for monitoring extremes. *Scientific Data* 2, 150066.
- Hain, C. R., Crow, W. T., Mecikalski, J. R., Anderson, M. C., Holmes, T., 2011. An intercomparison of available soil moisture estimates from thermal infrared and passive microwave remote sensing and land surface modeling. *Journal of Geophysical Research: Atmospheres* 116, D15107.
- Hengl, T., Mendes de Jesus, J., Heuvelink, G. B. M., Ruiperez Gonzalez, M., Kilibarda, M., Blagotić, A., et al., 2017. SoilGrids250m: Global gridded soil information based on machine learning. *PLoS ONE* 12, e0169748.
- Hersbach, H., Bell, B., Berrisford, P., Hirahara, S., Horányi, A., Muñoz-Sabater, J., et al., 2020. The ERA5 global reanalysis. *Quarterly Journal of the Royal Meteorological Society* 146, 1999–2049.
- Kogan, F. N., 1995. Application of vegetation index and brightness temperature for drought detection. *Advances in Space Research* 15, 91–100.
- Lobell, D. B., Schlenker, W., Costa-Roberts, J., 2011. Climate trends and global crop production since 1980. *Science* 333, 616–620.
- Ortiz-Bobea, A., Ault, T. R., Carrillo, C. M., Chambers, R. G., Lobell, D. B., 2021. Anthropogenic climate change has slowed global agricultural productivity growth. *Nature Climate Change* 11, 306–312.
- Poggio, L., de Sousa, L. M., Batjes, N. H., Heuvelink, G. B. M., Kempen, B., Ribeiro, E., Rossiter, D., 2021. SoilGrids 2.0: producing soil information for the globe with quantified spatial uncertainty. *SOIL* 7, 217–240.
- Portmann, F. T., Siebert, S., Döll, P., 2010. MIRCA2000—Global monthly irrigated and rainfed crop areas around the year 2000: A new high-resolution data set for agricultural and hydrological modeling. *Global Biogeochemical Cycles* 24, GB1011.
- Seneviratne, S. I., Nicholls, N., Easterling, D., Goodess, C. M., Kanae, S., Kossin, J., et al., 2012. Changes in climate extremes and their impacts on the natural physical environment. In: *Managing the Risks of Extreme Events and Disasters to Advance Climate Change Adaptation*, IPCC, Cambridge University Press, pp. 109–230.
- Tucker, C. J., Pinzon, J. E., Brown, M. E., Slayback, D. A., Pak, E. W., Mahoney, R., Vermote, E. F., El Saleous, N., 2005. An extended AVHRR 8-km NDVI dataset compatible with MODIS and SPOT vegetation NDVI data. *International Journal of Remote Sensing* 26, 4485–4498.
- Zeng, Y., Hao, D., Huete, A., Dechant, B., Berry, J., Chen, J. M., et al., 2022. Optical vegetation indices for monitoring terrestrial ecosystems globally. *Nature Reviews Earth & Environment* 3, 477–493.
