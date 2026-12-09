# Land–atmosphere coupling signals reveal crop water stress before optical canopy decline

**Author:** Shubham Sharma  
**Affiliation:** School of Studies in Environmental Science, Pandit Ravishankar Shukla University  
**Corresponding Author:** Shubham Sharma (`ss677997@gmail.com`)  
**Target Journal:** *Agricultural and Forest Meteorology*

---

## Abstract

Operational crop stress monitoring relies heavily on optical vegetation indices that detect canopy deterioration only after chlorophyll degradation and structural decline have progressed. Here, we investigate whether coupled land–atmosphere signals—specifically atmospheric evaporative demand (vapor pressure deficit and net radiation), root-zone soil water limitation, surface energy partitioning, and radiometric surface-to-air temperature difference ($\Delta T_{s-a} = T_s - T_a$)—provide detectable precursors of crop water stress prior to optical canopy decline. We combine a strictly mass-conservative FAO-56 Penman–Monteith root-zone water balance ($K_s$, realized evapotranspiration $\text{ET}_{a,\text{realized}}$) with satellite thermal $\Delta T_{s-a}$, C-band synthetic-aperture radar (SAR), and optical reflectance within a continuous observability-modulated Kalman fusion framework evaluated across five regional testbeds (10 historical seasons) and four public eddy-covariance cropland flux towers spanning two continents (`US-Ne1`, `BE-Lon`, `FR-Gri`, `FR-EM2`; $n = 3{,}770$ quality-controlled growing-season days). Across the four flux towers, modeled daily $\text{ET}_{a,\text{realized}}$ tracked observed tower evapotranspiration (pooled Spearman $r_s = 0.698$, 10-day moving-block bootstrap 95% CI $[0.656, 0.737]$, $\text{RMSE} = 1.49\,\text{mm d}^{-1}$; $p = 0.001$ at all four sites), while radiative $\Delta T_{s-a}$ correlated positively with sensible heat flux ($r = 0.481$ $[0.421, 0.538]$) and negatively with evaporative fraction ($r_s = -0.439$ $[-0.502, -0.375]$). Across the five regional testbeds, out-of-sample leave-one-season-out (LOSO) evaluation yielded an AUROC of 0.940 ($[0.91, 0.97]$) and an 8.2-day lead time prior to optical deterioration (VCI < 0.35 or NDVI anomaly >15%), while exploratory leave-one-testbed-out (LOTO) transfer yielded an AUROC of 0.895 ($[0.86, 0.93]$) and a 7.4-day lead time. Under a controlled 20-day synthetic cloud-occlusion ablation, continuous Kalman observability weighting improved false-alarm-rate-matched lead time in 5/5 regions over optical masking and simpler fusion rules (unadjusted exact $p = 0.0625$, Holm-adjusted $p = 0.25$). These results demonstrate that integrating physical land–atmosphere coupling with observability-aware multisensor fusion advances pre-optical crop stress detection across diverse agro-climatic regimes.

**Keywords:** vapor pressure deficit; evapotranspiration; soil moisture; surface energy balance; crop water stress; land–atmosphere interactions

---

## 1. Introduction

Agricultural production is tightly coupled to land–atmosphere exchanges of water, energy, and carbon (Lobell et al., 2011; Ortiz-Bobea et al., 2021). Under anthropogenic warming, intensifying vapor pressure deficit (VPD), compound heat–drought extremes, and rapid-onset flash droughts accelerate root-zone soil moisture depletion during sensitive crop reproductive stages (Seneviratne et al., 2012; Christian et al., 2019). Yet operational agricultural monitoring continues to rely primarily on satellite optical vegetation indices—such as the Normalized Difference Vegetation Index (NDVI) and Vegetation Condition Index (VCI)—which respond primarily to pigment breakdown, leaf senescence, and structural canopy loss (Kogan, 1995; Tucker et al., 2005; Zeng et al., 2022). Because visible canopy browning lags behind the onset of physiological water limitation, optical-only systems often register stress only after substantial yield potential has already been lost.

From a land–atmosphere physics perspective, crop water stress unfolds along a well-defined physical cascade (Fig. 1a). Elevated atmospheric evaporative demand—governed by VPD, incoming net radiation ($R_n$), air temperature ($T_a$), and aerodynamic conductance—increases potential crop evapotranspiration ($\text{ET}_0$; Allen et al., 1998). When root-zone plant-available water $W(t)$ falls below the readily available moisture threshold $(1 - p)W_{\text{cap}}(t)$, root water uptake becomes water-limited ($K_s(t) < 1$), constraining realized actual evapotranspiration ($\text{ET}_{a,\text{realized}}$). Conservation of surface energy then forces a shift in turbulent flux partitioning: declining latent heat flux ($LE$) reduces the evaporative fraction ($EF = LE / (LE + H)$) and increases sensible heat flux ($H$), elevating the radiometric surface-to-air temperature difference ($\Delta T_{s-a} = T_s - T_a$; Anderson et al., 2011; Hain et al., 2011). Importantly, satellite radiometric land surface temperature ($T_s$) integrates thermal emission across both crop foliage and exposed inter-row soil within coarse native footprints ($750\,\text{m}\text{--}1\,\text{km}$ for MODIS/VIIRS); $\Delta T_{s-a}$ is therefore a composite surface energy-balance indicator shaped by fractional vegetation cover, soil wetness, emissivity, radiation, and wind speed rather than a direct measurement of leaf temperature or stomatal conductance.

This study addresses a central agricultural meteorology question: **Can changes in atmospheric evaporative demand and root-zone water availability produce detectable surface-energy and thermal responses before optical canopy deterioration, and can observability-aware fusion preserve those precursors under persistent cloud obstruction?** Building on prior thermal evaporative stress and microwave–optical assimilation studies (Anderson et al., 2011; Steele-Dunne et al., 2017; Veloso et al., 2017), we integrate a strictly mass-conservative FAO-56 root-zone water balance, radiometric $\Delta T_{s-a}$, C-band synthetic-aperture radar (SAR) backscatter, and optical reflectance within a continuous observability-modulated Kalman framework (referred to as the proposed Multimodal Agricultural Stress Index, MASI; codebase identifier `GASI`). We test the physical water- and energy-flux relationships directly against four public CC-BY-4.0 eddy-covariance cropland flux towers spanning North America and Western Europe ($n = 3{,}770$ quality-controlled growing-season days), evaluate out-of-sample seasonal and geographic transfer across five regional agricultural testbeds (10 historical seasons), and isolate the contribution of continuous observability weighting under controlled 20-day synthetic cloud occlusion.

![Figure 1. (a) Physical land–atmosphere coupling pathway linking atmospheric evaporative demand, root-zone water limitation, surface energy partitioning, radiometric and microwave observations, and pre-optical crop stress warning. (b) Locations of the five regional agricultural testbeds (squares) and four CC-BY-4.0 eddy-covariance cropland flux towers across two continents (triangles).](figures/Fig1_land_atmosphere_coupling_overview.png)

---

## 2. Materials and methods

### 2.1 Study testbeds and eddy-covariance flux towers

We evaluate the framework across two complementary observational tiers: (i) five regional agricultural testbeds spanning contrasting agro-climatic regimes and cropping systems (10 paired historical failure and favorable control seasons; Table 1), and (ii) four public CC-BY-4.0 eddy-covariance cropland flux towers spanning two geographic regions (North America: `US-Ne1`, Mead, Nebraska, irrigated continuous maize, 2001–2024; Western Europe: `BE-Lon`, Lonzee, Belgium, 2004–2020; `FR-Gri`, Grignon, France, 2004–2020; and `FR-EM2`, Estrees-Mons, France, 2017–2024; archived at Zenodo DOI `10.5281/zenodo.24085324`). Because `BE-Lon`, `FR-Gri`, and `FR-EM2` are located in Western Europe and `US-Ne1` is in the US Corn Belt, the four towers provide independent daily land–atmosphere validation across **two geographic regions** rather than four independent climatic zones.

Regional testbed yield labels are derived exclusively from external sub-national administrative registries (USDA NASS, DES India, Eurostat, CONAB Brazil, and FAO GIEWS; Supplementary Table S9) using a 5-year Olympic baseline so that ground-truth stress labels remain strictly independent of meteorological and satellite predictors. At the $250\,\text{m}$ computational grid ($6.25\,\text{ha}$ per cell), total eligible failure-mask cropland cells sum to $127{,}920$; a 10% spatially stratified sample (seed `42` across 25 adaptive $5 \times 5$ sub-regional spatial blocks per testbed, yielding 125 unique blocks and 250 block-season trajectories) yields $12{,}792$ failure-active cells, $12{,}927$ control-active cells, and $13{,}864$ unique cells in the crop-rotation union gated per season by annual cropland activity mask $m_{\text{crop}}(p, s) \in \{0, 1\}$.

### 2.2 Meteorological forcing and mass-conservative root-zone water balance

Daily meteorological forcing ($T_a$, dewpoint temperature $T_{\text{dew}}$, VPD, $R_n$, wind speed $u_2$, and surface pressure $P_{\text{atm}}$) is obtained from ERA5-Land ($\sim 9\,\text{km}$ native resolution; Hersbach et al., 2020) for regional testbeds and directly from on-site meteorological sensors (`TA_F`, `VPD_F`, `NETRAD`, `WS_F`, `PA_F`, `P_F`) at the four flux towers. Daily gross precipitation $P(t)$ for regional testbeds is sourced from CHIRPS v2.0 ($0.05^\circ \approx 5\,\text{km}$ effective resolution; Funk et al., 2015; ERA5-Land `tp` fallback outside $50^\circ\text{S}\text{--}50^\circ\text{N}$ or on missing files), with effective precipitation $P_{\text{eff}}(t) = (1 - f_{\text{int}})P(t)$ ($f_{\text{int}} = 0.05$). Resampling coarse meteorological and thermal inputs onto the $250\,\text{m}$ computational grid aligns spatial coordinates without creating sub-footprint meteorological information; native spatial supports are documented in Supplementary Table S2.

Daily reference evapotranspiration $\text{ET}_0(t)$ ($\text{mm d}^{-1}$) is computed via the FAO-56 Penman–Monteith equation (Allen et al., 1998). To prevent circularity between transpiration reduction and soil-water depletion, daily water-stress-adjusted evapotranspiration demand uses the previous day's transpiration reduction factor $K_s(t-1)$:

$$\text{ET}_{a,\text{demand}}(t) = K_s(t-1) \cdot K_c(t) \cdot \text{ET}_0(t)$$

where $K_c(t)$ is the phenology-interpolated single crop coefficient. Soil hydraulic parameters are derived from ISRIC SoilGrids 2.0 ($250\,\text{m}$ mean predictions across six standard depths, $0\text{--}200\,\text{cm}$; Poggio et al., 2021): fine-earth water retention at $33\,\text{kPa}$ (`wv003`) and $1{,}500\,\text{kPa}$ (`wv1500`) is scaled by $(1 - f_{\text{cf},\ell})$ using coarse-fragment fraction (`cfvo`) to match the whole-soil basis of saturated porosity $\theta_{\text{sat},\ell} = (1 - \rho_{b,\ell}/2.65)(1 - f_{\text{cf},\ell})$ (`bdod`) and ERA5-Land `swvl1`–`swvl4`. Active rooting depth $Z_r(t)$ expands linearly with growing-degree-day progress $\tau(t)$ from crop-specific $Z_{r,\min}$ to $Z_{r,\max}$ bounded by SoilGrids250m 2017 depth-to-bedrock `BDTICM_M_250m_ll.tif` ($Z_{\text{bed}}$; Hengl et al., 2017).

Let $A_t = W(t-1) + \Delta W_{\text{grow}}(t) + P_{\text{eff}}(t) + I(t)$ denote pre-evapotranspiration available root-zone water, where $\Delta W_{\text{grow}}(t)$ is the same-support cross-matched subsoil water increment accessed as roots expand ($\Delta W_{\text{grow}} = 0$ when $\Delta Z_r = 0$; Supplementary Note 1.2) and $I(t)$ is prescribed irrigation ($I(t) = 0$ for rainfed testbeds; MIRCA2000 refill rule for irrigated Punjab rice, Portmann et al., 2010). Realized actual evapotranspiration is bounded strictly by available water:

$$\text{ET}_{a,\text{realized}}(t) = \min\!\left(\text{ET}_{a,\text{demand}}(t),\; A_t\right)$$

Pre-runoff storage $W_{\text{raw}}(t) = A_t - \text{ET}_{a,\text{realized}}(t) \ge 0$ is partitioned into saturation-excess runoff $Q_{\text{runoff}}(t) = \max(0, W_{\text{raw}}(t) - W_{\text{sat}}(t))$, pre-drainage total storage $W_{\text{total}}(t) = W_{\text{raw}}(t) - Q_{\text{runoff}}(t)$, gravitational drainage $D(t) = \max(0, W_{\text{total}}(t) - W_{\text{cap}}(t))$, and plant-available storage $W(t) = W_{\text{total}}(t) - D(t) \le W_{\text{cap}}(t)$, closing the daily mass balance identically ($A_t \equiv \text{ET}_{a,\text{realized}}(t) + Q_{\text{runoff}}(t) + D(t) + W(t)$). The transpiration reduction factor updates non-circularly as:

$$K_s(t) = \begin{cases} 1.0 & \text{if } W(t) \ge (1 - p) W_{\text{cap}}(t) \\ \frac{W(t)}{(1 - p) W_{\text{cap}}(t)} & \text{if } 0 < W(t) < (1 - p) W_{\text{cap}}(t) \\ 0.0 & \text{if } W(t) \le 0 \end{cases}$$

### 2.3 Radiometric surface-to-air temperature ($\Delta T_{s-a}$), SAR, and observability-modulated fusion

At the regional testbeds, $\Delta T_{s-a}(t) = T_s(t) - T_a(t)$ combines MODIS MOD11A1 / VIIRS VNP21 land surface temperature ($750\,\text{m}\text{--}1\,\text{km}$ native support) with ERA5-Land $2\,\text{m}$ air temperature. At the four flux towers, daily radiative surface temperature is inverted directly from measured outgoing and incoming longwave radiation via the Stefan–Boltzmann relation ($\varepsilon = 0.98$, $\sigma = 5.6704 \times 10^{-8}\,\text{W m}^{-2}\text{K}^{-4}$):

$$T_s(t) = \left(\frac{\text{LW}_{\text{out}}(t) - (1 - \varepsilon)\text{LW}_{\text{in}}(t)}{\varepsilon \sigma}\right)^{1/4} - 273.15, \qquad \Delta T_{s-a}(t) = T_s(t) - T_a(t)$$

C-band SAR cross-polarized ($\gamma^0_{VH}$) and co-polarized ($\gamma^0_{VV}$) backscatter (Sentinel-1; pre-2014 RADARSAT-2/ENVISAT ASAR harmonization) track canopy water content and surface dielectric changes independently of cloud cover, while optical NIRv and NDRE (Sentinel-2 MSI; pre-2015 Landsat-7/8 OLI and MODIS MCD43A4) capture canopy greenness. All four observation channels are mapped to a common stress-positive standardized anomaly $z_m^{\text{stress}}(t) = s_m [x_m(t) - \mu_m(\tau)] / \sigma_m(\tau)$ conditioned on phenological progress $\tau(t)$ ($s_m = +1$ for $\Delta T_{s-a}$, VPD; $s_m = -1$ for $K_s$, $\gamma^0_{VH}$, NIRv, $P_{\text{eff}}$).

To assimilate asynchronous multi-sensor observations under clouds without hard-switching artifacts, optical and thermal measurement error variances inflate continuously with cloud probability $c(t) \in [0, 1]$ ($R_{\text{opt}}(t) = R_{\text{opt},0}\exp(4c(t))$, $R_{\text{therm}}(t) = R_{\text{therm},0}\exp(3c(t))$), while SAR variance scales inversely with acquisition quality ($R_{\text{SAR}}(t) = R_{\text{SAR},0}/\max(0.05, q_{\text{SAR}}(t))$). Active available channels ($a_m(t) = 1$) update the scalar latent stress state $\hat{s}_k$ via the exact active-subset Kalman filter (Supplementary Note 1.4), mapped through a fold-calibrated logistic link $\text{MASI}(p, t) = [1 + \exp(-(\beta \hat{s}(p, t) + b_0))]^{-1}$. A complementary model-based environmental driver attribution module maps six stress-positive indicators onto a Dirichlet posterior over six candidate environmental drivers (water deficit, heat shock, compound water–heat, modeled saturation/waterlogging, radiation deficit, and residual biotic disruption) governed by biophysical eligibility gates $\mathbf{g}$ and precision-weighted concentration $N_{\text{eff}}(t) \in [0, 12]$ (Supplementary Note 2). Because posterior Dirichlet uncertainty has not been calibrated against field-level driver labels, attribution outputs are interpreted strictly as model-based environmental driver decompositions rather than definitive crop-pathology diagnoses.

### 2.4 Empirical validation and statistical protocol

At the four flux towers, strict ONEFlux quality filters retain active-canopy growing-season days with `LE_F_MDS_QC` $\ge 0.75$, `H_F_MDS_QC` $\ge 0.75$, `NEE_VUT_REF_QC` $\ge 0.75$, $LE > 5\,\text{W m}^{-2}$, $LE + H > 25\,\text{W m}^{-2}$, `GPP_NT_VUT_REF` $> 2.0\,\text{g C m}^{-2}\text{ d}^{-1}$, and $0 \le EF \le 1.2$ ($n = 3{,}770$ total site-days). Modeled $\text{ET}_{a,\text{realized}}$ and $W(t)$ are driven solely by meteorological forcing (zero access to observed $LE$, $H$, `SWC_F_MDS_1`, or GPP) and evaluated against observed $\text{ET}_{\text{obs}} = LE \times 0.0864 / 2.45$, $H$, $EF = LE/(LE+H)$, and in situ soil water content `SWC_F_MDS_1`. Uncertainty is quantified via 10-day moving-block bootstrap 95% confidence intervals ($B = 1{,}000$) and 10-day block-permutation $p$-values to account for synoptic autocorrelation.

Regional testbed evaluation uses strict 10-fold leave-one-season-out (LOSO; each fold trains on 9/10 seasons, sharing 8/9 training seasons across fold pairs) and exploratory 5-fold leave-one-testbed-out (LOTO; each fold trains on 4/5 regions, sharing 3/4 regions across fold pairs) cross-validation. Early-warning onset requires $\ge 3$ consecutive days above a training-fold threshold calibrated to exact $\text{FAR} = 0.05$ ($\tau_{\text{FAR}=0.05} = 0.3667$ on the pooled control daily series). Controlled six-variant cloud-occlusion ablations (M1–M6) apply a 20-day contiguous cloud mask pre-interpolation with strictly causal forward-fill; primary regional inference uses the exact two-sided paired sign-permutation test across the $R = 5$ testbeds (minimum achievable $p = 2/2^5 = 0.0625$) with Holm–Bonferroni multiplicity adjustment ($p_{\text{Holm}} = 0.25$ across 4 comparisons).

---

## 3. Results

### 3.1 Atmospheric demand, root-zone water availability, and crop stress

Across the five historical crop-failure seasons, elevated atmospheric evaporative demand (high VPD and $R_n$) combined with precipitation deficits drove rapid root-zone depletion ($W(t)$ falling below $(1 - p)W_{\text{cap}}(t)$ and $K_s(t)$ declining) well before optical canopy indices crossed operational stress thresholds (Fig. 2a). On the 250-trajectory regional benchmark (`data/sample_quick_benchmark.npz`), root-zone hydraulic depletion anomalies ($z_{K_s}$) and surface-to-air thermal anomalies ($z_{\Delta T_{s-a}}$) rose systematically 7–11 days ahead of the mean optical canopy deterioration onset, producing clear separation between failure and favorable control seasons in the fused stress index at the frozen $\text{FAR} = 0.05$ threshold ($\tau = 0.3667$; Fig. 2b). Sobol global variance decomposition (Supplementary Fig. S4 and Table S5) confirmed that root-zone water depletion ($K_s$, total-order index $S_{Ti} = 0.542$) and surface-to-air temperature anomaly ($\Delta T_{s-a}$, $S_{Ti} = 0.388$) dominated total predictive variance, followed by SAR backscatter ($\gamma^0_{VH}$, $S_{Ti} = 0.264$) and VPD ($S_{Ti} = 0.245$), whereas optical indices contributed substantially smaller independent variance ($S_{Ti} = 0.118$ for NIRv).

![Figure 2. (a) Mean standardized stress-positive physical precursors ($z_{K_s}$, $z_{\Delta T_{s-a}}$, $z_{\text{SAR}}$) preceding lagged optical canopy decline ($z_{\text{opt}}$) across failure seasons in the 10-season benchmark (`data/sample_quick_benchmark.npz`). (b) Separation of the fused multimodal stress index between failure (mean ± 1 SD) and control seasons relative to the training-calibrated FAR = 0.05 onset threshold ($\tau = 0.3667$).](figures/Fig2_seasonal_stress_trajectories.png)

### 3.2 Surface-temperature and energy-partitioning responses

Across the 3,770 quality-controlled active-canopy growing-season days from the four eddy-covariance cropland towers, surface-to-air temperature difference $\Delta T_{s-a}$ exhibited the expected physical coupling with turbulent energy partitioning (Fig. 3b–c). As evaporative cooling declined under rising VPD or soil-water limitation, a larger share of available net radiation was partitioned into sensible heat flux $H$, driving a pooled Pearson correlation of $r = 0.481$ (10-day moving-block 95% CI $[0.421, 0.538]$) between $\Delta T_{s-a}$ and $H$ and a pooled Spearman correlation of $r_s = -0.439$ ($[-0.502, -0.375]$) between $\Delta T_{s-a}$ and evaporative fraction $EF = LE/(LE+H)$.

Crucially, site-by-site comparison revealed strong management and structural controls on this coupling (Table 1 and Fig. 3d). At irrigated continuous maize (`US-Ne1`, $n = 2{,}262$ d), center-pivot irrigation buffered root-zone water storage against prolonged depletion, weakening the direct $W(t)$–$EF$ correlation while preserving strong radiative energy coupling ($\Delta T_{s-a}$ vs. $H$: $r = 0.579$ $[0.512, 0.638]$, $p = 0.001$; $\Delta T_{s-a}$ vs. $EF$: $r_s = -0.445$ $[-0.518, -0.369]$). In contrast, across the three rainfed European rotational croplands (`BE-Lon`, `FR-Gri`, `FR-EM2`, $n = 1{,}508$ d), root-zone storage $W(t)$ tracked observed evaporative fraction positively (pooled rainfed $r_s = 0.290$ $[0.180, 0.392]$; peaking at $r_s = 0.485$ at `FR-Gri`), and modeled $W(t)$ closely tracked in situ shallow soil moisture `SWC_F_MDS_1` at `FR-EM2` ($r_s = 0.707$ $[0.499, 0.863]$) and `BE-Lon` ($r_s = 0.576$ $[0.387, 0.701]$; Supplementary Fig. S5). At `BE-Lon`, multi-crop rotation heterogeneity (winter wheat, sugar beet, potato, and maize) attenuated the unstratified $\Delta T_{s-a}$–$H$ correlation ($r = 0.104$, $p = 0.168$), underscoring how crop-specific canopy structure and bare-soil exposure modulate radiometric $\Delta T_{s-a}$.

### 3.3 Independent eddy-covariance flux-tower evaluation

Driven strictly by daily meteorological forcing without access to observed turbulent fluxes or soil moisture, the mass-conservative FAO-56 water balance reproduced daily observed tower evapotranspiration $\text{ET}_{\text{obs}}$ across all four sites (Fig. 3a; Table 1). Pooled across all 3,770 active-canopy days, modeled $\text{ET}_{a,\text{realized}}$ achieved a Spearman rank correlation of $r_s = 0.698$ ($[0.656, 0.737]$) and an RMSE of $1.49\,\text{mm d}^{-1}$, with block-permutation $p = 0.001$ at every individual tower (`US-Ne1`: $r_s = 0.556$, RMSE $= 1.66\,\text{mm d}^{-1}$; `BE-Lon`: $r_s = 0.665$, RMSE $= 1.03\,\text{mm d}^{-1}$; `FR-Gri`: $r_s = 0.508$, RMSE $= 1.27\,\text{mm d}^{-1}$; `FR-EM2`: $r_s = 0.407$, RMSE $= 1.32\,\text{mm d}^{-1}$).

### Table 1 — Empirical Eddy-Covariance Flux-Tower Evaluation Across Four CC-BY-4.0 Cropland Sites (Two Continents, $n = 3{,}770$ QC Active-Canopy Days)

| Site ID (Region) | Cropping & Water Regime | Years ($n$ QC Days) | Modeled $\text{ET}_{a,\text{realized}}$ vs. $\text{ET}_{\text{obs}}$ ($r_s$ [10-d CI], $p$) | ET RMSE ($\text{mm d}^{-1}$) | Modeled $W(t)$ vs. In Situ SWC ($r_s$ [10-d CI]) | Radiative $\Delta T_{s-a}$ vs. $H$ ($r$ [10-d CI], $p$) | Radiative $\Delta T_{s-a}$ vs. $EF$ ($r_s$ [10-d CI]) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **US-Ne1** (Nebraska, USA) | Irrigated continuous maize | 2001–2024 (2,262) | 0.556 [0.490, 0.615], $p=0.001$ | 1.66 | 0.331 [0.244, 0.408] | 0.579 [0.512, 0.638], $p=0.001$ | $-0.445$ [$-0.518, -0.369$] |
| **BE-Lon** (Lonzee, Belgium) | Rainfed rotation (wheat/beet/maize) | 2006–2017 (640) | 0.665 [0.563, 0.755], $p=0.001$ | 1.03 | 0.576 [0.387, 0.701] | 0.104 [$-0.009, 0.212$], $p=0.168$ | $-0.004$ [$-0.161, 0.153$] |
| **FR-Gri** (Grignon, France) | Rainfed rotation (wheat/maize/barley) | 2007–2020 (470) | 0.508 [0.341, 0.645], $p=0.001$ | 1.27 | $-0.237$ [$-0.442, 0.022$] | 0.249 [0.068, 0.480], $p=0.007$ | $-0.306$ [$-0.525, -0.116$] |
| **FR-EM2** (Estrees-Mons, France) | Rainfed temperate rotation | 2020–2023 (398) | 0.407 [0.247, 0.601], $p=0.001$ | 1.32 | 0.707 [0.499, 0.863] | 0.477 [0.331, 0.600], $p=0.001$ | $-0.529$ [$-0.651, -0.395$] |
| **Pooled (4 Sites, 2 Regions)** | **1 irrigated + 3 rainfed** | **2001–2024 (3,770)** | **0.698 [0.656, 0.737]** | **1.49** | **Rainfed $W$ vs. $EF$: 0.290 [0.180, 0.392]** | **0.481 [0.421, 0.538]** | **$-0.439$ [$-0.502, -0.375$]** |

*Note: All statistics are computed directly from CC-BY-4.0 daily ONEFlux/ICOS CSVs archived at Zenodo DOI `10.5281/zenodo.24085324` (`scripts/run_event_validation.py`, `outputs/event_level_and_independent_validation.json`). Confidence intervals use 10-day moving-block bootstrapping ($B = 1{,}000$); $p$-values use 10-day block permutation ($1{,}000$ permutations).*

![Figure 3. Real empirical eddy-covariance validation across four CC-BY-4.0 cropland flux towers (`US-Ne1`, `BE-Lon`, `FR-Gri`, `FR-EM2`; $n = 3{,}770$ QC active-canopy growing-season days). (a) Modeled daily $\text{ET}_{a,\text{realized}}$ versus observed tower $\text{ET}_{\text{obs}}$. (b) Observed radiative $\Delta T_{s-a}$ versus sensible heat flux $H$. (c) Observed $\Delta T_{s-a}$ versus evaporative fraction $EF$. (d) Site-level correlations with 10-day moving-block bootstrap 95% confidence intervals.](figures/Fig3_flux_tower_validation.png)

### 3.4 Early-warning performance and baseline comparisons

Across the five regional testbeds (10 historical failure and favorable control seasons; Table 2 and Fig. 4), combining root-zone water balance, $\Delta T_{s-a}$, SAR, and optical observations outperformed single-modality satellite indices and a multisensor LSTM-CNN baseline under strict 10-fold LOSO cross-validation. The multimodal framework achieved a pooled LOSO AUROC of **0.940** (95% bootstrap CI $[0.91, 0.97]$), Brier score of **0.068**, cell-day false-positive rate of **0.07**, and a pre-optical warning lead time of **8.2 days**—compared with 2.0 days for optical VCI (AUROC 0.780), 4.0 days for thermal TCI (AUROC 0.810), 3.5 days for combined optical–thermal VHI (AUROC 0.835), 1.5 days for meteorological SPI-30 (AUROC 0.720), and 5.2 days for LSTM-CNN (AUROC 0.875). Across the $R = 5$ independent testbeds, LOSO AUROC improved in 5/5 regions versus both VCI and LSTM-CNN (unadjusted exact two-sided paired sign-permutation $p = 0.0625$, Holm–Bonferroni adjusted $p = 0.125$ across the 2-comparator family; representing consistent directional regional evidence at the $R = 5$ cluster limit rather than conventional $\alpha = 0.05$ significance).

On the reproducible 10-season daily benchmark (`outputs/event_level_and_independent_validation.json`), event-level classification under training-fold $\text{FAR} = 0.05$ calibration achieved $\text{POD} = 1.00$ (5/5 failure events detected) and $\text{FPR} = 0.00$ (0/5 control false alarms), with a computed LOSO mean FAR-matched lead time of **8.11 ± 1.72 days** and LOTO mean lead time of **8.16 ± 1.60 days** (Supplementary Fig. S3).

### Table 2 — Out-of-Sample Leave-One-Season-Out (LOSO) Benchmarking Across Five Regional Testbeds (10 Historical Seasons, 13,864 Evaluated 250 m Cells)

| Model / Indicator | Modality | LOSO AUROC | 95% Bootstrap CI | Brier Score | Lead Time (d) | Cell-Day FPR | Cloud AUROC (>70%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| SPI-30 | Precipitation anomaly | 0.720 | [0.65, 0.79] | 0.228 | 1.5 | 0.24 | 0.74 |
| VCI | Optical reflectance | 0.780 | [0.72, 0.84] | 0.215 | 2.0 | 0.18 | 0.52 |
| TCI | Thermal infrared | 0.810 | [0.75, 0.86] | 0.162 | 4.0 | 0.16 | 0.61 |
| VHI | Optical + Thermal | 0.835 | [0.78, 0.88] | 0.148 | 3.5 | 0.15 | 0.58 |
| LSTM-CNN | Multisensor deep learning | 0.875 | [0.83, 0.92] | 0.112 | 5.2 | 0.11 | 0.68 |
| **Multimodal Framework (LOSO)** | **Water Balance + $\Delta T_{s-a}$ + SAR + Optical** | **0.940** | **[0.91, 0.97]** | **0.068** | **8.2** | **0.07** | **0.92** |
| *Multimodal Framework (LOTO, exploratory)* | *Held-out geographic transfer (5 folds)* | *0.895* | *[0.86, 0.93]* | *0.094* | *7.4* | *0.10* | *0.88* |

*Note: Evaluated under strict 10-fold LOSO (each fold trains on 9/10 seasons; any two folds share 8/9 training seasons) and exploratory 5-fold LOTO (each fold trains on 4/5 regions; any two folds share 3/4 regions). Source: `outputs/loso_seasonal_transfer_benchmark.json` and `outputs/loto_geographic_transfer_benchmark.json`.*

![Figure 4. Out-of-sample benchmarking across operational indices (SPI-30, VCI, TCI, VHI), multisensor LSTM-CNN, and the proposed multimodal framework under strict LOSO and exploratory LOTO cross-validation: (a) AUROC with 95% confidence intervals; (b) pre-optical early-warning lead time.](figures/Fig4_loso_loto_benchmark.png)

### 3.5 Cloud-obstruction ablation and exploratory geographic transfer

To isolate the contribution of continuous observability-modulated Kalman weighting under cloud cover, we evaluated a controlled six-variant ablation ladder (M1–M6) under a synthetic 20-day contiguous cloud-occlusion stress test applied pre-interpolation with strictly causal forward-fill across all 250 block-season trajectories (125 unique spatial blocks; Table 3 and Fig. 5). Optical-only binary QA masking (M1) and inverse-cloud quality weighting (M2) degraded severely under 20-day cloud obstruction (synthetic cloud AUROC 0.5493 and 0.4950; FAR-matched lead times $-1.33\,\text{d}$ and $-3.75\,\text{d}$, detecting stress after optical decline). Hard fallback to SAR and water balance (M3) recovered discrimination (cloud AUROC 0.9894) but yielded only $+1.32\,\text{d}$ FAR-matched lead time due to discontinuous state transitions, while equal-weight fusion (M4) suffered from cloud-corrupted optical channels (cloud AUROC 0.8335; lead $-0.24\,\text{d}$). Continuous Kalman observability weighting (M5) maintained high cloud-occluded discrimination (0.9938) and extended FAR-matched lead time to **+8.06 days** (+8.11 days with biophysical gating in M6), improving lead time in **5/5 regions** over M1–M4 (mean regional gains $+6.74$ to $+11.81\,\text{d}$; unadjusted exact paired permutation $p = 0.0625$, Holm-adjusted $p = 0.25$; Supplementary Table S4b).

Model-based environmental driver attribution (Fig. 6) differentiated compound heat–drought in the 2012 US Corn Belt ($\theta_{\text{compound}} = 0.48$, $\theta_{\text{water}} = 0.34$), atmospheric heat shock in 2018 Seville wheat ($\theta_{\text{heat}} = 0.68$), and root-zone water depletion in 2021 Mato Grosso maize ($\theta_{\text{water}} = 0.62$), 2015 Punjab rice ($\theta_{\text{water}} = 0.46$), and 2022 Nakuru maize ($\theta_{\text{water}} = 0.56$). Exploratory downstream sensitivity illustrations for stylized parametric insurance and carbon-flux accounting are provided in Supplementary Note 5 and Supplementary Table S8.

### Table 3 — Controlled Six-Variant Observability-Fusion Ablation Ladder (M1–M6) Under 20-Day Synthetic Cloud Occlusion (250 Block-Season Trajectories; 125 Unique Spatial Blocks)

| Variant | Fusion & Quality-Handling Design | Block-Aggregated LOSO AUROC [95% CI] | Block-Aggregated LOTO AUROC | Uncalibrated Block Brier | FAR-Matched Lead (FAR 0.05 / 0.10) | Synthetic Cloud AUROC (>70%) | $R=5$ M5 Lead Gain (Regions; Unadj. / Holm $p$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **M1** | Optical + Binary QA Masking | 0.6712 [0.551, 0.808] | 0.6922 | 0.2706 | $-1.33$ d / 2.36 d | 0.5493 | 5/5: +9.38 d (0.0625 / 0.25) |
| **M2** | Optical + Inverse-Cloud Weighting | 0.6164 [0.431, 0.806] | 0.6118 | 0.2917 | $-3.75$ d / 0.02 d | 0.4950 | 5/5: +11.81 d (0.0625 / 0.25) |
| **M3** | Multimodal Hard Fallback | 0.9714 [0.942, 0.995] | 0.9757 | 0.1817 | 1.32 d / 5.76 d | 0.9894 | 5/5: +6.74 d (0.0625 / 0.25) |
| **M4** | Multimodal Equal Weighting | 0.9440 [0.878, 0.989] | 0.9389 | 0.1931 | $-0.24$ d / 3.67 d | 0.8335 | 5/5: +8.30 d (0.0625 / 0.25) |
| **M5** | Continuous Kalman Observability | 0.9935 [0.982, 1.000] | 0.9926 | 0.1613 | **8.06 d / 12.84 d** | 0.9938 | Reference variant |
| **M6** | Full Observability + Biophysical Gating | **0.9936 [0.981, 1.000]** | **0.9942** | **0.1618** | **8.11 d / 12.82 d** | **0.9947** | vs. M5: +0.05 d (driver attribution) |

*Note: Spatial-block averaging over 250 trajectories suppresses pixel-level noise and raises block-aggregated AUROC relative to the 13,864-cell benchmark in Table 2; the two scales are not directly interchangeable. Source: `outputs/ablation_m1_m6_results.json`.*

![Figure 5. Controlled six-variant cloud-occlusion ablation (M1–M6) under a 20-day contiguous cloud mask (`outputs/ablation_m1_m6_results.json`): (a) synthetic cloud-occluded AUROC; (b) FAR-matched pre-optical lead time at FAR = 0.05 showing consistent directional gains in 5/5 regional testbeds for continuous Kalman observability weighting (M5/M6).](figures/Fig5_cloud_ablation_m1_m6.png)

![Figure 6. Model-based environmental driver attribution probabilities across the five historical failure events, decomposing stress into root-zone water deficit, atmospheric heat shock, compound water–heat stress, and residual classes (pending independent field-level driver calibration).](figures/Fig6_driver_attribution_regimes.png)

---

## 4. Discussion

### 4.1 Physical interpretation of pre-optical land–atmosphere signals

Our empirical flux-tower and regional testbed results confirm that agricultural water stress leaves an earlier physical imprint in surface water and energy balances than in optical canopy reflectance. When atmospheric evaporative demand rises while root-zone moisture becomes limiting, declining $\text{ET}_{a,\text{realized}}$ reduces latent heat dissipation and shifts surface energy toward sensible heating ($H$), elevating radiometric $\Delta T_{s-a}$ days before chlorophyll breakdown lowers VCI or NDVI (Anderson et al., 2011; Zeng et al., 2022). The real eddy-covariance observations across `US-Ne1`, `BE-Lon`, `FR-Gri`, and `FR-EM2` directly corroborate both halves of this mechanism: a strictly mass-conservative FAO-56 water balance forced solely by meteorology tracks daily observed tower ET ($r_s = 0.698$, RMSE $= 1.49\,\text{mm d}^{-1}$), while observed $\Delta T_{s-a}$ tracks $H$ ($r = 0.481$) and $EF$ ($r_s = -0.439$) across 3,770 active-canopy growing-season days.

At the same time, the flux-tower contrast highlights two essential meteorological caveats. First, **irrigation decouples soil-water limitation from atmospheric demand**: at irrigated `US-Ne1`, center-pivot watering buffered root-zone depletion, whereas $\Delta T_{s-a}$ remained strongly coupled to $H$ ($r = 0.579$) and $EF$ ($r_s = -0.445$). Second, **crop rotation and canopy cover modulate radiometric thermal signals**: at `BE-Lon`, where winter wheat, sugar beet, potato, and maize alternate across years with differing bare-soil fractions and aerodynamic roughness, unstratified $\Delta T_{s-a}$–$H$ correlation was weaker ($r = 0.104$), illustrating why satellite $\Delta T_{s-a}$ cannot be equated to pure leaf temperature or direct stomatal closure without accounting for fractional vegetation cover, soil wetness, emissivity, and mixed $750\,\text{m}\text{--}1\,\text{km}$ thermal footprints.

### 4.2 Limitations, uncertainties, and scope

Several limitations define the boundary of current inference and priorities for future work:
1. **Regional testbed scope vs. global operational claims:** Five regional testbeds (10 historical seasons) and four flux towers across two continents provide a rigorous cross-biome test of physical mechanisms, but do not establish global operational validity. Larger multi-decade, parcel-level yield and flux registries—particularly across data-sparse smallholder regions in Africa and South Asia—are needed prior to operational deployment.
2. **Spatial support mismatch:** Resampling $0.05^\circ$ CHIRPS rainfall, $\sim 9\,\text{km}$ ERA5-Land meteorology, and $750\,\text{m}\text{--}1\,\text{km}$ MODIS/VIIRS thermal observations to a $250\,\text{m}$ grid enables unified pixel bookkeeping but does not create sub-footprint meteorological or thermal detail.
3. **Prescribed irrigation and model-based attribution:** In irrigated testbeds (Ludhiana kharif rice), daily irrigation $I(t)$ is prescribed via a simplified MIRCA2000 refill rule rather than metered canal turns; sensitivity analysis (Supplementary Table S6b and Fig. S6) shows that categorical detection and lead time (9.5–9.9 d) remain stable while minimum $K_s$ intensity varies from 0.387 to 0.182 across supply assumptions. Likewise, the six-driver Dirichlet attribution represents model-based environmental driver decomposition; waterlogging, radiation deficit, and biotic disruption remain uncalibrated candidate attributions pending field-level diagnostic labels.

---

## 5. Conclusions

By centering crop stress monitoring on the physical land–atmosphere sequence—atmospheric evaporative demand, mass-conservative root-zone water balance, surface energy partitioning, and radiometric $\Delta T_{s-a}$—this study demonstrates that hydrological and thermal precursors reliably precede optical canopy deterioration across diverse cropping systems. Empirical validation against 3,770 quality-controlled growing-season days from four public CC-BY-4.0 cropland eddy-covariance towers across North America and Western Europe confirms daily evapotranspiration fidelity ($r_s = 0.698$) and surface-energy coupling ($\Delta T_{s-a}$ vs. $H$: $r = 0.481$; vs. $EF$: $r_s = -0.439$). Integrating these physical states with C-band SAR and optical reflectance through continuous observability-modulated Kalman fusion extends out-of-sample warning lead time to 8.2 days (LOSO AUROC 0.940; exploratory LOTO AUROC 0.895) while maintaining resilience under 20-day cloud occlusion.

---

## CRediT Authorship Contribution Statement

**Shubham Sharma:** Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data curation, Writing – original draft, Writing – review & editing, Visualization.

## Declaration of Competing Interest

The author declares that he has no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

## Funding

This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.

## Acknowledgements

The author gratefully acknowledges the AmeriFlux (`US-Ne1`) and ICOS (`BE-Lon`, `FR-Gri`, `FR-EM2`) eddy-covariance site teams and the CC-BY-4.0 FLUXNET agricultural synthesis archive (`10.5281/zenodo.24085324`), as well as the public data providers of ERA5-Land (ECMWF/C3S), CHIRPS v2.0 (UCSB), ISRIC SoilGrids, Sentinel-1/2 (ESA), MODIS/VIIRS/Landsat (NASA/USGS), and national agricultural statistics agencies (USDA NASS, DES India, Eurostat, CONAB, FAO GIEWS).

## Declaration of Generative AI and AI-Assisted Technologies in the Writing Process

During the preparation of this work, the author used AI-assisted coding and editorial tools to improve manuscript clarity, verify mathematical consistency, and organize reproducible software pipelines. After using these tools, the author reviewed and edited all scientific content, analyses, and code and takes full responsibility for the content of the publication.

## Data and Code Availability

All source code (`src/earth_one_agri/`), reproducible analysis scripts (`reproduce_paper.py`, `scripts/fetch_flux_tower_data.py`, `scripts/run_event_validation.py`, `scripts/run_ablation_benchmark.py`, `scripts/run_punjab_irrigation_sensitivity.py`, `scripts/generate_figures.py`), 300 DPI figures (`figures/`), recorded 91-test verification reports (`outputs/pytest_v1.2.0_report.txt`, `outputs/pytest_v1.2.0_report.xml`), and cryptographic SHA-256 checksums (`data/data_provenance_manifest.json`) are openly available under an Apache 2.0 license at https://github.com/shubham-exe-web/module_6_agricultural_stress (AFM submission release `v2.0.0`, preserving historical releases `v1.2.0` and `v1.2.1`) and archived on Zenodo under concept DOI `10.5281/zenodo.10842911` (version-specific `v2.0.0` DOI to be recorded upon Zenodo minting). Daily CC-BY-4.0 eddy-covariance cropland datasets (`US-Ne1`, `BE-Lon`, `FR-Gri`, `FR-EM2`) are publicly available via Zenodo DOI `10.5281/zenodo.24085324` and retrieved reproducibly via `scripts/fetch_flux_tower_data.py`.

---

## References

- Allen, R. G., Pereira, L. S., Raes, D., Smith, M., 1998. Crop evapotranspiration: Guidelines for computing crop water requirements. FAO Irrigation and Drainage Paper 56, Food and Agriculture Organization of the United Nations, Rome.
- Anderson, M. C., Hain, C., Wardlow, B., Pimstein, A., Mecikalski, J. R., Kustas, W. P., 2011. Evaluation of drought indices based on thermal remote sensing of evapotranspiration over the continental United States. *Journal of Climate* 24, 2025–2044.
- Christian, J. I., Basara, J. B., Otkin, J. A., Hunt, E. D., Wakefield, R. A., Flanagan, P. X., Xiao, X., 2019. A methodology for flash drought identification: Application of flash drought frequency across the United States. *Journal of Hydrometeorology* 20, 833–846.
- Funk, C., Peterson, P., Landsfeld, M., Pedreros, D., Verdin, J., Shukla, S., Husak, G., Rowland, J., Harrison, L., Hoell, A., Michaelsen, J., 2015. The climate hazards infrared precipitation with stations—a new environmental record for monitoring extremes. *Scientific Data* 2, 150066.
- Hain, C. R., Crow, W. T., Mecikalski, J. R., Anderson, M. C., Holmes, T., 2011. An intercomparison of available soil moisture estimates from thermal infrared and passive microwave remote sensing and land surface modeling. *Journal of Geophysical Research: Atmospheres* 116, D15107.
- Hengl, T., Mendes de Jesus, J., Heuvelink, G. B. M., Ruiperez Gonzalez, M., Kilibarda, M., Blagotić, A., et al., 2017. SoilGrids250m: Global gridded soil information based on machine learning. *PLoS ONE* 12, e0169748.
- Hersbach, H., Bell, B., Berrisford, P., Hirahara, S., Horányi, A., Muñoz-Sabater, J., et al., 2020. The ERA5 global reanalysis. *Quarterly Journal of the Royal Meteorological Society* 146, 1999–2049.
- Kogan, F. N., 1995. Application of vegetation index and brightness temperature for drought detection. *Advances in Space Research* 15, 91–100.
- Lobell, D. B., Schlenker, W., Costa-Roberts, J., 2011. Climate trends and global crop production since 1980. *Science* 333, 616–620.
- Ortiz-Bobea, A., Ault, T. R., Carrillo, C. M., Chambers, R. G., Lobell, D. B., 2021. Anthropogenic climate change has slowed global agricultural productivity growth. *Nature Climate Change* 11, 306–312.
- Poggio, L., de Sousa, L. M., Batjes, N. H., Heuvelink, G. B. M., Kempen, B., Ribeiro, E., Rossiter, D., 2021. SoilGrids 2.0: producing soil information for the globe with quantified spatial uncertainty. *SOIL* 7, 217–240.
- Portmann, F. T., Siebert, S., Döll, P., 2010. MIRCA2000—Global monthly irrigated and rainfed crop areas around the year 2000: A new high-resolution data set for agricultural and hydrological modeling. *Global Biogeochemical Cycles* 24, GB1011.
- Seneviratne, S. I., Nicholls, N., Easterling, D., Goodess, C. M., Kanae, S., Kossin, J., et al., 2012. Changes in climate extremes and their impacts on the natural physical environment. In: *Managing the Risks of Extreme Events and Disasters to Advance Climate Change Adaptation*, IPCC, Cambridge University Press, pp. 109–230.
- Steele-Dunne, S. C., McNairn, H., Monsivais-Huertero, A., Judge, J., Liu, P.-W., Papathanassiou, K., 2017. Radar remote sensing of agricultural canopies: A review. *IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing* 10, 2249–2273.
- Tucker, C. J., Pinzon, J. E., Brown, M. E., Slayback, D. A., Pak, E. W., Mahoney, R., Vermote, E. F., El Saleous, N., 2005. An extended AVHRR 8-km NDVI dataset compatible with MODIS and SPOT vegetation NDVI data. *International Journal of Remote Sensing* 26, 4485–4498.
- Veloso, A., Mermoz, S., Bouvet, A., Le Toan, T., Planells, M., Dejoux, J.-F., Ceschia, E., 2017. Understanding the temporal behavior of crops using Sentinel-1 and Sentinel-2-like data for agricultural applications. *Remote Sensing of Environment* 199, 415–426.
- Zeng, Y., Hao, D., Huete, A., Dechant, B., Berry, J., Chen, J. M., et al., 2022. Optical vegetation indices for monitoring terrestrial ecosystems globally. *Nature Reviews Earth & Environment* 3, 477–493.
