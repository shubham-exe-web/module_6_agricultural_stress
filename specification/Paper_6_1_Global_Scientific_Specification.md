# Earth One — Paper 6.1: Global Agricultural Stress Detection (GASI)
## Frozen v1.0 Scientific Specification & Architectural Blueprint

---

## 1. Executive Summary & Formal Claim

### 1.1 Formal Claim
> **Earth One provides a globally transferable, phenology-normalized, multimodal agricultural stress detection system that estimates abnormal crop-state deviation relative to locally expected conditions, operates through a dual-resolution global-to-local architecture, and is evaluated under geographic and continental zero-shot transfer.**

### 1.2 Core Architectural Principles
1. **Stress is an Anomaly, Not an Absolute Value**: Replaces raw vegetation index thresholding ($\text{NDVI} < X$) with a phenology-normalized deviation from expected biophysical functioning.
2. **Dual-Tier Spatial Hierarchy**:
   - **GASSL (Global Agricultural Stress Screening Layer)**: Operational $250\,\text{m}$ continuous global cropland monitoring.
   - **ASRL (Agricultural Stress Refinement Layer)**: Targeted $10\text{--}20\,\text{m}$ Sentinel-1/Sentinel-2 refinement around detected hotspots.
3. **Continuous Latent Stress State**: Operates as a daily rolling state estimator with asynchronous assimilation of Earth Observation (EO) passes, recognizing that crop physiological stress is a continuous state, not a discrete image snapshot.
4. **Hybrid Biophysical-ML Baseline**: Grounded by a reduced-order biophysical crop-state prior ($Y_{\text{phys}}$) coupled to a residual machine learning correction ($\Delta Y_{\text{ML}}$).
5. **Probabilistic Multi-Attribute Output**: Replaces single scalar indices with an explicit 4-tuple:
   $$\mathbf{S}(p, t) = \big\langle P(\text{stress}), \; S(\text{severity}), \; D(\text{duration}), \; C(\text{confidence}) \big\rangle$$

---

## 2. Mathematical Formulation of GASI & Latent State Dynamics

```
                                  TIME (Daily Stepping)
                   t-1                      t                      t+1
                    │                       │                       │
ERA5-Land Forcing   │                       │                       │
(VPD, P, T, Rad) ───┼───────────────►───────┼───────────────►───────┼───►
                    │                       │                       │
                    ▼                       ▼                       ▼
Continuous Latent   ┌───────────────┐       ┌───────────────┐       ┌───────────────┐
Stress State        │    s(p, t-1)  │──────►│     s(p, t)   │──────►│    s(p, t+1)  │
                    └───────────────┘       └───────┬───────┘       └───────────────┘
                                                    │
                                                    │  Asynchronous Satellite
                                                    │  Update (when available)
                                                    ▼
                                            ┌───────────────┐
                                            │ Assimilation  │◄─── [Sentinel-2 (5d)]
                                            │ & Innovation  │◄─── [Sentinel-1 SAR (6d)]
                                            └───────┬───────┘◄─── [Thermal / LST (1-8d)]
                                                    │
                                                    ▼
                                            ┌────────────────────────────────┐
                                            │ GASI Probabilistic 4-Tuple     │
                                            │ ⟨P(stress), S, D, C⟩           │
                                            └────────────────────────────────┘
```

### 2.1 The Latent Stress State Space
Agricultural stress is formulated as a continuous latent dynamic system. For each agricultural grid point $p = (x, y)$ at day $t$:

$$\mathbf{s}(p, t) = \mathbf{f}\big(\mathbf{s}(p, t-1), \mathbf{M}(p, t), \Phi(p, t)\big) + \mathbf{w}(p, t)$$

Where:
- $\mathbf{s}(p, t) \in \mathbb{R}^{d_s}$: Latent agricultural physiological state vector (representing canopy moisture status, effective chlorophyll pool, and transpirational health).
- $\mathbf{M}(p, t) \in \mathbb{R}^{d_m}$: Daily meteorological forcing from ERA5-Land (2m maximum temperature $T_{\max}$, vapor pressure deficit $\text{VPD}$, downwelling shortwave radiation $R_s$, precipitation $P$, and root-zone soil moisture $\theta_{\text{rz}}$).
- $\Phi(p, t) \in [0, 1]$: Localized phenological stage ($\text{SOS} = 0$, $\text{Peak} = 0.5$, $\text{EOS} = 1.0$), fitted via localized double-logistic harmonic curves from long-term climatology.
- $\mathbf{w}(p, t) \sim \mathcal{N}(0, \mathbf{Q})$: State process noise.

### 2.2 Hybrid Biophysical-ML Baseline Prior
To ensure physical plausibility across unobserved biomes, the expected non-stressed baseline state $\hat{\mathbf{Y}}(p, t)$ is modeled as:

$$\hat{\mathbf{Y}}(p, t) = \mathbf{Y}_{\text{phys}}(p, t) + \Delta \mathbf{Y}_{\text{ML}}\big(\Phi(p, t), \mathbf{C}(p), \mathbf{M}_{30\text{d}}(p, t)\big)$$

#### (a) Reduced Biophysical Prior ($\mathbf{Y}_{\text{phys}}$)
A reduced-order water-energy-phenology model computing:
1. **Potential Transpiration & Water Balance**:
   $$\text{ET}_0(p, t) = \text{Penman-Monteith}(\mathbf{M}(p, t))$$
   $$W(p, t) = \min\big(W_{\text{cap}}(p), \; W(p, t-1) + P(p, t) - \text{ET}_a(p, t)\big)$$
   Where $W_{\text{cap}}$ is derived from SoilGrids 250m Available Water Capacity (AWC).
2. **Relative Transpiration Ratio**:
   $$K_s(p, t) = \frac{\text{ET}_a(p, t)}{\text{ET}_0(p, t)} = f\left(\frac{W(p, t)}{W_{\text{cap}}(p)}\right) \in [0, 1]$$
3. **Reference Biomass/Canopy Trajectory**:
   $$\text{LAI}_{\text{phys}}(p, t) = \text{LAI}_{\max}(p) \cdot \Phi_{\text{logistic}}(t; \text{SOS}, \text{EOS}) \cdot K_s(p, t)$$

#### (b) ML Residual Model ($\Delta \mathbf{Y}_{\text{ML}}$)
A lightweight spatiotemporal residual network that predicts empirical deviations driven by complex canopy structures, soil-canopy radiative transfer discrepancies, and regional agricultural practices:
$$\Delta \mathbf{Y}_{\text{ML}} = \mathcal{G}_{\theta}\big(\mathbf{C}(p), \Phi(p, t), \mathbf{M}_{30\text{d}}(p, t)\big)$$
Where $\mathbf{C}(p)$ includes soil texture, slope, topographic wetness index (TWI), and 20-year median NDVI/NIRv climatology.

### 2.3 Asynchronous Satellite Observation Assimilation
Satellite passes arrive intermittently. When observation $\mathbf{Z}(p, t_k)$ arrives at day $t_k$:

$$\mathbf{Z}(p, t_k) = \mathbf{H}(p, t_k) \mathbf{s}(p, t_k) + \mathbf{v}(p, t_k), \quad \mathbf{v} \sim \mathcal{N}(0, \mathbf{R}(p, t_k))$$

The observation vector fuses available channels:
$$\mathbf{Z}(p, t_k) = \begin{bmatrix} \mathbf{y}_{\text{optical}} & (\text{Sentinel-2 B4, B8, B8A, B11, B12, NIRv, NDRE}) \\ \mathbf{y}_{\text{SAR}} & (\text{Sentinel-1 } \gamma^0_{VV}, \gamma^0_{VH}, \text{Ratio } VH/VV, \text{RVI}) \\ \mathbf{y}_{\text{thermal}} & (\text{MODIS / VIIRS / Landsat / ECOSTRESS LST Anomaly } \Delta T) \end{bmatrix}$$

The **Innovation Vector** (the biophysical anomaly) is:
$$\boldsymbol{\varepsilon}(p, t_k) = \mathbf{Z}(p, t_k) - \mathbf{H}\hat{\mathbf{Y}}(p, t_k)$$

Observation error covariance $\mathbf{R}(p, t_k)$ is dynamic:
- Under cloudy optical scenes (QA cloud/shadow flag active), optical band weights drop to $\infty$, and SAR ($\gamma^0_{VH/VV}$) + thermal/reanalysis weights dominate.

### 2.4 The Probabilistic GASI Output Tuple
Rather than a single heuristic value, Earth One outputs the 4-tuple:

$$\mathbf{S}(p, t) = \big\langle P(\text{stress}), \; S(\text{severity}), \; D(\text{duration}), \; C(\text{confidence}) \big\rangle$$

#### 1. Stress Probability $P(\text{stress}) \in [0, 1]$:
The posterior probability that the pixel is experiencing non-random physiological deficit:
$$P(\text{stress})(p, t) = \sigma\left( \mathbf{w}^T \boldsymbol{\varepsilon}^-(p, t) - \beta_{\text{biome}}(p) \right)$$
Where $\boldsymbol{\varepsilon}^-$ is the rectified negative biophysical anomaly (penalizing loss of chlorophyll, canopy moisture, transpirational cooling, and backscatter, while discarding surplus greening).

#### 2. Stress Severity $S(\text{severity}) \in [0, 1]$:
Normalized magnitude of the biophysical shortfall relative to the historical variance $\sigma_{\text{hist}}^2(p, \Phi)$:
$$S(\text{severity})(p, t) = \min\left(1.0, \; \frac{1}{K}\sum_{k=1}^{K} \frac{|\varepsilon_k^-(p, t)|}{2.5 \cdot \sigma_{k, \text{hist}}(p, \Phi)}\right)$$

#### 3. Stress Duration $D(\text{duration}) \in \mathbb{N}$ (days):
Continuous count of consecutive days where $P(\text{stress})(p, t) > \tau_{\text{thresh}}$ (default $\tau = 0.50$):
$$D(p, t) = \begin{cases} D(p, t-1) + 1 & \text{if } P(\text{stress})(p, t) \ge \tau \\ 0 & \text{otherwise} \end{cases}$$

#### 4. Confidence $C(\text{confidence}) \in [0, 1]$:
Information-theoretic measure accounting for sensor recency, cloud masking, and spatial coherence:
$$C(p, t) = \exp\left(-\frac{t - t_{\text{last\_obs}}}{\lambda_{\text{decay}}}\right) \cdot (1 - f_{\text{cloud\_noise}}) \cdot \Omega_{\text{spatial\_coherence}}(p)$$

---

## 3. Operational Dual-Tier Spatial Architecture

```
                      🌍 GLOBAL CONTINUOUS CROPLAND (1.6B Hectares)
                                           │
                                           ▼
                 ┌──────────────────────────────────────────────────┐
                 │ GASSL: Global Agricultural Stress Screening Layer│
                 │ 250 m Continuous Raster | Daily Rolling State    │
                 └─────────────────────────┬────────────────────────┘
                                           │
                                     Stress Filter:
                       P(stress) > 0.65 & S > 0.40 & D ≥ 5 days
                                           │
                                           ▼
                                 [ Hotspot Detector ]
                                           │
                                           ▼
                 ┌──────────────────────────────────────────────────┐
                 │ ASRL: Agricultural Stress Refinement Layer       │
                 │ 10–20 m Targeted Mesh | S1 SAR + S2 MSI          │
                 │ Field boundary delineation, within-field variance│
                 └──────────────────────────────────────────────────┘
```

### 3.1 Layer 1: GASSL (250m Screening Grid)
- **Role**: Continuous global scanning, wide-area anomaly detection, regional situational awareness.
- **Coverage**: Global agricultural mask (~1.6 billion hectares).
- **Coordinate Grid**: Global Equal-Area projection (EPSG:6933, EASE-Grid 2.0 or cylindrical equal-area) at $250\,\text{m}$ cell size.
- **Update Frequency**: Daily rolling state update using daily ERA5-Land + asynchronous composited EO updates.
- **Output Classes**: `Normal` ($P < 0.35$), `Watch` ($0.35 \le P < 0.65$), `Moderate Stress` ($0.65 \le P < 0.85$), `Severe Stress` ($P \ge 0.85$).

### 3.2 Layer 2: ASRL (10–20m Refinement Layer)
- **Role**: High-resolution verification, within-field stress parceling, infrastructure/boundary disambiguation.
- **Trigger**: Automatically dispatched when a contiguous cluster of GASSL pixels ($\ge 4$ pixels / $25\,\text{ha}$) triggers `Moderate` or `Severe Stress` for $D \ge 5$ days, or on user-defined priority corridors.
- **Sensors**: Native 10m/20m Sentinel-2 (B2, B3, B4, B8 at 10m; B5, B6, B7, B8A, B11, B12 at 20m) and Sentinel-1 RTC C-Band SAR ($VV, VH$ at 10m).
- **Analytics**: Field-level stress heterogeneity, edge artifact removal, irrigation canal/drainage ditch separation.

---

## 4. Exact Global Datasets & Processing Pipeline

| Data Category | Dataset / Sensor | Native Spatiotemporal Resolution | Processing & Harmonization in Earth One | Role in GASI |
|---|---|---|---|---|
| **Optical** | **Sentinel-2 MSI** (L2A BOA Surface Reflectance) | $10\,\text{m}, 20\,\text{m}$ / 5-day revisit at equator | Cloud masking (Scene Classification Layer SCL + Cloud Score+), BRDF normalization, resampled to $250\,\text{m}$ for GASSL; native for ASRL | Foliar chlorophyll, fractional green cover, NIRv, Red-edge position (NDRE, CI-RE) |
| **Active SAR** | **Sentinel-1 C-Band SAR** (IW GRD) | $10\,\text{m} \times 10\,\text{m}$ / ~6-day revisit | Radiometric Terrain Correction (RTC), speckle filtering (Lee sigma), $\gamma^0_{VV}, \gamma^0_{VH}$, Cross-ratio $VH/VV$, Radar Vegetation Index (RVI) | Cloud-penetrating structural volume, canopy moisture, lodging, soil roughness |
| **Thermal / LST** | **MODIS (MOD11A1/MYD11A1)** + **VIIRS (VNP21A1)** + **ECOSTRESS** | $1\,\text{km} \to 70\,\text{m}$ / Daily to 4-day | Land Surface Temperature (LST) anomaly: $\Delta T = \text{LST} - T_{2\text{m, ERA5}}$ | Stomatal closure, transpirational cooling shutdown, canopy temperature stress |
| **Atmospheric Reanalysis** | **ERA5-Land** (ECMWF) | $0.1^\circ$ (~9 km) / Hourly (1950–present) | Daily aggregations: $T_{\max}, T_{\min}$, VPD, Shortwave Solar Radiation, Total Precipitation, Root-zone soil moisture (0–100 cm) | Daily environmental driving forces, evaporative demand ($\text{ET}_0$), water balance prior |
| **Soil Physical Properties** | **SoilGrids 250m v2.0** (ISRIC) | $250\,\text{m}$ / Static | Sand, Silt, Clay fractions, Bulk density, Soil Organic Carbon, Available Water Capacity (AWC) to 100 cm depth | Edaphic drought buffering capacity, water holding capacity |
| **Cropland Boundaries & Mask** | **ESA WorldCover 10m** + **GLAD Global Cropland Dynamics** | $10\,\text{m} \to 30\,\text{m}$ / Annual | Multi-year consensus crop mask + dynamic annual active cropland filter | Restricts inference strictly to active cropland; masks urban, forest, rangeland, open water |
| **Crop Calendars & Phenology** | **GEOGLAM Global Crop Monitor** + **USDA FAS Calendars** + Long-term MODIS/VIIRS 2000–2025 | $0.25^\circ \to 250\,\text{m}$ / Climatological | Base SOS (Start of Season), POS (Peak), EOS (End of Season) priors | Phenological phase normalization ($\Phi(p, t)$) |

---

## 5. Model Architecture: Hybrid Biophysical Prior + ML Residual Network

```
[SoilGrids 250m: AWC, Texture] 
               │
[ERA5-Land: VPD, Rad, P, T] ──────► ┌──────────────────────────────────────┐
                                    │ Reduced Biophysical Crop Prior       │
[Phenology Stage: Φ(p, t)] ────────►│ (Water balance, ET0, Transpiration Ks)│
                                    └──────────────────┬───────────────────┘
                                                       │
                                        Baseline Physical Expectation Y_phys
                                                       │
[Static Climatology 2000-2025] ───┐                    ▼
[Edaphic & Topographic Context] ──┼─► ┌────────────────────────────────────┐
[Antecedent Meteorology 30d] ────┘   │ Spatiotemporal ML Residual Model   │
                                     │ (ST-Transformer / Mamba Residual)  │
                                     └─────────────────┬──────────────────┘
                                                       │
                                        ML Residual Correction ΔY_ML
                                                       │
                                                       ▼
                                      Expected Healthy State Ŷ(p, t)
                                                       │
[Current Observations: S2 + S1 + LST] ─────────────────┤ (Observed - Expected)
                                                       ▼
                                      Biophysical Anomaly ε(p, t)
                                                       │
                                                       ▼
                                      ┌────────────────────────────────────┐
                                      │ Directional Stress Gating &        │
                                      │ Latent State Filter                │
                                      └────────────────┬───────────────────┘
                                                       │
                                                       ▼
                                      Probabilistic Output Tuple:
                                      ⟨P(stress), S(severity), D, C⟩
```

### Detailed Component Specifications:
1. **Physical Prior Engine**: Computes $Y_{\text{phys}}(p, t)$ using daily water balance and Penman-Monteith transpiration scaling ($K_s \in [0, 1]$).
2. **Spatiotemporal ML Residual Backbone**:
   - A lightweight continuous-time model (Mamba State-Space Model or Spatiotemporal Transformer) trained on non-stressed historical agricultural sequences (filtered for years with normal yield and climate).
   - Inputs: Climatological harmonics, localized soil properties, antecedent 30-day meteorological embeddings.
   - Output: $\Delta \mathbf{Y}_{\text{ML}} \in \mathbb{R}^k$, correcting for complex canopy reflectance and local agronomic practices.
3. **Directional Gating Layer**:
   - Ensures biophysical anomalies are signed and directionally attributed. Surplus greening or unexpected early irrigation is classified as positive vigor (zero stress penalty), whereas negative departures in NIRv/NDRE, suppressed transpirational cooling, and drops in SAR $VH/VV$ backscatter trigger proportional stress penalties.

---

## 6. The 3-Level Generalization Benchmark (The Killer Experiment)

To prove Earth One learns the fundamental biophysics of agricultural distress rather than memorizing geographic locations:

```
Level 1: Random Spatial Holdout
├── Random 20% spatial pixel holdout within training tiles
└── Verifies local interpolation and baseline fitting

Level 2: Regional Agro-Ecological Holdout
├── Withhold entire agricultural basins (e.g., Upper Mississippi Basin, Po Valley, Nile Delta)
└── Verifies cross-watershed and management-invariant transfer

Level 3: Continental Zero-Shot Transfer (The Killer Experiment)
├── Run 1 (Industrial to Smallholder):
│   ├── Train: North America (US Corn Belt/Plains) + Europe (France/Ukraine) + South America (Brazil/Argentina)
│   └── Zero-Shot Test: South Asia (Indo-Gangetic Plain) + Sub-Saharan Africa (Sahel/East Africa) + Australia (Wheatbelt)
└── Run 2 (Bidirectional Verification):
    ├── Train: South Asia + Sub-Saharan Africa + Australia
    └── Zero-Shot Test: North America + Europe + South America
```

### Evaluation Criteria for Zero-Shot Generalization:
- **Zero-Shot Retention Ratio ($\text{RR}_{\text{zero}}$)**:
  $$\text{RR}_{\text{zero}} = \frac{\text{AUROC}_{\text{Zero-Shot Continent}}}{\text{AUROC}_{\text{In-Continent K-Fold}}} \ge 0.85$$
- The system must retain $\ge 85\%$ of its stress discrimination performance when transferred to a continent with completely unobserved field boundaries, farm sizes, crop varieties, and soil structures.

---

## 7. The 4-Tier Ground-Truth Triangulation Framework

Because no single satellite or field dataset provides global ground truth for crop stress, Earth One establishes a rigorous convergence-of-evidence framework:

```
               ┌────────────────────────────────────────────────────────┐
               │         TIER 1: PHYSIOLOGICAL FLUX RESPONSE            │
               │ Verified Agricultural Eddy Covariance Towers           │
               │ Metrics: GPP drop, ET collapse, Latent Heat anomalies  │
               └──────────────────────────┬─────────────────────────────┘
                                          │
               ┌──────────────────────────▼─────────────────────────────┐
               │          TIER 2: REGIONAL CROP PERFORMANCE             │
               │ Sub-national Reported Yield Anomalies (ΔYield)         │
               │ Datasets: USDA NASS, Eurostat NUTS-3, India DES        │
               └──────────────────────────┬─────────────────────────────┘
                                          │
               ┌──────────────────────────▼─────────────────────────────┐
               │       TIER 3: INDEPENDENT EVENT & DISASTER EVIDENCE    │
               │ EM-DAT, USDA Risk Management Agency (RMA) claims,      │
               │ UN OCHA drought appeals, media-documented disasters    │
               └──────────────────────────┬─────────────────────────────┘
                                          │
               ┌──────────────────────────▼─────────────────────────────┐
               │          TIER 4: UNSEEN GEOGRAPHIC TRANSFER            │
               │ Zero-shot continental evaluation across global biomes  │
               └────────────────────────────────────────────────────────┘
```

### 7.1 Tier 1: Agricultural Eddy Covariance Flux Sites
- **Criteria for Site Inclusion**:
  1. Primary land cover must be cultivated cropland (IGBP class 12 or 14).
  2. Minimum of 2 full growing seasons of continuous Level-4 Gap-Filled Net Ecosystem Exchange (NEE), Gross Primary Productivity (GPP), and Latent Heat (LE / ET).
  3. Collocated meteorological measurements (air temperature, net radiation, soil moisture).
- **Networks Screened**: FLUXNET2015, Ameriflux, ICOS Ecosystem, OzFlux.
- **Quantitative Target**: Pearson $r \ge 0.70$ between rolling $\text{GASI}$ and flux-derived Evaporative Stress Index ($\text{ESI} = 1 - \text{ET}/\text{PET}$) during anomalous dry spells.

### 7.2 Tier 2: Sub-National Agricultural Yield Statistics
- **Data Pipeline**:
  - USA: USDA NASS County-level survey yields (maize, soybean, wheat) from 2016 to 2025.
  - Europe: Eurostat NUTS-3 / NUTS-2 yields (soft wheat, maize, barley).
  - India: Ministry of Agriculture Directorate of Economics and Statistics (DES) District-level yields (rice, wheat).
  - Brazil: IBGE PAM (Produção Agrícola Municipal) municipal yields (soybean, maize).
- **Quantitative Target**:
  $$\Delta \text{Yield}_i = \alpha + \beta_1 \int_{\text{SOS}}^{\text{EOS}} \text{GASI}(p, t) \, dt + \beta_2 D_{\max} + \epsilon_i$$
  Integrated seasonal $\text{GASI}$ must explain $\ge 65\%$ ($R^2 \ge 0.65$) of detrended sub-national yield anomalies during stress years, significantly outperforming raw NDVI/VCI anomalies ($p < 0.001$).

### 7.3 Tier 3: Independent Disaster & Indemnity Claims
- **Datasets**:
  - EM-DAT Global Disaster Database (ag drought/flood declarations).
  - USDA Risk Management Agency (RMA) Cause-of-Loss indemnity files (drought, excess moisture, heat indemnities at county level).
- **Quantitative Target**: Precision/Recall AUROC $\ge 0.88$ for detecting federally declared agricultural disaster windows.

---

## 8. Benchmark Agro-Ecological Testbeds

Seven global testbeds selected to maximize climatic and agronomic diversity:

| ID | Testbed Region | Primary Cropping System | Agricultural Structure | Key Stress Regimes |
|---|---|---|---|---|
| **TB-1** | **US Corn Belt & High Plains** (Iowa, Kansas, Nebraska) | Rainfed/irrigated Maize, Soybean, Winter Wheat | Large parcels ($>50\,\text{ha}$), highly mechanized | Flash droughts, heat domes, high VPD, wind lodging |
| **TB-2** | **Indo-Gangetic Plain** (Punjab, Haryana, Bihar, India) | Intensive Rice-Wheat double cropping | Fragmented smallholders ($<1\text{--}2\,\text{ha}$), flood/canal irrigation | Terminal heat stress during grain filling, delayed monsoon onset, groundwater depletion |
| **TB-3** | **Cerrado & Pampas** (Mato Grosso, Brazil; Córdoba, Argentina) | Soybean-Maize (*safrinha*) succession | Large broadacre, tropical/subtropical soils | Late rainy season onset, prolonged dry spells (*veranico*), extreme heat |
| **TB-4** | **Western & Central Europe** (Centre-Val de Loire, France; Danube Basin) | Rainfed Winter Wheat, Barley, Rapeseed, Sunflower | Medium parcels ($10\text{--}50\,\text{ha}$), temperate oceanic/continental | Summer soil moisture deficit, spring frosts, heatwaves |
| **TB-5** | **Sub-Saharan East Africa & Sahel** (Rift Valley, Kenya; Senegal Basin) | Smallholder Maize, Sorghum, Pearl Millet | Highly fragmented, rainfed, low-input | High cloud cover during wet season, erratic monsoons, severe drought spells |
| **TB-6** | **Mekong River Delta** (An Giang, Can Tho, Vietnam) | Triple-cropped irrigated Paddy Rice | Small/medium paddy fields, complex waterways | Salinity intrusion during dry season, monsoonal flash flooding, high cloud cover |
| **TB-7** | **Western Australian Wheatbelt** (Merredin, Esperance) | Broadacre Dryland Winter Wheat, Canola | Very large parcels ($>100\,\text{ha}$), highly variable rainfall | Severe Mediterranean drought, episodic terminal heat shock, frost |

---

## 9. Earth One Agricultural Stress Ledger: Data Schema

The outputs of Paper 6.1 populate the foundational tables of the **Earth One Global Ledger**:

### 9.1 GASSL Daily Raster Grid Tile (Cloud-Optimized GeoTIFF / Zarr)
- **Spatial Resolution**: $250\,\text{m}$ ($0.0025^\circ$)
- **Cadence**: Daily rolling update
- **Bands**:
  1. `GASI_Prob`: $P(\text{stress}) \times 10000$ (UInt16, range 0–10000)
  2. `GASI_Severity`: $S(\text{severity}) \times 10000$ (UInt16, range 0–10000)
  3. `GASI_Duration`: $D(\text{duration})$ in days (UInt16)
  4. `GASI_Confidence`: $C(\text{confidence}) \times 10000$ (UInt16, range 0–10000)
  5. `GASI_Class`: Enum (0=Non-Cropland, 1=Normal, 2=Watch, 3=Moderate Stress, 4=Severe Stress)
  6. `Obs_Age`: Days since last optical/SAR physical observation (UInt8)

### 9.2 Hotspot Event Feature Vector (GeoParquet / PostgreSQL)
- **Feature ID**: `HOTSPOT_{ISO}_{YEAR}_{UUID}`
- **Attributes**:
  - `geometry`: MultiPolygon of contiguous stressed cropland cluster
  - `start_date`: Date when $P(\text{stress}) > 0.65$ initiated
  - `centroid_lat`, `centroid_lon`: Coordinates
  - `affected_cropland_ha`: Total cropland area in cluster
  - `mean_severity`: Area-weighted average severity
  - `peak_gasi`: Maximum observed severity
  - `asrl_triggered`: Boolean (whether 10m ASRL refinement was dispatched)
  - `dominant_driver_prelim`: Dominant anomaly direction (optical chlorosis vs SAR moisture loss vs thermal elevation)

---

## 10. Summary of Paper 6.1 Scientific Deliverables

1. **GASI Formulation**: A mathematically unified, probabilistic, phenology-normalized metric for continuous global agricultural distress.
2. **Hybrid Biophysical-ML Architecture**: Defensible integration of physical water-energy priors with deep residual corrections.
3. **Dual-Tier Operational Pipeline**: Scalable $250\,\text{m}$ GASSL screening coupled to event-triggered $10\text{--}20\,\text{m}$ ASRL refinement.
4. **Continental Zero-Shot Benchmark**: Definitive validation proving transferability across unseen biomes, farming typologies, and cropping systems.
5. **Earth One Agricultural Ledger Substrate**: Standardized, cloud-native output architecture feeding directly into Papers 6.2 (Early Warning), 6.3 (Attribution), 6.4 (Damage/Recovery), and 6.5 (Carbon/GHG Impact).
