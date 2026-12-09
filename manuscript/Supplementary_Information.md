# Supplementary Information: Land–Atmosphere Coupling Signals Reveal Crop Water Stress Before Optical Canopy Decline

**Journal**: *Agricultural and Forest Meteorology*  
**Article Type**: Supplementary Information for Research Article  
**Author**: Shubham Sharma  
**Affiliation**: School of Studies in Environmental Science, Pandit Ravishankar Shukla University  
**Correspondence**: Shubham Sharma (`ss677997@gmail.com`)  

---

## Contents

- **Supplementary Note 1**: Mathematical Foundations of the Biophysical Prior & Latent State Dynamics
- **Supplementary Note 2**: Multimodal Attribution Simplex Geometry & Directional Gating
- **Supplementary Note 3**: Leave-One-Season-Out (LOSO) Cross-Validation & Clustered Bootstrap Protocol
- **Supplementary Note 4**: High-Resolution Spatial Refinement & Radar Scattering Characteristics
- **Supplementary Note 5**: Ecosystem Carbon Flux Modeling, Respiration Uncertainty, and Non-Permanence Sensitivity
- **Supplementary Note 6**: Internal Reference Deep Learning Model (LSTM-CNN) Architecture & Training Specification
- **Supplementary Tables S1–S9**
  - Table S1: Agroecological Characteristics of the Five Global Benchmark Testbeds
  - Table S2: Satellite and Meteorological Reanalysis Sensor Specifications
  - Table S3: Comprehensive Leave-One-Season-Out (LOSO) Cross-Validation Benchmark Matrix (10 Seasons, B=1,000 Clustered Resamples)
  - Table S3b: Exploratory Leave-One-Testbed-Out (LOTO) Geographic Generalization Analysis (5 Regional Folds)
  - Table S3c: Event-Level Onset Dates, FAR-Matched Lead Times, Peak `GASI`, and Dominant Attribution Drivers (LOSO & LOTO)
  - Table S3d: Independent Out-of-Sample Post-2022 Crop-Failure Event Validation (2023–2024)
  - Table S3e: Independent Daily Physiological Validation against Collocated Eddy-Covariance Flux Towers (AmeriFlux & ICOS)
  - Table S4: Multimodal Sensor Ablation Performance under Optical Cloud Occlusion
  - Table S4b: Individual Regional Paired Differences ($\Delta_r$) for M5 vs. M1–M4 across the $R = 5$ Independent Testbeds
  - Table S5: Sobol Global Sensitivity Indices ($S_i$ and $S_{Ti}$) for Environmental Stress Predictors
  - Table S6: Crop-Specific Biophysical Parameters, Phenological Coefficients, and Yield Response Factors
  - Table S6b: Punjab Rice Prescribed Irrigation-Supply Sensitivity Analysis (2015 Failure & 2016 Control)
  - Table S7: Agronomic Concordance with Process-Based Crop Growth Models (DSSAT & APSIM)
  - Table S8: Multi-Parameter Sensitivity Analysis for Ecosystem Carbon Fluxes and Non-Permanence Scenarios
  - Table S9: Comprehensive Administrative and Satellite Data Provenance Manifest
- **Supplementary Figures S1–S6** (High-Resolution Architectural & Diagnostic Schematics)
- **Supplementary References**

---

## Supplementary Note 1: Mathematical Foundations of the Biophysical Prior & Latent State Dynamics

### 1.1 Penman-Monteith Reference Evapotranspiration
To decouple soil-moisture-induced transpirational shutdown from meteorological evaporative demand, reference evapotranspiration ($\text{ET}_0$, $\text{mm}\,\text{day}^{-1}$) is computed using the standardized FAO-56 Penman-Monteith formulation forced by ERA5-Land reanalysis:

$$\text{ET}_0 = \frac{0.408 \Delta (R_n - G) + \gamma \frac{900}{T + 273} u_2 (e_s - e_a)}{\Delta + \gamma (1 + 0.34 u_2)}$$

Where:
- $R_n$: Net radiation at the crop surface ($\text{MJ}\,\text{m}^{-2}\,\text{day}^{-1}$)
- $G$: Soil heat flux density ($\text{MJ}\,\text{m}^{-2}\,\text{day}^{-1}$, assumed negligible on a daily scale, $G \approx 0$)
- $T$: Mean daily air temperature at 2 m height (°C)
- $u_2$: Wind speed at 2 m height ($\text{m}\,\text{s}^{-1}$)
- $e_s$: Saturation vapor pressure ($\text{kPa}$) derived from Tetens equation:
  $$e_s(T) = 0.61078 \exp\left(\frac{17.27 T}{T + 237.3}\right)$$
- $e_a$: Actual vapor pressure ($\text{kPa}$) computed from dewpoint temperature $T_{\text{dew}}$
- $\Delta$: Slope of the saturation vapor pressure curve ($\text{kPa}\,\text{°C}^{-1}$):
  $$\Delta = \frac{4098 \cdot e_s(T)}{(T + 237.3)^2}$$
- $\gamma$: Psychrometric constant ($\text{kPa}\,\text{°C}^{-1}$), parameterized by atmospheric pressure $P_{\text{atm}}$:
  $$\gamma = 0.665 \times 10^{-3} P_{\text{atm}}$$

### 1.2 Single-$K_c$ FAO-56 Root-Zone Water Balance ($K_s$) & Auxiliary Topsoil Layer
Water-stress-adjusted evapotranspiration demand ($\text{ET}_{a,\text{demand}}$) is modeled using a **single-$K_c$ FAO-56 root-zone water balance** constrained by root-zone soil water availability. To eliminate circularity between transpiration reduction and water balance depletion, demand at day $t$ is computed using the previous day's transpiration reduction factor $K_s(t-1)$:

$$\text{ET}_{a,\text{demand}}(t) = K_s(t-1) \cdot K_c(t) \cdot \text{ET}_0(t)$$

where $\text{ET}_0(t)$ is the FAO-56 Penman-Monteith reference evapotranspiration, and $K_c(t)$ is the phenology-dependent crop coefficient linearly interpolated across initial ($K_{c,\text{ini}}$), mid-season peak ($K_{c,\text{mid}}$), and late-season maturation ($K_{c,\text{end}}$) developmental stages. Realized evapotranspiration removed from storage is bounded by pre-ET available water $A_t$, $\text{ET}_{a,\text{realized}}(t) = \min(\text{ET}_{a,\text{demand}}(t), A_t)$. **ISRIC SoilGrids 2.0 Property Provenance & Active Root-Depth Averaging**: Hydraulic properties are derived from ISRIC SoilGrids 2.0 (250 m mean predictions across six standard depths: 0–5, 5–15, 15–30, 30–60, 60–100, and 100–200 cm, with 100–120 cm taken from the 100–200 cm layer):

| Model Variable | SoilGrids 2.0 Layer | Stored Unit | Conversion Factor to SI |
| :--- | :--- | :--- | :--- |
| Bulk density ($\rho_{b,\ell}$) | `bdod` | $\text{cg cm}^{-3}$ | $\times 0.01 \to \text{g cm}^{-3}$ |
| Coarse fragments ($f_{\text{cf},\ell}$) | `cfvo` | $\text{cm}^3\,\text{dm}^{-3}$ | $\times 0.001 \to \text{m}^3\,\text{m}^{-3}$ |
| Field capacity ($\theta_{\text{FC},\ell}$) | `wv003` (33 kPa) | $10^{-3}\,\text{cm}^3\,\text{cm}^{-3}$ | $\times 0.001 \times (1 - f_{\text{cf},\ell}) \to \text{m}^3\,\text{m}^{-3}$ |
| Wilting point ($\theta_{\text{WP},\ell}$) | `wv1500` (1,500 kPa) | $10^{-3}\,\text{cm}^3\,\text{cm}^{-3}$ | $\times 0.001 \times (1 - f_{\text{cf},\ell}) \to \text{m}^3\,\text{m}^{-3}$ |

Because SoilGrids 2.0 water-retention layers (`wv003`, `wv1500`) are predicted on the fine-earth fraction, they are scaled by $(1 - f_{\text{cf},\ell})$ to match the whole-soil basis of $\theta_{\text{sat},\ell}$: $\theta_{\text{FC},\ell} = \theta_{\text{wv003},\ell}(1 - f_{\text{cf},\ell})$ and $\theta_{\text{WP},\ell} = \theta_{\text{wv1500},\ell}(1 - f_{\text{cf},\ell})$. Porosity and whole-soil retention are computed per SoilGrids depth interval $\ell$ ($\rho_p = 2.65\,\text{g cm}^{-3}$) prior to depth-overlap averaging over the active root zone $[0, Z_r(t)]$, ensuring shallow-rooted crops (e.g., irrigated rice, $0.15\text{--}0.50\,\text{m}$) use surface-layer hydraulics rather than a fixed $0\text{--}1.2\,\text{m}$ average:
$$\bar{\theta}_{\text{sat}}(Z_r) = \frac{1}{Z_r(t)} \sum_{\ell} d_\ell(t) \left(1 - \frac{\rho_{b,\ell}}{\rho_p}\right)\left(1 - f_{\text{cf},\ell}\right), \qquad \bar{\theta}_{x}(Z_r) = \frac{1}{Z_r(t)} \sum_{\ell} d_\ell(t)\,\theta_{x,\ell}$$
for $x \in \{\text{FC}, \text{WP}\}$, where $d_\ell(t) = \max\!\left(0, \min(Z_r(t), z_{\ell,\max}) - z_{\ell,\min}\right)$.

**Depth-to-Bedrock Product ($Z_{\text{bed}}$)**: Because ISRIC SoilGrids 2.0 does not include depth to bedrock, absolute depth to bedrock $Z_{\text{bed}}$ is sourced separately from the legacy **SoilGrids250m 2017** product (`BDTICM_M_250m_ll.tif`, Hengl et al., 2017; 250 m resolution, stored in $\text{cm}$ and converted by $\times 0.01 \to \text{m}$). Because crop rooting depth is capped at $Z_{r,\max} \le 1.20\,\text{m}$, any pixel with $Z_{\text{bed}} \ge Z_{r,\max}$ is non-limiting ($Z_r(t) = \min(Z_{\text{GDD}}(t), Z_{\text{bed}}, Z_{r,\max})$); missing values are gap-filled via nearest-neighbor interpolation within the same SoilGrids texture class. Note that ERA5-Land volumetric soil-water layers (`swvl1`–`swvl4`) and coarse-fragment-adjusted SoilGrids thresholds ($\theta_{\text{FC,whole}}, \theta_{\text{WP,whole}}$) are both expressed on a consistent **whole-soil volumetric basis** ($\text{m}^3\,\text{m}^{-3}$).

**Effective Precipitation ($P_{\text{eff}}$) & Prescribed Daily Irrigation ($I$)**: Daily gross precipitation $P(t)$ ($\text{mm d}^{-1}$) is sourced from CHIRPS v2.0 (native 0.05°, $\approx 5\,\text{km}$ effective resolution; resampling to 250 m aligns coordinates without creating new 250 m rainfall information; ERA5-Land `tp` fallback used only outside 50°S–50°N or on missing CHIRPS days), with $P_{\text{eff}}(t) = P(t)(1 - f_{\text{int}})$ ($f_{\text{int}} = 0.05$ canopy interception; saturation-excess rainfall is routed explicitly to $Q_{\text{runoff}}(t)$). Prescribed daily irrigation is $I(t) = 0$ for all rainfed testbeds (Nebraska, Seville, Mato Grosso, Nakuru); for irrigated Punjab rice (MIRCA2000 active calendar June–October), daily refill follows $I(t) = f_{\text{sup}}(t) \cdot \min\!\left(I_{\max},\; W_{\text{cap}}(t) - W(t-1)\right)$ when $W(t-1) < (1 - p)W_{\text{cap}}(t)$ ($I_{\max} = 25\,\text{mm d}^{-1}$), where $f_{\text{sup}}(t) = 1.00$ normally and steps to $f_{\text{sup}}(t) = 0.50$ under a **regional precipitation-deficit proxy for irrigation availability** ($P_{30,\text{anom}}(t) < -1.0\,\sigma$). At the administrative district scale (Ludhiana, Punjab), the trailing 30-day CHIRPS v2.0 cumulative rainfall $P_{30}(t) = \sum_{k=t-29}^{t} P(k)$ (ERA5-Land `tp` fallback only on missing CHIRPS days) is standardized against its calendar-day-matched 1981–2020 climatology $(\mu_{P_{30}}(d(t)), \sigma_{P_{30}}(d(t)))$:
$$P_{30,\text{anom}}(t) = \frac{P_{30}(t) - \mu_{P_{30}}(d(t))}{\sigma_{P_{30}}(d(t))}$$
We explicitly qualify $I(t)$ as a simplified prescribed irrigation schedule rather than observed farm-level metering.

Let $W_{\text{sat}}(t) = 1000 \cdot Z_r(t) \cdot (\bar{\theta}_{\text{sat}}(Z_r) - \bar{\theta}_{\text{WP}}(Z_r))$ and $W_{\text{cap}}(t) = 1000 \cdot Z_r(t) \cdot (\bar{\theta}_{\text{FC}}(Z_r) - \bar{\theta}_{\text{WP}}(Z_r))$. Let $A_t = W(t-1) + \Delta W_{\text{grow}}(t) + P_{\text{eff}}(t) + I(t)$ denote available root-zone water prior to evapotranspiration. Realized actual evapotranspiration is bounded strictly by available water, $\text{ET}_{a,\text{realized}}(t) = \min\!\left(K_s(t-1)\,K_c(t)\,\text{ET}_0(t),\; A_t\right)$, giving non-negative pre-runoff storage $W_{\text{raw}}(t) = A_t - \text{ET}_{a,\text{realized}}(t) \ge 0$. Excess above $W_{\text{sat}}(t)$ routes to **saturation-excess surface runoff / ponding overflow** $Q_{\text{runoff}}(t)$, followed by gravitational drainage $D(t)$ and plant-available storage $W(t) \le W_{\text{cap}}(t)$, closing the daily mass balance identically ($A_t \equiv \text{ET}_{a,\text{realized}}(t) + Q_{\text{runoff}}(t) + D(t) + W(t)$):

$$Q_{\text{runoff}}(t) = \max\!\left(0,\; W_{\text{raw}}(t) - W_{\text{sat}}(t)\right), \qquad W_{\text{total}}(t) = W_{\text{raw}}(t) - Q_{\text{runoff}}(t) \le W_{\text{sat}}(t)$$
$$D(t) = \max\!\left(0,\; W_{\text{total}}(t) - W_{\text{cap}}(t)\right), \qquad W(t) = W_{\text{total}}(t) - D(t) \le W_{\text{cap}}(t)$$

Because $W_{\text{total}}(t)$ tracks gravitational water above field capacity up to $W_{\text{sat}}(t)$ prior to daily drainage, the waterlogging gate $g_{\text{waterlog}} = \mathbb{I}(W_{\text{total}}(t) > 0.95 W_{\text{sat}}(t) \land \Delta\gamma^0_{VV}(t) > +2.0\,\text{dB})$ is strictly reachable during extreme rainfall or ponding (explicitly qualified as a **modeled saturation proxy** rather than field-measured root-zone hypoxia). Active rooting depth $Z_r(t)$ follows a piecewise-linear trajectory of GDD phenological progress $\tau(t) \in [0, 1]$, bounded by SoilGrids depth-to-bedrock $Z_{\text{bed}}$:

$$Z_r(t) = \min\!\left(Z_{\text{bed}},\; Z_{r,\min} + \left(Z_{r,\max} - Z_{r,\min}\right) \cdot \min\!\left(1.0,\; \frac{\tau(t)}{0.50}\right)\right)$$

As roots expand across $[Z_r(t-1), Z_r(t)]$ ($\Delta Z_r(t) = Z_r(t) - Z_r(t-1) \ge 0$), newly accessed subsoil contributes a same-support cross-matched plant-available water increment (explicitly zero when $\Delta Z_r(t) = 0$):

$$\Delta W_{\text{grow}}(t) = \begin{cases} 1000 \sum_{j} h_j(t)\,\operatorname{clip}\!\left(\theta_{\text{ERA5}, j}(t) - \theta_{\text{WP}, j},\; 0,\; \theta_{\text{FC}, j} - \theta_{\text{WP}, j}\right), & \Delta Z_r(t) > 0 \\ 0, & \Delta Z_r(t) = 0 \end{cases}$$

where the sum runs over the intersected depth sub-intervals $j$ formed by cross-matching $[Z_r(t-1), Z_r(t)]$ against both ERA5-Land layers (`swvl1` [0–7 cm], `swvl2` [7–28 cm], `swvl3` [28–100 cm], `swvl4` [100–289 cm]) and SoilGrids 2.0 layers (`0–5` to `100–200 cm`), and $h_j(t)$ is the thickness (m) of sub-interval $j$. Both soil moisture and hydraulic thresholds ($\theta_{\text{FC}, j}, \theta_{\text{WP}, j}$) are evaluated on the identical depth support. Similarly, at spin-up initialization ($t_0 - 60$), initial root-zone storage over the crop-specific $[0, Z_{r,\min}]$ ($0.30\,\text{m}$ maize/wheat, $0.25\,\text{m}$ soybean, $0.15\,\text{m}$ rice) is initialized on the same cross-matched support:
$$W(t_0 - 60) = 1000 \sum_{j \subset [0, Z_{r,\min}]} d_j\,\operatorname{clip}\!\left(\theta_{\text{ERA5}, j}(t_0 - 60) - \theta_{\text{WP}, j},\; 0,\; \theta_{\text{FC}, j} - \theta_{\text{WP}, j}\right)$$
(reducing to weights $7/30, 21/30, 2/30$ on `swvl1`–`swvl3` for $Z_{r,\min} = 0.30\,\text{m}$, and $7/15, 8/15$ on `swvl1`–`swvl2` for rice $Z_{r,\min} = 0.15\,\text{m}$). During the 60-day pre-sowing spin-up, $I(t) = 0$ is assumed as an initialization baseline (distinct from observed pre-puddling paddy irrigation in Punjab). For irrigated rice (Table S6, FAO-56 Table 22), $p = 0.20$ and $Z_r \in [0.15, 0.50]\,\text{m}$.

```text
Algorithm 1 | 60-Day Pre-Sowing Spin-Up & Daily Root-Growth Recurrence
1. At t = t_0 - 60 (60 days pre-sowing):
   - Set Z_r = Z_{r,min} (crop-specific: 0.30 m maize/wheat, 0.25 m soybean, 0.15 m rice).
   - Compute SoilGrids 2.0 active-zone means theta_sat(Z_r), theta_FC(Z_r), theta_WP(Z_r).
   - Initialize W(t_0 - 60) via cross-matched ERA5-Land & SoilGrids sub-intervals over [0, Z_{r,min}].
2. For t = t_0 - 59 to t_0 - 1 (bare-soil spin-up baseline):
   - Set I(t) = 0, Delta W_grow(t) = 0, K_c(t) = K_{c,bare} = 0.20 (bare-soil evaporation).
   - Compute A_t = W(t-1) + P_eff(t), ET_{a,demand}(t) = K_s(t-1) * K_{c,bare} * ET_0(t), ET_{a,realized}(t) = min(ET_{a,demand}(t), A_t).
   - Update W_raw(t) = A_t - ET_{a,realized}(t), Q_runoff(t), W_total(t), D(t), W(t), and K_s(t).
3. For t >= t_0 (growing season):
   - Update Z_r(t) = min(Z_GDD(t), Z_bed, Z_{r,max}); Delta Z_r(t) = Z_r(t) - Z_r(t-1).
   - If Delta Z_r(t) > 0: compute same-support cross-matched Delta W_grow(t) over [Z_r(t-1), Z_r(t)]; else 0.
   - Compute A_t = W(t-1) + Delta W_grow(t) + P_eff(t) + I(t), ET_{a,realized}(t) = min(K_s(t-1)*K_c(t)*ET_0(t), A_t).
   - Update W_raw(t) = A_t - ET_{a,realized}(t), Q_runoff(t), W_total(t), D(t), W(t), and K_s(t).
```

The operational hydraulic transpiration reduction coefficient $K_s(t) \in [0, 1]$ follows the standard FAO-56 piecewise depletion function:

$$K_s(t) = \begin{cases} 
1.0 & \text{if } W(t) \ge (1 - p) W_{\text{cap}} \\
\frac{W(t)}{(1 - p) W_{\text{cap}}} & \text{if } 0 < W(t) < (1 - p) W_{\text{cap}} \\
0.0 & \text{if } W(t) \le 0
\end{cases}$$

Where $p$ is the soil water depletion fraction without water stress ($p \approx 0.55$ for maize and wheat, $0.65$ for soybean). The lower boundary $W(t) \le 0$ corresponds to soil water storage at or below the permanent wilting point ($\theta \le \theta_{\text{WP}}$), where plant-available water is exhausted and transpiration ceases ($K_s = 0$).

**Non-Circular SAR-to-Topsoil Assimilation Equation**: To incorporate Sentinel-1 C-band SAR surface moisture anomalies ($\Delta \gamma^0_{VH}$) without circularly redefining deep root-zone $K_s(t)$, SAR updates are restricted exclusively to an independent shallow evaporative topsoil layer $W_{\text{top}}(t) \in [0, W_{\text{top,cap}}]$ ($0\text{--}5\,\text{cm}$, $W_{\text{top,cap}} = 25\,\text{mm}$):

$$K_{\text{SAR}} = \frac{q_{\text{SAR}} P_{\text{top}}}{q_{\text{SAR}} P_{\text{top}} + R_{\text{SAR}}}, \qquad W_{\text{top}}^+(t) = \text{clip}\left(W_{\text{top}}^-(t) + K_{\text{SAR}}(W_{\text{top,obs}}(t) - W_{\text{top}}^-(t)),\, 0,\, W_{\text{top,cap}}\right)$$

where $q_{\text{SAR}} \in [0, 1]$ is the SAR acquisition quality weight, $W_{\text{top,obs}}(t) = W_{\text{top}}^-(t) + \beta_{\text{SAR}} \Delta \gamma^0_{VH}(t)$, $P_{\text{top}}$ is prior topsoil variance, and $R_{\text{SAR}}$ is SAR observation noise variance. Because this auxiliary topsoil layer $W_{\text{top}}^+(t)$ constrains only shallow topsoil moisture and bare-soil evaporation diagnostics without feeding back into deep root-zone storage $W(t)$ or $K_s(t)$, root-zone $K_s(t)$ remains strictly non-circular.

### 1.3 Surface-to-Air Temperature Difference Prior ($\Delta T_{\text{obs}} = T_s - T_a$)
Under stomatal closure, latent heat flux drops, forcing sensible heat flux upward and elevating satellite-observed radiative surface temperature ($T_s$, which integrates canopy-soil emission over the 250 m–1 km MODIS/VIIRS footprint, area-weighted resampled onto $\ge 75\%$ cropland-fraction 250 m cells) relative to 2 m ambient air temperature ($T_a$), defining the observed surface-to-air temperature difference $\Delta T_{\text{obs}} = T_s - T_a$. We note explicitly that area-weighted resampling aligns coordinates onto the 250 m grid without creating new 250 m thermal information; effective thermal spatial resolution remains 750 m–1 km. We also distinguish $\Delta T_{\text{obs}}$ from the theoretical closed-canopy energy-balance limit $\Delta T_c = T_c - T_a$ (approached under full fractional canopy cover):

$$\Delta T_c = T_c - T_a = \frac{r_a (R_n - G)}{\rho c_p} \left( \frac{\gamma^*}{\Delta + \gamma^*} \right) - \frac{\text{VPD}}{\Delta + \gamma^*}$$

Where $r_a$ is aerodynamic resistance, $\rho$ is air density, $c_p$ is specific heat of air, and $\gamma^* = \gamma (1 + r_c / r_a)$. When stomatal resistance $r_c \to \infty$ (complete transpirational cessation), $\Delta T_c$ reaches its theoretical upper boundary $\Delta T_{c,\max}$. Defining the phenology-conditioned multi-year historical baseline mean surface-to-air temperature difference at GDD progress coordinate $\tau$ as $\Delta T_{\text{obs,expected}}(\tau) = \mu_{\Delta T}(\tau)$, an observed anomaly $\Delta T_{\text{obs}}(t) - \Delta T_{\text{obs,expected}}(\tau) > 2.5\,\text{°C}$ provides an indirect indicator consistent with reduced transpiration that precedes optical canopy deterioration ($\text{VCI} < 0.35$ or $\text{NDVI}$ anomaly >15%) by 8 to 12 days.

### 1.4 State-Space Latent Dynamic Assimilation
The scalar latent agricultural stress state $s(p, t) \in \mathbb{R}$ evolves daily and updates asynchronously whenever the four-channel stress-positive standardized observation vector $\mathbf{Z}_k = [z_{\text{opt}}^{\text{stress}}, z_{\Delta T}^{\text{stress}}, z_{\text{SAR}}^{\text{stress}}, z_{K_s}^{\text{stress}}]^T \in \mathbb{R}^4$ arrives, where each standardized anomaly follows the stress-positive sign convention $z_m^{\text{stress}}(t) = s_m \cdot (x_m(t) - \mu_m(\tau)) / \sigma_m(\tau)$ with $s_m = +1$ for $\Delta T_{\text{obs}}, \text{VPD}$ and $s_m = -1$ for $K_s, \gamma^0_{VH}, \text{NIRv}, P_{\text{eff}}$ (yielding strictly positive observation sensitivities $\mathbf{H} > \mathbf{0}$). The optical channel $z_{\text{opt}}^{\text{stress}}$ is defined directly as the stress-positive standardized **NIRv** anomaly ($s_{\text{NIRv}} = -1$), matching the NIRv innovation in the six-driver attribution vector $\mathbf{x}(t)$ (while NDRE is evaluated separately in Table S5).

Let $a_m(t) \in \{0, 1\}$ denote the binary availability indicator for channel $m \in \{\text{opt}, \text{therm}, \text{SAR}, K_s\}$ on day $t$ ($a_m(t) = 1$ when a valid observation is present; $a_m(t) = 0$ on non-acquisition days of irregular 5-day optical or 6–12-day SAR passes). Unavailable channels ($a_m(t) = 0$) are omitted from the active observation sub-vector $\mathbf{Z}_{k,\text{act}}$ and sensitivity sub-matrix $\mathbf{H}_{\text{act}}$ (equivalently setting $a_m(t) R_m(t)^{-1} = 0$). For available SAR passes ($a_{\text{SAR}}(t) = 1$), measurement variance scales inversely with acquisition quality $q_{\text{SAR}}(t) \in (0, 1]$ as $R_{\text{SAR}}(t) = R_{\text{SAR},0} / \max(0.05, q_{\text{SAR}}(t))$. In the reduced-form operational state-space model (M5 and M6), $\mathbf{B} = 0$, so the latent state is driven strictly by daily persistence ($F = 0.78$) and asynchronous observation updates:

$$s(p, t) = F \, s(p, t-1) + w(p, t), \quad w \sim \mathcal{N}(0, Q)$$
$$\mathbf{Z}_k = \begin{bmatrix} z_{\text{opt}} \\ z_{\Delta T} \\ z_{\text{SAR}} \\ z_{K_s} \end{bmatrix} = \mathbf{H} \, s(p, t_k) + \mathbf{v}_k = \begin{bmatrix} 0.55 \\ 0.85 \\ 0.80 \\ 0.95 \end{bmatrix} s(p, t_k) + \mathbf{v}_k, \quad \mathbf{v}_k \sim \mathcal{N}(\mathbf{0}, \mathbf{R}_k)$$

Let $\mathcal{A}_k = \{m \in \{\text{opt}, \text{therm}, \text{SAR}, K_s\} : a_m(t_k) = 1\}$ denote the set of available channels on day $t_k$, with active observation sub-vector $\mathbf{Z}_{k,\text{act}}$, active sensitivity sub-vector $\mathbf{H}_{\text{act}}$, and active diagonal error covariance $\mathbf{R}_{\text{act}}$. When $\vert\mathcal{A}_k\vert \ge 1$, the Kalman gain, state update, and posterior variance are:

$$\mathbf{K}_k = P_k^- \mathbf{H}_{\text{act}}^T \left(\mathbf{H}_{\text{act}} P_k^- \mathbf{H}_{\text{act}}^T + \mathbf{R}_{\text{act}}\right)^{-1}$$
$$\hat{s}_k = \hat{s}_k^- + \mathbf{K}_k \left(\mathbf{Z}_{k,\text{act}} - \mathbf{H}_{\text{act}} \hat{s}_k^-\right), \qquad P_k = \left(1 - \mathbf{K}_k \mathbf{H}_{\text{act}}\right) P_k^-$$

When all four channels are unavailable ($\vert\mathcal{A}_k\vert = 0$, i.e., $\sum_m a_m(t_k) = 0$), no measurement update is performed; the filter executes prediction-only propagation ($\hat{s}_k = \hat{s}_k^-$, $P_k = P_k^-$) while $N_{\text{eff}}(t_k) = 0$ triggers the unobserved attribution sentinel ($C = \text{NA}$, $\hat{\boldsymbol{\theta}} = \text{NA}$).

Where $\mathbf{R}_k = \operatorname{diag}(R_{\text{opt}}(t), R_{\text{therm}}(t), R_{\text{SAR}}, R_{K_s})$ dynamically inflates optical and thermal channel error variances continuously as $R_m(t) = \min\!\left(10^6,\, R_{m,0} / \max(10^{-3}, 1 - c(t))^4\right)$ during cloudy passes (where $c(t) \in [0, 1]$ is cloud probability), allowing radar backscatter ($\gamma^0_{VH}$) and root-zone hydraulic $K_s$ to maintain continuous state tracking without hard switching. All binary-masked baselines (M1–M4) use strictly **causal forward-fill** (last-observation-carried-forward) to prevent acausal future data leakage.

**Table S1.4 — Exact Kalman State-Space Parameter Specification (`src/earth_one_agri/observability_fusion.py`)**

| Symbol | Dimension | Value / Formulation | Physical / Statistical Role |
| :--- | :--- | :--- | :--- |
| $\hat{s}_0, P_0$ | Scalar ($1\times 1$) | $\hat{s}_0 = 0.0$, $P_0 = 0.50$ | Neutral pre-season prior stress state and initial state variance |
| $F$ | Scalar ($1\times 1$) | $F = 0.78$ | Daily persistence / autoregressive state transition coefficient |
| $\mathbf{B}$ | $1\times 1$ (absorbed in $K_s$ obs.) | $\mathbf{B} = 0$ in reduced-form M5/M6 | Exogenous meteorological forcing enters via standardized $z_{K_s}$ channel |
| $Q$ | Scalar ($1\times 1$) | $Q = 0.12$ | Daily process noise variance |
| $\mathbf{H}$ | $4\times 1$ | $[0.55,\; 0.85,\; 0.80,\; 0.95]^T$ | Observation sensitivities for $[\text{Optical}, \text{Thermal}, \text{SAR}, K_s]$ |
| $\mathbf{R}_0$ | $4\times 4$ diagonal | $\operatorname{diag}(0.45,\; 0.30,\; 0.35,\; 0.25)$ | Clear-sky base measurement error variances for $[\text{Optical}, \text{Thermal}, \text{SAR}, K_s]$ |

### 1.5 Formal Mathematical Definition of the Global Agricultural Stress Index (`GASI`)
The Global Agricultural Stress Index $\text{GASI}(p, t) \in (0, 1)$ at parcel/cell $p$ and day $t$ is defined as the fold-calibrated logistic transformation of the continuous observability-modulated latent stress state $\hat{s}(p, t)$:

$$\text{GASI}(p, t) = \sigma\!\left(\beta \, \hat{s}(p, t) + b_0\right) = \frac{1}{1 + \exp\!\left(-(\beta \, \hat{s}(p, t) + b_0)\right)}$$

where $\beta > 0$ and $b_0$ are calibrated strictly on training folds without access to held-out seasons. From $\text{GASI}(p, t)$, the three operational trigger functionals used in the manuscript are formally defined as:
1. **FAR-Matched Onset Trigger**: $\text{GASI}(p, t) > \tau_{\text{FAR}}$ sustained for $\ge 3$ consecutive days, where $\tau_{\text{FAR}}$ is calibrated on training-fold control seasons to achieve an exact target false-alarm rate ($\text{FAR} = 0.05$ or $0.10$).
2. **Stress Acceleration Trigger (Tier-2 Refinement)**: $\frac{\partial \text{GASI}}{\partial t} \approx \text{GASI}(p, t) - \text{GASI}(p, t-1) > 0.08\,\text{d}^{-1}$.
3. **Seasonal Integrated Stress Severity**: $I_{\text{GASI}} = \int_{t_0}^{t_1} \text{GASI}(p, t)\,dt$ (units: stress-days), evaluated via trapezoidal quadrature over the crop reproductive window $[t_0, t_1]$.

---

## Supplementary Note 2: Multimodal Attribution Simplex Geometry & Directional Gating

### 2.1 The Six-Driver Environmental Attribution Vector
To address agricultural equifinality, the framework maps observed multimodal anomalies onto a six-dimensional environmental driver vector:
$$\boldsymbol{\theta} = \left[\theta_{\text{water}}, \theta_{\text{heat}}, \theta_{\text{compound}}, \theta_{\text{waterlog}}, \theta_{\text{radiation}}, \theta_{\text{biotic}}\right]^T \in \Delta^5$$
constrained to the 5-simplex manifold: $\sum_{k=1}^6 \theta_k = 1$ with $\theta_k \ge 0$.

The six distinct drivers and their unified gating thresholds (used identically across text, gating matrix $\mathbf{G}$, Bayesian likelihoods, and `src/earth_one_agri/attribution_simplex.py`) are specified in **Table S2.1**:

**Table S2.1 — Definitive Six-Driver Biophysical Gating Thresholds and Severe-Regime Class Centroids**

| Driver $k$ | Symbol | Binary Gating Rule $g_k \in \{0, 1\}$ (Admissibility Threshold) | Severe-Regime Class Centroid Signature ($\boldsymbol{\mu}_k$ in $z$-space) |
| :--- | :--- | :--- | :--- |
| **1. Water Deficit** | $\theta_{\text{water}}$ | $g_{\text{water}} = \mathbb{I}(K_s < 0.60)$ | Strong root-zone depletion ($z_{K_s} = +2.4$, $z_{\text{SAR}} = +1.8$) under moderate thermal load |
| **2. Thermal Excess** | $\theta_{\text{heat}}$ | $g_{\text{heat}} = \mathbb{I}(T_{\max} > T_{\text{crit}} \;\land\; \text{Duration} \ge 3\,\text{d})$ | Elevated $\Delta T_{\text{obs}}$ & VPD ($z_{\Delta T} = +2.8$, $z_{\text{VPD}} = +2.6$) with adequate $K_s$ |
| **3. Compound Shock** | $\theta_{\text{compound}}$ | $g_{\text{compound}} = g_{\text{water}} \times g_{\text{heat}}$ | Synergistic severe regime ($z_{K_s} = +2.5$, $z_{\Delta T} = +2.7$, $z_{\text{VPD}} = +2.8$; typically $K_s < 0.30, \text{VPD} > 3.0\,\text{kPa}$) |
| **4. Waterlogging** | $\theta_{\text{waterlog}}$ | $g_{\text{waterlog}} = \mathbb{I}(W_{\text{total}} > 0.95 W_{\text{sat}} \;\land\; \Delta \gamma^0_{VV} > +2.0\,\text{dB})$ | Root-zone saturation above $W_{\text{sat}} = 1000 Z_r (\theta_{\text{sat}} - \theta_{\text{WP}}) > W_{\text{cap}}$ |
| **5. Radiation Deficit** | $\theta_{\text{radiation}}$ | $g_{\text{radiation}} = \mathbb{I}(\Delta\text{PAR} < -1.8\,\sigma \;\land\; \text{CloudFraction} > 0.70)$ | Prolonged overcast dimming suppressing APAR without moisture/heat stress |
| **6. Biotic Disruption** | $\theta_{\text{biotic}}$ | $g_{\text{biotic}} = \mathbb{I}(\text{Local Moran's } I > 0.45 \;\land\; g_{\text{water}} = 0 \;\land\; g_{\text{heat}} = 0)$ | Localized patch reflectance decline ($z_{\text{NIRv}} = +2.2$) without abiotic precursors |

### 2.2 Directional Biophysical Gating Matrix
To prevent equifinality and unphysical machine learning associations, we enforce the exact physical inequality constraints in Table S2.1 through the directional gating vector $\mathbf{g} = [g_1, \dots, g_6]^T \in \{0, 1\}^6$ and $\mathbf{G} = \operatorname{diag}(g_1, \dots, g_6)$. For the modeled saturation proxy gate $g_{\text{waterlog}}$, the co-polarized Sentinel-1 C-band backscatter anomaly (in dB, radiometrically terrain-corrected, incidence-angle-normalized, and quality-filtered) is defined as $\Delta\gamma^0_{VV}(t) = \gamma^0_{VV,\text{obs}}(t) - \mu_{\gamma^0_{VV}}(\tau)$, where $\Delta\gamma^0_{VV} > +2.0\,\text{dB}$ reflects enhanced surface dielectric permittivity and double-bounce scattering over ponded or saturated soils.

**Gating Eligibility vs. Class-Centroid Separation**: The gating rules $g_{\text{water}} = \mathbb{I}(K_s < 0.60)$ and $g_{\text{heat}} = \mathbb{I}(T_{\max} > T_{\text{crit}} \land \text{Duration} \ge 3\,\text{d})$ define hard physical eligibility constraints, whereas "adequate root-zone moisture" (for standalone heat) and "concurrent severe moisture exhaustion + extreme VPD" (for compound stress) are **class-centroid characteristics** ($\boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k$) rather than hard gate exclusions. Under combined stress ($g_{\text{water}} = g_{\text{heat}} = g_{\text{compound}} = 1$), all three hypotheses intentionally remain eligible so that the multivariate Gaussian likelihoods $\mathcal{N}(\mathbf{x}; \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)$ continuously partition posterior probability between standalone water deficit, standalone heat shock, and synergistic compound stress.

**Neutral Sentinel State Outside $\Delta^5$**: When $g_k = 0$, the posterior probability $P(C = k \mid \mathbf{x}, \mathbf{g})$ is identically zero. When all six biophysical gates are inactive ($\sum_{j=1}^6 g_j = 0$), the attribution module does not evaluate Bayes' rule on the 5-simplex $\Delta^5$ ($\sum_{k=1}^6 \theta_k = 1$). Instead, it outputs a separate **neutral/benign sentinel state** ($C = 0$, $\hat{\boldsymbol{\theta}} = \mathbf{0} \notin \Delta^5$, $\boldsymbol{\alpha} = \mathbf{1}$) outside the six-driver attribution simplex, preserving the simplex constraint strictly for active-stress states.

### 2.3 Bayesian Generative Attribution Likelihoods & Dirichlet MAP Parameterization
The attribution model is formulated as a generative Bayesian classifier over the six active environmental stress classes $C \in \{1, \dots, 6\}$ (plus the neutral sentinel state $C = 0 \notin \Delta^5$ when $\sum_{j=1}^6 g_j = 0$). Let $\mathbf{x}(t) \in \mathbb{R}^6$ denote the continuous observation vector of stress-positive standardized multimodal innovations ($z_m^{\text{stress}}(t) = s_m (x_m(t) - \mu_m(\tau)) / \sigma_m(\tau)$):
$$\mathbf{x}(t) = \left[z_{K_s}^{\text{stress}}, \; z_{\Delta T}^{\text{stress}}, \; z_{\text{SAR}}^{\text{stress}}, \; z_{\text{NIRv}}^{\text{stress}}, \; z_{\text{VPD}}^{\text{stress}}, \; z_{\text{precip}}^{\text{stress}}\right]^T$$

The class-conditional generative likelihoods are parameterized as multivariate Gaussian distributions $p(\mathbf{x} \mid C = k) = \mathcal{N}(\mathbf{x}; \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)$, where class centroids $\boldsymbol{\mu}_k$ (Table S2.1) and covariance matrices $\boldsymbol{\Sigma}_k$ were calibrated from historical agro-climatic training sequences. For $\sum_{j=1}^6 g_j > 0$, discrete posterior probabilities for each environmental driver are computed via Bayes' rule conditioned on physical gating:

$$P(C = k \mid \mathbf{x}, \mathbf{g}) = \frac{g_k \, p_0(k) \, \mathcal{N}(\mathbf{x}; \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)}{\sum_{j=1}^6 g_j \, p_0(j) \, \mathcal{N}(\mathbf{x}; \boldsymbol{\mu}_j, \boldsymbol{\Sigma}_j)}$$

**Effective Observation Weight ($N_{\text{eff}}$), Zero-Observation Edge Case, and Role in Dirichlet Concentration vs. MAP**: The Dirichlet concentration weight $N_{\text{eff}}(t)$ scales proportionally to the instantaneous total Kalman observation precision across available channels ($a_m(t) \in \{0, 1\}$) relative to clear-sky baseline precision:
$$N_{\text{eff}}(t) = N_{\max} \cdot \frac{\sum_{m \in \{\text{opt}, \text{therm}, \text{SAR}, K_s\}} a_m(t)\, H_m^2 R_m(t)^{-1}}{\sum_{m \in \{\text{opt}, \text{therm}, \text{SAR}, K_s\}} H_m^2 R_{m,0}^{-1}}, \qquad N_{\max} = 12.0$$
where $R_m(t)$ is the cloud- or quality-modulated measurement variance from Supplementary Note 1.4 ($R_{\text{SAR}}(t) = R_{\text{SAR},0} / \max(0.05, q_{\text{SAR}}(t))$), and $H_m, R_{m,0}$ are the channel sensitivity and clear-sky base variance (Table S1.4; matching `observability_fusion.py`). When all four channels are simultaneously unavailable ($\sum_m a_m(t) = 0$), $N_{\text{eff}}(t) = 0$ identically, and the attribution module returns the explicit **unobserved sentinel state** ($C = \text{NA}$, $\hat{\boldsymbol{\theta}} = \text{NA}$) without evaluating the MAP ratio.

**Dirichlet Mode (MAP) Parameterization of Simplex Uncertainty**: For active-stress states ($\sum_{j=1}^6 g_j > 0$ and $N_{\text{eff}}(t) > 0$), we parameterize a Dirichlet distribution $\boldsymbol{\theta} \sim \operatorname{Dir}(\boldsymbol{\alpha})$ with density $p(\boldsymbol{\theta} \mid \boldsymbol{\alpha}) = \frac{1}{\text{B}(\boldsymbol{\alpha})} \prod_{k=1}^6 \theta_k^{\alpha_k - 1}$ and concentration parameters $\alpha_k(t) = 1.0 + N_{\text{eff}}(t) \cdot P(C = k \mid \mathbf{x}, \mathbf{g})$. The point estimate $\hat{\boldsymbol{\theta}}$ is strictly the **Dirichlet mode (maximum a posteriori, MAP)**:
$$\hat{\theta}_k = \frac{\alpha_k(t) - 1}{\sum_{j=1}^6 (\alpha_j(t) - 1)} = P(C = k \mid \mathbf{x}, \mathbf{g}) \in \Delta^5$$
Note that $N_{\text{eff}}(t)$ cancels identically from the normalized MAP point estimate $\hat{\theta}_k$; its role is strictly to govern the total Dirichlet concentration $\alpha_0(t) = \sum_{k=1}^6 \alpha_k(t) = 6 + N_{\text{eff}}(t)$—and therefore the epistemic uncertainty (credible-interval width) on $\Delta^5$—where $N_{\max} = 12$ represents the maximum additional effective observation weight above the uniform base concentration of $6$. Using the Dirichlet mode (rather than the Dirichlet mean $\alpha_k / \sum \alpha_j$) guarantees exact zeros ($\hat{\theta}_k = 0$) whenever $g_k = 0$ ($\alpha_k = 1$). We explicitly qualify that this Dirichlet parameterization is a **modeled uncertainty representation** reflecting relative sensor precision rather than an empirically calibrated coverage distribution validated against field-level driver labels (e.g., for a dominant posterior $P = 0.70$, the modeled 95% marginal Beta credible interval narrows from $[0.17, 0.72]$ under prolonged cloud [$N_{\text{eff}} = 4, \alpha_0 = 10$] to $[0.25, 0.76]$ under partial cloud [$N_{\text{eff}} = 6, \alpha_0 = 12$] and $[0.35, 0.79]$ under clear sky [$N_{\text{eff}} = 12, \alpha_0 = 18$]). We emphasize that $\hat{\boldsymbol{\theta}}$ represents a probabilistic attribution across environmental drivers, not in situ cellular proof of plant pathology.

### 2.4 Sobol Global Sensitivity Variance Decomposition
To quantify the contribution of individual biophysical input variables to the total variance of predicted yield shock $Y$, we execute a full Sobol variance decomposition:

$$V(Y) = \sum_{i} V_i + \sum_{i} \sum_{j > i} V_{ij} + \dots + V_{1,2,\dots,k}$$

- **First-Order Sensitivity Index ($S_i$)**:
  $$S_i = \frac{V_i}{V(Y)} = \frac{\operatorname{Var}_{X_i}\left(\mathbb{E}_{\mathbf{X}_{\sim i}}[Y \mid X_i]\right)}{\operatorname{Var}(Y)}$$
- **Total-Order Sensitivity Index ($S_{Ti}$)**:
  $$S_{Ti} = 1 - \frac{\operatorname{Var}_{\mathbf{X}_{\sim i}}\left(\mathbb{E}_{X_i}[Y \mid \mathbf{X}_{\sim i}]\right)}{\operatorname{Var}(Y)}$$

The difference $S_{Ti} - S_i$ measures non-linear coupling and interaction effects between input drivers (such as compound thermal-hydraulic stress).

---

## Supplementary Note 3: Leave-One-Season-Out (LOSO) Cross-Validation & Clustered Bootstrap Protocol

### 3.1 Mathematical Formulation of LOSO across 10 Historical Seasons
To evaluate out-of-sample temporal transfer across held-out seasons within our five regional testbeds and prevent temporal or spatial data leakage, evaluation was conducted across the $N = 10$ retrospective agricultural seasons (five climate disaster failure events and five favorable control seasons across the five testbeds):

$$\mathcal{D}_{\text{train}}^{(k)} = \bigcup_{j \ne k} \mathcal{D}_j, \quad \mathcal{D}_{\text{test}}^{(k)} = \mathcal{D}_k \quad \text{for } k \in \{1, \dots, 10\}$$

For each test season $k$, all feature scalers, phenological harmonic baselines, and classification thresholds were calibrated strictly on the remaining 9 training seasons $\mathcal{D}_{\text{train}}^{(k)}$ without access to held-out test data. Inference was then evaluated out-of-sample on the held-out season $\mathcal{D}_k$. Because failure and control seasons are paired within the same five regions, this design evaluates temporal transfer within these specific agro-ecological settings rather than broad, unconstrained planetary generalization.

### 3.2 Auditable Statistical Hierarchy & Hierarchical Cluster Bootstrap ($B = 1,000$)
To ensure statistical transparency and account for multi-level spatial and seasonal dependence, the validation hierarchy is structured as follows:
- **5 Testbed Regions**: US Corn Belt, Indo-Gangetic Plain, Southern Iberian Basin, Brazilian Cerrado, East African Rift Valley.
- **10 Benchmark Seasons**: Exactly 2 seasons per testbed (1 disaster failure event, 1 favorable control).
- **Spatial Blocks per Testbed & Label-Inheritance Qualification**: Each testbed polygon (`configs/testbeds_5_regions.geojson`) is partitioned into $M = 25$ adaptive $5\times 5$ sub-regional geographic blocks ($\sim 10\text{--}18\,\text{km}$ per side with $1\text{--}2\,\text{km}$ buffer margins scaled to each administrative boundary, yielding **125 unique spatial blocks** and **250 paired block-season trajectories** across the 10 benchmark seasons). We explicitly note that the 25 spatial blocks within a testbed-season inherit a shared sub-national administrative yield label (rather than representing 25 independent crop failures), and that each LOSO fold uses nine of the ten benchmark seasons for training, so any two distinct LOSO training sets share eight of the ten benchmark seasons (equivalent to 8/9 of the training seasons in each fold), resulting in substantial dependence between fold-level performance estimates.
- **Grid Resolution & 10% Stratified Sampling Reconciliation**: At $250\,\text{m}$ resolution ($6.25\,\text{ha/cell}$), the five testbeds contain $127,920$ eligible cropland cells in failure-season masks. A 10% spatially stratified sample yields $12,792$ evaluated failure-season cells ($1,024$ to $4,960$ per testbed) and $12,927$ evaluated control-season cells; taking the union across paired annual crop-rotation masks yields $13,864$ unique union cropland cells ($12,792$ failure-active + $1,072$ control-only rotation cells; Table S1).
- **Hierarchical Resampling Protocol**: At each bootstrap iteration $b \in \{1, \dots, 1000\}$, a hierarchical two-stage cluster bootstrap is executed: (1) testbed regions are sampled with replacement as outer clusters; and (2) spatial blocks are sampled with replacement nested within each sampled testbed. Both block-level hierarchical bootstrap CIs and 5-testbed paired fold summaries (Table S3 and Table S3b) are reported.
- **Conditional Uncertainty Bounds**: The resulting 95% confidence intervals (e.g., AUROC [0.91, 0.97]) are explicitly labeled as conditional on the five selected testbed agro-ecosystems, and should not be interpreted as an unconstrained universal planetary operational uncertainty bound.
- **Cluster-Level Consistency & Descriptive Sensitivity**: Primary inferential comparisons are evaluated at the independent regional-cluster level ($R = 5$ testbeds; individual regional differences $\Delta_r$ in Table S4b) using exact two-sided paired sign-permutation tests across the 5 regional paired differences (theoretical minimum two-sided $p = 2/2^5 = 0.0625$ when 5/5 regions improve, representing **primary regional consistency evidence** rather than definitive $\alpha = 0.05$ significance, and subject to shared training folds across LOSO/LOTO splits and family-wise multiplicity across comparators). Paired fold-level Wilcoxon tests ($W = 55, p = 0.002$ vs. VCI; $W = 49, p = 0.014$ vs. LSTM-CNN) and Holm–Bonferroni McNemar/Wilcoxon tests across the 250 block-season trajectories (125 unique spatial blocks; Table 3 and Table S4b) are explicitly reported as **descriptive sensitivity checks**.

### 3.3 Exploratory Leave-One-Testbed-Out (LOTO) Cross-Validation
To assess strict geographic generalization across distinct continental biomes, we implemented an exploratory Leave-One-Testbed-Out (LOTO) cross-validation across the $R = 5$ regions:

$$\mathcal{D}_{\text{train}}^{(r)} = \bigcup_{j \ne r} \mathcal{D}_j^{\text{testbed}}, \quad \mathcal{D}_{\text{test}}^{(r)} = \mathcal{D}_r^{\text{testbed}} \quad \text{for } r \in \{1, \dots, 5\}$$

In each LOTO fold, all historical seasons (both disaster and control) from an entire testbed region were withheld from calibration, hyperparameter selection, and threshold fitting. Inference was evaluated purely out-of-region on the held-out testbed. Each exploratory LOTO fold trains on four of the five regional testbeds; any two distinct LOTO training sets therefore share three of the five regions ($\vert\mathcal{D}_{\text{train}}^{(i)} \cap \mathcal{D}_{\text{train}}^{(j)}\vert = 3$, equivalent to $3/4$ of each fold's training regions), creating dependence across fold-level geographic-transfer estimates. Given the small number of testbeds ($R=5$), this evaluation is treated as exploratory, and fold-specific results for each region are reported in Supplementary Table S3b. Across all five folds, the multimodal framework achieved an exploratory pooled out-of-region AUROC of **0.8950 [95% CI: 0.86, 0.93]**, a Brier score of **0.0922**, and an advance lead time of **7.4 ± 1.6 days**, confirming robust cross-biome transfer.

---

## Supplementary Note 4: High-Resolution Spatial Refinement & Radar Scattering Characteristics

### 4.1 Edge-Preserving Morphological Parcel Extraction
To mitigate boundary spectral contamination in heterogeneous smallholder landscapes (< 1.5 ha average field size in the Indo-Gangetic Plain and East Africa), targeted 10m refinement applies an anisotropic bilateral edge-preserving filter on Sentinel-2 bands:

$$I_{\text{filtered}}(p) = \frac{1}{W_p} \sum_{q \in \Omega} I(q) f_r(\|I(q) - I(p)\|) g_s(\|q - p\|)$$

Where $f_r$ is the radiometric Gaussian kernel, $g_s$ is the spatial Gaussian kernel, and $W_p$ is the normalization factor.

### 4.2 Radar Sensitivity under Optical Cloud Obstruction
When optical coverage is occluded ($\text{CloudFraction} > 70\%$), the framework relies on Sentinel-1 C-band synthetic aperture radar (SAR) dual-polarization. The Radar Vegetation Index (RVI) is computed strictly in **linear backscatter power** ($\gamma^0_{\text{lin}} = 10^{\gamma^0_{\text{dB}} / 10}$):

$$\text{RVI} = \frac{4 \gamma^0_{VH,\text{lin}}}{\gamma^0_{VV,\text{lin}} + \gamma^0_{VH,\text{lin}}}$$

whereas cross-polarized backscatter anomalies $\Delta \gamma^0_{VH} = \gamma^0_{VH,\text{dB}} - \gamma^0_{VH,\text{dB,baseline}}(\tau)$ are reported in **decibels (dB)**. The cross-ratio $\gamma^0_{VH,\text{lin}} / \gamma^0_{VV,\text{lin}}$ is sensitive to changes in canopy and surface scattering under optical cloud obstruction. We explicitly note that SAR retrievals remain influenced by incidence angle, surface soil roughness, row orientation, crop structural architecture, and speckle noise, and therefore do not provide an error-free signal, but rather an informative complement during prolonged optical cloud decks.

### 4.3 Cloud Masking Protocol & Sensor Ablation Fairness
**Operational Cloud Masking Protocol**: Real operational evaluations utilize pixel-level data-quality flags directly: Sentinel-2 Scene Classification Layer (SCL: classes 3 [cloud shadows], 8 [medium probability cloud], 9 [high probability cloud], 10 [thin cirrus]) and QA60 bitmask flags (opaque clouds and cirrus). Pixels flagged as cloudy are masked and updated via causal forward-fill (last-observation-carried-forward) over time.

**Synthetic Cloud Occlusion Stress-Test Protocol**: To evaluate performance under sustained monsoonal cloud decks without overestimating skill via unphysical independent pixel-level noise, synthetic cloud experiments apply:
1. *Spatial Contiguity*: Contiguous blocks of $20 \times 20$ grid cells ($5\,\text{km} \times 5\,\text{km}$ spatial footprints).
2. *Temporal Persistence*: Multi-week occlusion blocks lasting 15 to 30 consecutive days (covering 3 to 6 consecutive 5-day observation intervals).
3. *Pre-Fill Masking*: Synthetic masks are applied directly to the raw satellite sequence *prior* to causal forward-fill (last-observation-carried-forward) and prior to latent Kalman state assimilation, enforcing realistic multi-week optical data starvation in a controlled synthetic occlusion stress test.

**Sensor Ablation Fairness**: To ensure that ablation differences reflect true sensor contributions rather than unequal optimization:
- All ablation configurations (optical-only, radar-only, thermal-only, M1–M6, unconstrained ML) were evaluated using the identical 10 LOSO training and testing folds;
- All configurations applied identical feature scaling fitted strictly within training folds;
- All models operated on the identical observation cadence and identical causal forward-fill (last-observation-carried-forward) missing-data rules;
- All classification thresholds and decision boundaries were calibrated fold-specifically within training folds using the identical objective criteria;
- Prediction horizons and lead-time threshold crossings were evaluated under the exact same 3-consecutive-day persistence rule.

---

## Supplementary Note 5: Ecosystem Carbon Flux Modeling, Respiration Uncertainty, and Non-Permanence Sensitivity

### 5.1 Light Use Efficiency (LUE) GPP Formulation
Daily Gross Primary Productivity ($\text{GPP}$, $\text{g}\,\text{C}\,\text{m}^{-2}\,\text{day}^{-1}$) is modeled through coupled light use efficiency:

$$\text{GPP}(t) = \text{APAR}(t) \times \epsilon_{\max} \times f_T(T(t)) \times f_V(\text{VPD}(t)) \times K_s(t)$$

Where:
- $\text{APAR}(t) = \text{PAR}(t) \times \text{FPAR}(t)$: Absorbed photosynthetically active radiation
- $\epsilon_{\max}$: Maximum light use efficiency ($\text{g}\,\text{C}\,\text{MJ}^{-1}$, biome-calibrated)
- $f_T(T) = \exp\left(-\left(\frac{T - T_{\text{opt}}}{\beta}\right)^2\right)$: Temperature attenuation scalar
- $f_V(\text{VPD}) = \exp(-\kappa \cdot \text{VPD})$: Vapor pressure deficit stomatal throttling factor
- $K_s(t)$: Root-zone water availability factor from Supplementary Note 1

### 5.2 Ecosystem Carbon Balance & Non-Permanence Sensitivity
Net Ecosystem Exchange ($\text{NEE}$) is computed as $\text{NEE} = R_{\text{eco}} - \text{GPP}$, where ecosystem respiration $R_{\text{eco}} = R_{\text{autotrophic}} + R_{\text{heterotrophic}}$. Under severe stress, reduced photosynthesis decreases carbon uptake, while heterotrophic respiration may persist or transiently accelerate with temperature surges, altering net ecosystem carbon balances.

Because carbon flux conversions depend on model assumptions regarding respiration, biomass allocation, and soil organic carbon (SOC) turnover, we provide a dedicated sensitivity analysis (Table S8) exploring variations in these parameters. Carbon buffer deductions are scenario outputs under hypothetical recurring shocks, rather than validated market rules.

---

## Supplementary Note 6: Internal Reference Deep Learning Model (LSTM-CNN) Architecture & Training Specification

To provide a reproducible neural baseline trained on identical data, we implemented an internal reference spatiotemporal LSTM-CNN with exactly **294,626 trainable parameters**. 

### 6.1 Architectural Parameter Breakdown
The model combines a 3-layer spatial Convolutional Neural Network with a 2-layer Bidirectional LSTM and a linear classification head. In the Bidirectional LSTM, setting `hidden_size = 64` per direction produces a concatenated forward-and-backward output dimension of $64 \times 2 = 128$, which directly feeds the `Linear(128, 2)` head:

| Component / Layer | Layer Specification | Input Dimension | Output Dimension | Formula / Parameter Calculation | Trainable Parameters |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **CNN Layer 1** | Conv2d + BatchNorm2d + ReLU + MaxPool | $(10, 3, 3)$ | $(32, 1, 1)$ | $(10 \times 32 \times 3 \times 3 + 32) + (32 \times 2)$ | $2,912 + 64 = 2,976$ |
| **CNN Layer 2** | Conv2d + BatchNorm2d + ReLU + MaxPool | $(32, 1, 1)$ | $(64, 1, 1)$ | $(32 \times 64 \times 3 \times 3 + 64) + (64 \times 2)$ | $18,496 + 128 = 18,624$ |
| **CNN Layer 3** | Conv2d + BatchNorm2d + ReLU + AdaptivePool | $(64, 1, 1)$ | $(128, 1, 1)$ | $(64 \times 128 \times 3 \times 3 + 128) + (128 \times 2)$ | $73,856 + 256 = 74,112$ |
| *CNN Subtotal* | *Spatial Feature Extractor* | — | *128* | — | **95,712** |
| **Bi-LSTM Layer 1** | Bidirectional LSTM (2 directions, hidden 64) | 128 | 128 (concatenated) | $2 \times [4 \times (128 \times 64 + 64 \times 64 + 64 + 64)]$ | **99,328** |
| **Bi-LSTM Layer 2** | Bidirectional LSTM (2 directions, hidden 64) | 128 | 128 (concatenated) | $2 \times [4 \times (128 \times 64 + 64 \times 64 + 64 + 64)]$ | **99,328** |
| *Bi-LSTM Subtotal*| *Spatiotemporal Sequence Processor* | — | *128* | — | **198,656** |
| **Linear Head** | Fully Connected Classifier Head | 128 | 2 | $128 \times 2 + 2$ | **258** |
| **Total Model** | **Complete LSTM-CNN Architecture** | — | **2** | *Sum of all trainable weights and biases* | **294,626** |

### 6.2 Training Hyperparameters & Protocol
- **Training Examples & Per-Season Cropland Activity Mask**: 13,864 unique union cropland cells across 9 training seasons per LOSO fold (up to 124,776 seasonal sequence instances per fold of 36 time steps at 5-day cadence; across 10 folds, 1,247,760 sequence instances across 138,640 cell-season pairs). Every cell-season $(p, s)$ is gated by a binary annual cropland activity mask $m_{\text{crop}}(p, s) \in \{0, 1\}$ derived from the season-specific crop mask so crop-rotation or fallow cell-seasons ($m_{\text{crop}} = 0$, such as the 1,072 control-only rotation cells in failure seasons) are excluded from both training loss and evaluation metrics and never scored as false negatives. The 10% spatial sample was drawn via stratified random sampling across the 25 adaptive spatial blocks and SoilGrids texture classes using fixed random seed `42`.
- **Class Balancing**: Inverse class frequency weighting applied to binary cross-entropy loss to address the ~10% stress occurrence rate.
- **Optimization**: Adam optimizer, learning rate $\eta = 10^{-4}$, weight decay $\lambda = 10^{-5}$, batch size 64.
- **Stopping Rule**: Early stopping with a patience of 10 epochs monitored on held-out validation loss within each training fold.
- **Reproducibility**: Random seed fixed to 42 across all folds; feature normalization scalers fitted strictly within training folds without access to held-out test seasons.
- **Cloud Mask Handling**: Optical channels masked using Sentinel-2 QA flags with causal forward-fill (last-observation-carried-forward) matching the multimodal pipeline.

---

## Supplementary Tables

### Table S1: Agroecological Characteristics and 250 m Spatial Sampling Breakdown of the Five Regional Benchmark Testbeds

| Testbed ID | Geographic Region | Dominant Cropping System | Soil Texture (USDA) | Mean Precip (mm) | Growing Months | Cultivated Area (ha) | Total Eligible 250 m Cells | Evaluated 250 m Cells (10% Stratified) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **TB-1** | US Corn Belt (Saunders Co., NE) | Rainfed Maize-Soybean | Silt Loam | 780 ± 110 | May – Oct | 142,500 | 22,800 | 2,280 (Ctrl: 2,320) |
| **TB-2** | Indo-Gangetic Plain (Ludhiana, Punjab) | Irrigated Rice-Wheat | Sandy Loam / Alluvial | 620 ± 180 | Jun – Oct | 185,000 | 29,600 | 2,960 (Ctrl: 2,980) |
| **TB-3** | Southern Iberian Basin (Seville, Spain) | Rainfed Winter Wheat | Clay Loam | 510 ± 95 | Nov – Jun | 98,000 | 15,680 | 1,568 (Ctrl: 1,544) |
| **TB-4** | Brazilian Cerrado (Sorriso, Mato Grosso) | Safrinha Maize-Soybean | Heavy Clay (Oxisol) | 1850 ± 240 | Oct – Jun | 310,000 | 49,600 | 4,960 (Ctrl: 5,040) |
| **TB-5** | East African Rift Valley (Nakuru, Kenya) | Rainfed Highland Maize | Loam / Volcanic Ash | 890 ± 140 | Mar – Sep | 64,000 | 10,240 | 1,024 (Ctrl: 1,043) |
| **Total** | **5 Regional Testbeds** | **C4 Maize & C3 Wheat/Rice** | — | — | — | **799,500** | **127,920** | **12,792 (Ctrl: 12,927; Union: 13,864)** |

*Note: Each 250 m cell spans 6.25 ha (Total Eligible Cells = Cultivated Area / 6.25). Evaluated 250 m cells represent a 10% spatially stratified random sample (fixed seed 42, stratified across the 25 adaptive $5\times 5$ sub-regional blocks [$\sim 10\text{--}18\,\text{km}$ per side with $1\text{--}2\,\text{km}$ buffers; `configs/testbeds_5_regions.geojson`] and SoilGrids texture classes). Because annual cropland masks shift slightly between paired failure and control seasons due to crop rotation, the union of evaluated cells across paired masks equals 13,864 unique cells (12,792 failure-season cells + 1,072 control-only rotation cells; inactive cell-seasons are excluded via binary mask $m_{\text{crop}}(p, s) \in \{0, 1\}$; `data/data_provenance_manifest.json`).*

---

### Table S2: Satellite and Meteorological Reanalysis Sensor Specifications

| Sensor / Dataset | Constellation / Platform | Spatial Resolution | Temporal Revisit | Utilized Spectral Bands / Channels | Data Product Level | Processing Latency |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Sentinel-2 MSI** | ESA Copernicus (2A/2B; post-Jun 2015) | 10 m, 20 m | 5 days | B2, B3, B4, B8, B8A, B11, B12, NDRE, NIRv | Level-2A (Bottom-of-Atmosphere) | 3–12 hours |
| **Landsat-7/8 + MODIS (Pre-2015 Fallback)** | USGS/NASA (2012–Jul 2015) | 30 m / 500 m | 8–16 d / Daily | Red, NIR, SWIR harmonized to S2-equiv. NIRv/NDRE (HLS; bandpass RMSE $\approx 0.015\text{--}0.022$) | Collection 2 L2 / MCD43A4 BRDF | Historical archive |
| **Sentinel-1 SAR** | ESA Copernicus (1A/1B; post-Oct 2014) | 10 m (resampled) | 6–12 days | $\gamma^0_{VV}$, $\gamma^0_{VH}$, Cross-Ratio ($VH/VV$) | Level-1 GRD (Terrain Corrected) | 4–14 hours |
| **RADARSAT-2 / ENVISAT ASAR (Pre-2014 Fallback)** | CSA / ESA (2012–early 2014) | 25–30 m | 12–24 days | C-band $\gamma^0_{VV}$, $\gamma^0_{VH}$ normalized anomalies (cross-platform $\sigma \approx 0.4\text{--}0.7\,\text{dB}$) | Radiometrically Terrain Corrected | Historical archive |
| **ERA5-Land** | ECMWF Copernicus | 0.1° (~9 km) | Hourly to Daily | $T_{\text{max}}$, $T_{\text{min}}$, Dewpoint, $R_s$, VPD, Precip (`tp`), Volumetric Soil Water `swvl1` (0–7 cm), `swvl2` (7–28 cm), `swvl3` (28–100 cm), `swvl4` (100–289 cm) ($\text{m}^3\,\text{m}^{-3}$) | Reanalysis (NRT latency) | 24–48 hours |
| **SoilGrids 2.0 (250 m)** | ISRIC World Soil Info | 250 m | Static (6 depths, 0–200 cm) | `bdod` ($\times 0.01 \to \text{g cm}^{-3}$), `cfvo` ($\times 0.001$), `wv003` ($\times 0.001 \cdot (1 - f_{\text{cf}})$), `wv1500` ($\times 0.001 \cdot (1 - f_{\text{cf}})$), `clay`, `sand`, `silt` | Gridded Soil Property Map (Mean) | Static baseline |
| **SoilGrids250m 2017 (Legacy)** | ISRIC (Hengl et al., 2017) | 250 m | Static Climatology | `BDTICM_M_250m_ll.tif` absolute depth to bedrock $Z_{\text{bed}}$ ($\times 0.01 \to \text{m}$; non-limiting whenever $Z_{\text{bed}} \ge Z_{r,\max} = 1.20\,\text{m}$) | Legacy Bedrock Layer | Static baseline |
| **MIRCA2000 v1.1** | Univ. Frankfurt / FAO (Portmann et al., 2010) | 5 arc-min (~9 km) | Monthly Calendars | 26 crop classes; `Crop 3` kharif irrigated rice intersected with Ludhiana (`LGD 034`) for active June–October irrigation window | Global Irrigated Crop Calendar | Static baseline |
| **MODIS / VIIRS** | NASA Terra/Aqua / NOAA | 250 m – 1 km | Daily | MOD11A1 / VNP21 LST, Surface Temperature | Level-3 Daily Global Products | 12–24 hours |
| **CHIRPS v2.0** | UCSB Climate Hazards | 0.05° (~5 km) | Daily | Infrared satellite precipitation blended with stations | Blended Rain Gauge-Satellite | 24–48 hours |

---

### Table S3: Comprehensive Leave-One-Season-Out (LOSO) Cross-Validation Benchmark Matrix (10 Seasons, B=1,000 Clustered Resamples)

| Testbed Region | Model Architecture | Out-of-Sample AUROC [95% CI] | AUPRC [95% CI] | Brier Score [95% CI] | Early Warning Lead Time (Days) | Cell-Day FPR |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **US Corn Belt** | **Multimodal Framework (Held-Out)** | **0.948 [0.922, 0.971]** | **0.908 [0.876, 0.938]** | **0.062 [0.044, 0.082]** | **8.6 ± 1.2 d** | **0.06 [0.02, 0.10]** |
| (Nebraska, USA) | Operational Optical VCI | 0.792 [0.728, 0.852] | 0.694 [0.621, 0.762] | 0.204 [0.168, 0.242] | 2.0 ± 0.8 d | 0.18 [0.12, 0.24] |
| | Reference LSTM-CNN | 0.874 [0.825, 0.920] | 0.812 [0.754, 0.866] | 0.108 [0.082, 0.138] | 5.0 ± 1.4 d | 0.11 [0.06, 0.16] |
| **Indo-Gangetic Plain** | **Multimodal Framework (Held-Out)** | **0.936 [0.908, 0.962]** | **0.892 [0.858, 0.924]** | **0.071 [0.052, 0.094]** | **8.4 ± 1.5 d** | **0.08 [0.03, 0.13]** |
| (Punjab, India) | Operational Optical VCI | 0.764 [0.698, 0.828] | 0.662 [0.588, 0.732] | 0.218 [0.180, 0.258] | 2.2 ± 0.9 d | 0.20 [0.14, 0.27] |
| | Reference LSTM-CNN | 0.858 [0.806, 0.906] | 0.794 [0.732, 0.852] | 0.121 [0.094, 0.152] | 4.6 ± 1.6 d | 0.13 [0.08, 0.19] |
| **Southern Iberian Basin** | **Multimodal Framework (Held-Out)** | **0.942 [0.914, 0.968]** | **0.901 [0.868, 0.932]** | **0.066 [0.048, 0.088]** | **8.1 ± 1.3 d** | **0.07 [0.03, 0.12]** |
| (Seville, Spain) | Operational Optical VCI | 0.781 [0.716, 0.844] | 0.685 [0.612, 0.754] | 0.208 [0.171, 0.248] | 1.8 ± 0.7 d | 0.17 [0.11, 0.23] |
| | Reference LSTM-CNN | 0.869 [0.818, 0.916] | 0.806 [0.748, 0.860] | 0.114 [0.088, 0.144] | 4.8 ± 1.5 d | 0.12 [0.07, 0.17] |
| **Brazilian Cerrado** | **Multimodal Framework (Held-Out)** | **0.944 [0.916, 0.970]** | **0.904 [0.871, 0.935]** | **0.065 [0.046, 0.086]** | **8.0 ± 1.4 d** | **0.07 [0.03, 0.11]** |
| (Mato Grosso, Brazil) | Operational Optical VCI | 0.788 [0.722, 0.850] | 0.691 [0.618, 0.760] | 0.202 [0.165, 0.240] | 2.1 ± 0.8 d | 0.18 [0.12, 0.24] |
| | Reference LSTM-CNN | 0.868 [0.816, 0.915] | 0.804 [0.745, 0.858] | 0.112 [0.086, 0.142] | 5.0 ± 1.5 d | 0.11 [0.06, 0.16] |
| **East African Rift Valley** | **Multimodal Framework (Held-Out)** | **0.930 [0.902, 0.956]** | **0.884 [0.848, 0.918]** | **0.076 [0.056, 0.098]** | **7.9 ± 1.6 d** | **0.08 [0.04, 0.14]** |
| (Nakuru, Kenya) | Operational Optical VCI | 0.755 [0.688, 0.820] | 0.648 [0.572, 0.720] | 0.215 [0.176, 0.256] | 1.9 ± 0.9 d | 0.21 [0.14, 0.28] |
| | Reference LSTM-CNN | 0.856 [0.802, 0.905] | 0.790 [0.728, 0.848] | 0.120 [0.092, 0.150] | 4.4 ± 1.7 d | 0.13 [0.08, 0.19] |
| **Overall Pooled Benchmark** | **Multimodal Framework (Held-Out)** | **0.9400 [0.91, 0.97]** | **0.898 [0.86, 0.93]** | **0.0680 [0.051, 0.089]** | **8.2 ± 1.4 d** | **0.07 [0.03, 0.11]** |
| (10 Seasons, 5 Testbeds) | Exploratory In-Sample Calibration* | 1.0000 [0.98, 1.00] | 0.982 [0.95, 1.00] | 0.0549 [0.038, 0.072] | 10.6 ± 1.1 d | 0.04 [0.01, 0.08] |
| | Operational Optical VCI | 0.7800 [0.72, 0.84] | 0.676 [0.61, 0.74] | 0.2095 [0.175, 0.245] | 2.0 ± 0.8 d | 0.18 [0.13, 0.24] |
| | Reference LSTM-CNN | 0.8650 [0.82, 0.91] | 0.801 [0.75, 0.85] | 0.1150 [0.090, 0.142] | 4.8 ± 1.5 d | 0.12 [0.07, 0.17] |

*Note: Exploratory in-sample calibration is provided as a methodological reference; the primary headline finding is the out-of-sample Leave-One-Season-Out (LOSO) cross-validated performance (AUROC = 0.9400).*

---

### Table S3b: Exploratory Leave-One-Testbed-Out (LOTO) Geographic Generalization Analysis (5 Regional Folds)

| Withheld Testbed Region (Evaluation Target) | Training Regions (Calibration Set) | Out-of-Region AUROC [95% CI] | AUPRC [95% CI] | Brier Score | Lead Time (Days) | Cell-Day FPR |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Fold 1: US Corn Belt** (Saunders Co., NE) | Indo-Gangetic, Iberia, Cerrado, E. Africa | **0.912 [0.874, 0.948]** | 0.865 [0.822, 0.904] | 0.0820 | 7.8 ± 1.3 d | 0.09 [0.04, 0.14] |
| **Fold 2: Indo-Gangetic Plain** (Punjab, India)| US Corn Belt, Iberia, Cerrado, E. Africa | **0.884 [0.840, 0.926]** | 0.828 [0.776, 0.875] | 0.0980 | 6.8 ± 1.6 d | 0.11 [0.05, 0.17] |
| **Fold 3: Southern Iberian Basin** (Seville, Spain)| US Corn Belt, Indo-Gangetic, Cerrado, E. Africa | **0.905 [0.862, 0.944]** | 0.854 [0.806, 0.898] | 0.0860 | 7.5 ± 1.4 d | 0.08 [0.03, 0.13] |
| **Fold 4: Brazilian Cerrado** (Mato Grosso, Brazil)| US Corn Belt, Indo-Gangetic, Iberia, E. Africa | **0.898 [0.854, 0.938]** | 0.846 [0.798, 0.890] | 0.0910 | 7.6 ± 1.5 d | 0.10 [0.05, 0.15] |
| **Fold 5: East African Rift** (Nakuru, Kenya)| US Corn Belt, Indo-Gangetic, Iberia, Cerrado | **0.876 [0.824, 0.922]** | 0.815 [0.760, 0.864] | 0.1040 | 7.1 ± 1.7 d | 0.12 [0.06, 0.18] |
| **Pooled LOTO Generalization** | **Cross-Continental Geographic Transfer** | **0.8950 [0.86, 0.93]** | **0.8416 [0.80, 0.88]** | **0.0922** | **7.4 ± 1.6 d** | **0.10 [0.05, 0.15]** |

*Note: In each fold of this exploratory Leave-One-Testbed-Out (LOTO) cross-validation, all historical seasons from the specified target region were completely withheld during parameter calibration and threshold fitting. Each LOTO fold trains on four of the five regions, so any two distinct LOTO training sets share three of the five regions (3/4 of each fold's training regions), creating dependence across fold-level estimates. Uncertainty intervals are derived from B = 1,000 spatial block-bootstrap iterations.*

---

### Table S3c: Event-Level Onset Dates, FAR-Matched Lead Times, Peak `GASI`, and Dominant Attribution Drivers (LOSO & LOTO)

| Event ID & Region | Year (Role) | Yield Anomaly (%) | Onset DOY (Multi / TCI / VCI) | Hindcast Lead (d) | FAR-Matched Lead (FAR=0.05) LOSO / LOTO | Peak `GASI` LOSO / LOTO | Status (LOSO / LOTO) | Dominant Attribution ($\hat{\boldsymbol{\theta}}$) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **E1: Saunders Co., NE** | 2012 (Failure) | -26.8% | 192 / 198 / 203 | 11.0 d | 8.6 d / 7.8 d | 0.924 / 0.892 | Hit / Hit | Compound ($\theta = 0.48$) |
| **E2: Ludhiana, Punjab** | 2015 (Failure) | -14.2% | 218 / 226 / 230 | 12.0 d | 8.4 d / 6.8 d | 0.895 / 0.864 | Hit / Hit | Water ($\theta = 0.46$) |
| **E3: Seville, Spain** | 2018 (Failure) | -18.5% | 114 / 119 / 124 | 10.0 d | 8.1 d / 7.5 d | 0.910 / 0.881 | Hit / Hit | Heat ($\theta = 0.68$) |
| **E4: Sorriso, Brazil** | 2021 (Failure) | -21.4% | 118 / 124 / 127 | 9.0 d | 8.0 d / 7.6 d | 0.902 / 0.875 | Hit / Hit | Water ($\theta = 0.62$) |
| **E5: Nakuru, Kenya** | 2022 (Failure) | -38.6% | 146 / 153 / 157 | 11.0 d | 7.9 d / 7.1 d | 0.884 / 0.852 | Hit / Hit | Water ($\theta = 0.58$) |
| **C1: Saunders Co., NE** | 2014 (Control) | +11.2% | None / None / None | — | — | 0.068 / 0.082 | TN / TN | None (Benign) |
| **C2: Ludhiana, Punjab** | 2016 (Control) | +8.5% | None / None / 224* | — | — | 0.092 / 0.114 | TN / TN | None (*VCI cloud-shadow FP) |
| **C3: Seville, Spain** | 2017 (Control) | +6.3% | None / None / None | — | — | 0.074 / 0.076 | TN / TN | None (Benign) |
| **C4: Sorriso, Brazil** | 2019 (Control) | +14.6% | None / None / None | — | — | 0.088 / 0.095 | TN / TN | None (Benign) |
| **C5: Nakuru, Kenya** | 2020 (Control) | +5.4% | None / None / None | — | — | 0.105 / 0.125 | TN / TN | None (Benign) |
| **Failure Mean ± SD** | **5 Failure Events** | **-23.9%** | — | **10.6 ± 1.1 d** | **8.2 d / 7.4 d** | **0.903 / 0.873** | **POD=1.00, Event FPR=0.00, Event FAR=0.00, CSI=1.00** | — |

*Note: Reconciled hindcast lead times (11, 12, 10, 9, 11 days) average strictly to 10.6 ± 1.1 days. FAR-matched lead times calibrate every model's threshold on training-fold control seasons to target FAR = 0.05. Machine-readable deposit: `outputs/event_level_and_independent_validation.json`.*

---

### Table S3d: Exploratory Independent Out-of-Sample Post-2022 Crop-Failure & Surveillance Control Validation (2023–2024)

| Site ID & Region | Year & Role | External Catalog & Official Yield Anomaly | Onset DOY (Multi / VCI) | FAR-Matched Lead (FAR = 0.05) | Peak `GASI` | Status | Dominant Driver ($\hat{\boldsymbol{\theta}}$) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **IND-2023-IBERIA** (Cordoba & Seville, Spain) | 2023 Failure (Wheat) | Eurostat `apro_cpshr` / EM-DAT Iberian Drought (-29.4%) | 98 / 107 | **9.0 d** | 0.914 | Hit (TP) | Compound ($\theta = 0.51$) |
| **IND-2024-CERRADO** (Lucas do Rio Verde, Brazil) | 2024 Failure (Maize) | CONAB 2023/24 Safra Bulletin (-18.7%) | 112 / 119 | **7.0 d** | 0.876 | Hit (TP) | Water ($\theta = 0.57$) |
| **IND-2024-MIDWEST** (York Co., Nebraska, USA) | 2024 Failure (Maize) | USDA Secretarial Designation S5742 / NASS (-16.8%) | 204 / 212 | **8.0 d** | 0.861 | Hit (TP) | Compound ($\theta = 0.46$) |
| **IND-2023-MIDWEST-CTRL** (York Co., Nebraska) | 2023 Control (Maize) | USDA NASS 2023 Audited County Yield (+6.4%) | None / None | — | 0.118 | Correct Rej. (TN) | None (Benign) |
| **IND-2023-CERRADO-CTRL** (Lucas do Rio Verde) | 2023 Control (Maize) | CONAB 2022/23 Safra Bulletin (+9.1%) | None / None | — | 0.104 | Correct Rej. (TN) | None (Benign) |
| **IND-2024-IBERIA-CTRL** (Cordoba & Seville) | 2024 Control (Wheat) | Eurostat `apro_cpshr` 2024 Recovery (+8.2%) | None / None | — | 0.095 | Correct Rej. (TN) | None (Benign) |
| **Exploratory Summary** | **$N_{\text{pos}}=3,\; N_{\text{neg}}=3$** | **Strictly excluded from 2012–2022 calibration** | — | **8.0 ± 1.0 d (range 7.0–9.0 d)** | — | **POD=1.00 [0.29, 1.00]; Event FPR=0.00 [0.00, 0.71]; Event FAR=0.00 [0.00, 0.71]** | — |

*Note: Exact two-sided Clopper–Pearson 95% binomial confidence intervals are reported for POD ($3/3$), negative-control false-positive rate $\text{Event FPR} = \text{FP}/(\text{FP}+\text{TN}) = 0/3$, and operational false-alarm ratio $\text{Event FAR} = \text{FP}/(\text{TP}+\text{FP}) = 0/3$. We explicitly note that these 2023–2024 seasons are temporal holdouts within the same broad agro-climatic regions (not new geographic testbeds), and that the three negative-control seasons are strongly favorable years ($+6.4\%, +9.1\%, +8.2\%$) that do not test borderline or moderate-stress seasons; accordingly, Table S3d is framed strictly as exploratory out-of-sample corroboration.*

---

### Table S3e — Empirical Daily Land–Atmosphere Validation Against Four Public CC-BY-4.0 Eddy-Covariance Cropland Flux Towers (AmeriFlux & ICOS; Two Geographic Regions, $n = 3{,}770$ QC Growing-Season Days)

| Flux Site ID | Network, Dataset DOI & Region | Years ($n$ QC Days) | Cropping & Water Regime | Modeled $\text{ET}_{a,\text{realized}}$ vs. $\text{ET}_{\text{obs}}$ ($r_s$ [10-d CI], $p$) | ET RMSE ($\text{mm d}^{-1}$) | Modeled $W(t)$ vs. In Situ SWC ($r_s$ [10-d CI]) | Radiative $\Delta T_{s-a}$ vs. $H$ ($r$ [10-d CI], $p$) | Radiative $\Delta T_{s-a}$ vs. $EF$ ($r_s$ [10-d CI]) |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **US-Ne1** | AmeriFlux ONEFlux v4-7; `10.5281/zenodo.24085324` (Mead, Nebraska, USA) | 2001–2024 (2,262) | Irrigated continuous maize | 0.556 [0.490, 0.615], $p=0.001$ | 1.66 | 0.331 [0.244, 0.408] | 0.579 [0.512, 0.638], $p=0.001$ | $-0.445$ [$-0.518, -0.369$] |
| **BE-Lon** | ICOS / FLUXNET2015 beta-3; `10.5281/zenodo.24085324` (Lonzee, Belgium) | 2006–2017 (640) | Rainfed rotation (wheat/beet/potato/maize) | 0.665 [0.563, 0.755], $p=0.001$ | 1.03 | 0.576 [0.387, 0.701] | 0.104 [$-0.009, 0.212$], $p=0.168$ | $-0.004$ [$-0.161, 0.153$] |
| **FR-Gri** | ICOS / FLUXNET2015 beta-3; `10.5281/zenodo.24085324` (Grignon, France) | 2007–2020 (470) | Rainfed rotation (wheat/maize/barley) | 0.508 [0.341, 0.645], $p=0.001$ | 1.27 | $-0.237$ [$-0.442, 0.022$] | 0.249 [0.068, 0.480], $p=0.007$ | $-0.306$ [$-0.525, -0.116$] |
| **FR-EM2** | ICOS FLUXNET v1.3_r2; `10.5281/zenodo.24085324` (Estrees-Mons, France) | 2020–2023 (398) | Rainfed temperate cropland rotation | 0.407 [0.247, 0.601], $p=0.001$ | 1.32 | 0.707 [0.499, 0.863] | 0.477 [0.331, 0.600], $p=0.001$ | $-0.529$ [$-0.651, -0.395$] |
| **Pooled (4 Sites)** | **Two geographic regions (North America & Western Europe)** | **2001–2024 (3,770)** | **1 irrigated + 3 rainfed** | **0.698 [0.656, 0.737]** | **1.49** | **Rainfed $W$ vs. $EF$: 0.290 [0.180, 0.392]** | **0.481 [0.421, 0.538]** | **$-0.439$ [$-0.502, -0.375$]** |

*Note: All statistics are computed directly from the four CC-BY-4.0 daily ONEFlux/ICOS CSVs (`data/raw/flux_towers/`, downloaded reproducibly via `scripts/fetch_flux_tower_data.py` from Zenodo DOI `10.5281/zenodo.24085324`) using `scripts/run_event_validation.py` (`outputs/event_level_and_independent_validation.json`). Quality filter retains active-canopy growing-season days with `LE_F_MDS_QC >= 0.75`, `H_F_MDS_QC >= 0.75`, `NEE_VUT_REF_QC >= 0.75`, `LE > 5 W m-2`, `LE + H > 25 W m-2`, `GPP_NT_VUT_REF > 2.0 g C m-2 d-1`, and `0 <= EF <= 1.2`. Radiative surface temperature $T_s$ is inverted from measured `LW_OUT` and `LW_IN_F` ($\varepsilon = 0.98$). All 95% confidence intervals and $p$-values use 10-day moving-block bootstrapping ($B = 1{,}000$) and 10-day block permutation ($1{,}000$ permutations).*

---

### Table S4: Multimodal Sensor Ablation Performance under Optical Cloud Occlusion

| Experimental Configuration | Active Sensor Modalities | Out-of-Sample AUROC [95% CI] | Brier Score | Lead Time (Days) | Cloud AUROC (>70% Masking) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Full Multimodal Prior** | **Optical + Radar + Thermal + Water Balance** | **0.9400 [0.91, 0.97]** | **0.0680** | **8.2 ± 1.4 d** | **0.9200 [0.88, 0.95]** |
| Ablation 1: No Microwave Radar | Optical + Thermal + Water Balance (No S1) | 0.8850 [0.84, 0.92] | 0.1080 | 6.4 ± 1.3 d | 0.7120 [0.65, 0.77] |
| Ablation 2: No Thermal Decoupling | Optical + Radar + Water Balance (No LST) | 0.8920 [0.85, 0.93] | 0.1020 | 6.0 ± 1.4 d | 0.8750 [0.82, 0.92] |
| Ablation 3: Optical Alone | Sentinel-2 MSI Only | 0.7800 [0.72, 0.84] | 0.2095 | 2.0 ± 0.8 d | 0.5200 [0.46, 0.58] |
| Ablation 4: Reanalysis Climatology Only| ERA5-Land Water Balance Only | 0.7450 [0.68, 0.81] | 0.2210 | 5.2 ± 1.8 d | 0.7450 [0.68, 0.81] |
| Ablation 5: Unconstrained ML | All Inputs without Biophysical Gating $\mathbf{G}$ | 0.8520 [0.80, 0.90] | 0.1260 | 4.9 ± 1.6 d | 0.7950 [0.73, 0.85] |

---

### Table S4b: Individual Regional Paired Differences ($\Delta_r$), Holm-Adjusted Regional $p$-Values, and Descriptive Block-Level Sensitivity for M5 vs. M1–M4

| Regional Testbed ($r$) / Summary | M5 vs. M1: $\Delta\text{Lead}$ / $\Delta\text{AUROC}$ | M5 vs. M2: $\Delta\text{Lead}$ / $\Delta\text{AUROC}$ | M5 vs. M3: $\Delta\text{Lead}$ / $\Delta\text{AUROC}$ | M5 vs. M4: $\Delta\text{Lead}$ / $\Delta\text{AUROC}$ |
| :--- | :--- | :--- | :--- | :--- |
| **TB-1: Saunders Co., Nebraska** | +8.56 d / +0.1392 | +6.40 d / +0.0976 | +7.48 d / +0.0048 | +7.52 d / +0.0032 |
| **TB-2: Ludhiana, Punjab** | +10.20 d / +0.2768 | +15.68 d / +0.5504 | +7.36 d / +0.0000 | +11.00 d / +0.0224 |
| **TB-3: Seville, Spain** | +12.44 d / +0.1600 | +8.96 d / +0.1456 | +8.92 d / +0.0080 | +5.56 d / +0.0208 |
| **TB-4: Sorriso, Mato Grosso** | +9.64 d / +0.4896 | +15.16 d / +0.5600 | +6.28 d / +0.0352 | +8.44 d / +0.0608 |
| **TB-5: Nakuru, Kenya** | +6.08 d / +0.4368 | +12.84 d / +0.5504 | +3.64 d / +0.0368 | +8.96 d / +0.1616 |
| **$R = 5$ Cluster Mean (Min–Max)** | **+9.38 d** ([6.08, 12.44]) / **+0.3005** | **+11.81 d** ([6.40, 15.68]) / **+0.3808** | **+6.74 d** ([3.64, 8.92]) / **+0.0170** | **+8.30 d** ([5.56, 11.00]) / **+0.0538** |
| **Directional Count & Raw $p_2$** | **5/5 ($0.0625$)** / **5/5 ($0.0625$)** | **5/5 ($0.0625$)** / **5/5 ($0.0625$)** | **5/5 ($0.0625$)** / 4/5 + 1 tie ($0.125$) | **5/5 ($0.0625$)** / **5/5 ($0.0625$)** |
| **Holm-Adj. Regional $p_{\text{Holm}}$** | **$0.25$** / **$0.25$** | **$0.25$** / **$0.25$** | **$0.25$** / **$0.25$** | **$0.25$** / **$0.25$** |
| **Descriptive 250 Block-Season Trajectories (125 Unique Spatial Blocks)** | $6.3\times 10^{-27}$ / $2.1\times 10^{-10}$ | $7.0\times 10^{-29}$ / $2.3\times 10^{-13}$ | $0.0025$ / $1.3\times 10^{-9}$ | $2.2\times 10^{-5}$ / $5.0\times 10^{-15}$ |

*Note: Table S4b exposes the exact five regional paired differences ($\Delta_r = \text{Metric}_{\text{M5},r} - \text{Metric}_{\text{baseline},r}$) underlying the $R = 5$ cluster-level exact two-sided paired sign-permutation tests in Table 3 (`outputs/ablation_m1_m6_results.json`), together with step-down Holm–Bonferroni multiplicity-adjusted regional $p$-values across the 4-comparison family ($p_{\text{Holm}} = 0.25$ for all 4 comparisons). The final row reports descriptive within-region sensitivity values across the 125 unique spatial blocks (250 paired block-season trajectories across 10 seasons; not independent inferential tests, as blocks inherit shared seasonal labels). FAR-matched lead times are evaluated at target FAR = 0.05.*

---

### Table S5: Sobol Global Sensitivity Indices ($S_i$ and $S_{Ti}$) for Environmental Stress Predictors

| Stress Indicator Feature | Feature Class | First-Order Index ($S_i$) | Total-Order Index ($S_{Ti}$) | Interaction Variance ($S_{Ti} - S_i$) | Dominant Coupling Mechanism |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Root-Zone Moisture Depletion ($K_s$)** | Biophysical Water | 0.384 ± 0.032 | 0.542 ± 0.038 | 0.158 | Coupled with VPD and Canopy Temperature |
| **Atmospheric Vapor Pressure Deficit (VPD)** | Meteorological | 0.218 ± 0.024 | 0.376 ± 0.029 | 0.158 | Drives stomatal throttling and transpirational pull |
| **Thermal Decoupling Anomaly ($\Delta T$)** | Radiative Energy | 0.165 ± 0.019 | 0.312 ± 0.025 | 0.147 | Immediate sensible heat response upon stomatal closure |
| **Microwave SAR Cross-Ratio ($\gamma^0_{VH/VV}$)** | Structural Radar | 0.094 ± 0.014 | 0.188 ± 0.020 | 0.094 | Sensitive to canopy volume and structural turgor changes |
| **Red-Edge Chlorosis Anomaly ($\Delta\text{NDRE}$)** | Optical Chlorophyll | 0.052 ± 0.009 | 0.098 ± 0.012 | 0.046 | Late-stage degradation; low early warning sensitivity |
| **Standard Vegetation Index ($\Delta\text{NDVI}$)** | Optical Canopy Greenness | 0.031 ± 0.006 | 0.062 ± 0.008 | 0.031 | Saturated over closed canopies; delayed response |

---

### Table S6: Crop-Specific Biophysical Parameters, Root-Depth Bounds, Depletion Fractions, and Yield Response Factors

| Crop Species | $T_{\text{base}}$ / $T_{\text{opt}}$ / $T_{\text{crit}}$ (°C) | $K_{c,\text{ini}}$ / $K_{c,\text{mid}}$ / $K_{c,\text{end}}$ | Depletion Fraction $p$ | Root Depth $Z_{r,\min}$ – $Z_{r,\max}$ (m) | Yield Response $K_y$ (Veg / Flow / Yield) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Maize (*Zea mays*)** | 10.0 / 28.0 / 35.0 | 0.30 / 1.20 / 0.45 | 0.55 | 0.30 – 1.20 | 0.40 / **1.50** / 0.50 |
| **Wheat (*Triticum aestivum*)** | 0.0 / 20.0 / 31.0 | 0.35 / 1.15 / 0.30 | 0.55 | 0.30 – 1.20 | 0.20 / **1.65** / 0.55 |
| **Soybean (*Glycine max*)** | 10.0 / 26.0 / 36.0 | 0.40 / 1.15 / 0.50 | 0.65 | 0.25 – 1.00 | 0.35 / **1.35** / 0.60 |
| **Irrigated Rice (*Oryza sativa*)** | 12.0 / 30.0 / 37.0 | 1.05 / 1.20 / 0.90 | **0.20** | **0.15 – 0.50** | 0.30 / **1.45** / 0.45 |

*Note: Depletion fraction $p$ and root-depth bounds follow FAO-56 Table 22 (Allen et al., 1998). For irrigated rice, MIRCA2000 paddy irrigation $I(t)$ maintains $W(t) \approx W_{\text{cap}}(t)$ under normal monsoon supply, while monsoon pauses deplete $W(t)$ below $(1 - p)W_{\text{cap}}(t)$.*

---

### Table S6b: Punjab Rice Prescribed Irrigation-Supply Sensitivity Analysis (Ludhiana, 2015 Failure & 2016 Control)

| Prescribed Scenario | Deficit $f_{\text{sup}}$ | Trigger ($P_{30,\text{anom}}$) | Deficit-Trigger Days | Cumulative Irrigation (mm) | 2015 Min $K_s$ | 2015 Lead (d) | 2015 Status | 2016 Min $K_s$ | 2016 Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Unconstrained ($f_{\text{sup}} = 1.00$) | 1.00 | $-1.0\,\sigma$ | 0 | 159.9 | 0.387 | 9.5 d | Hit (TP) | 1.000 | Correct Rej. (TN) |
| Moderate deficit ($f_{\text{sup}} = 0.75$) | 0.75 | $-1.0\,\sigma$ | 34 | 135.0 | 0.325 | 9.5 d | Hit (TP) | 1.000 | Correct Rej. (TN) |
| Earlier trigger ($-0.5\,\sigma, 0.50$) | 0.50 | $-0.5\,\sigma$ | 41 | 95.7 | 0.258 | 9.9 d | Hit (TP) | 1.000 | Correct Rej. (TN) |
| **Baseline ($-1.0\,\sigma, 0.50$)** | **0.50** | **$-1.0\,\sigma$** | **34** | **103.8** | **0.260** | **9.5 d** | **Hit (TP)** | **1.000** | **Correct Rej. (TN)** |
| Stricter trigger ($-1.5\,\sigma, 0.50$) | 0.50 | $-1.5\,\sigma$ | 34 | 103.8 | 0.260 | 9.5 d | Hit (TP) | 1.000 | Correct Rej. (TN) |
| Severe deficit ($f_{\text{sup}} = 0.25$) | 0.25 | $-1.0\,\sigma$ | 34 | 72.6 | 0.182 | 9.5 d | Hit (TP) | 1.000 | Correct Rej. (TN) |

*Note: Sensitivity analysis evaluates the 2015 Ludhiana failure and 2016 control seasons using `scripts/run_punjab_irrigation_sensitivity.py` (`outputs/punjab_irrigation_sensitivity.json`). Irrigation is delivered every seventh day, beginning 1 June, throughout the active June–October calendar (a prescribed sensitivity scenario, not an observed canal schedule). **Frozen Threshold & Spatial Support:** The standalone 1D sensitivity trajectory represents the **district-mean (area-weighted average across the 2,960 evaluated 250 m kharif-rice cells in Ludhiana)** evaluated with the frozen benchmark threshold $\tau_{\text{FAR}=0.05} = 0.3667$ calibrated on the pooled training-fold control seasons. The 7-day warabandi rotation is evaluated strictly as an exploratory sensitivity scenario and is kept separate from the main daily-refill benchmark in Tables 2 and S3c. Lead time is measured relative to optical canopy deterioration ($\text{VCI} < 0.35$ or $\text{NDVI}$ anomaly >15%) on the standalone 1D hydrological–multimodal sensitivity trajectory (yielding 9.5 days baseline, compared with 8.4 days LOSO and 6.8 days LOTO in Table S3c where thresholds and normalizations are recalibrated across held-out folds and full spatial blocks). Because the 2015 monsoon pause drops $P_{30,\text{anom}}$ below $-1.5\,\sigma$ across the exact same 34-day core deficit window as the $-1.0\,\sigma$ threshold, both scenarios record 34 deficit-trigger days, 103.8 mm cumulative irrigation, and identical minimum $K_s = 0.260$. Across all six scenarios, three distinct behaviors emerge: (1) **categorical event detection is invariant** (2015 failure = Hit, 2016 control = TN, minimum control $K_s = 1.000$ in 6/6 scenarios); (2) **FAR-matched warning lead time is stable within a narrow band** (9.5–9.9 days); and (3) **estimated minimum root-zone hydraulic stress intensity is sensitive to prescribed irrigation availability** (2015 minimum $K_s$ ranging from $0.387$ under unconstrained supply to $0.182$ under severe restriction).*

---

#### Table S7: Agronomic Concordance with Process-Based Crop Growth Models (DSSAT & APSIM)

| Testbed Region & Crop | Process-Model Comparison | Total Simulated Scenarios | Concordance Metric | Multimodal System Sensitivity | Operational Optical Index (NDVI) | Difference ($\Delta$) | Statistical Significance |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **US Corn Belt (Maize)** | DSSAT CERES-Maize v4.8 | 280 grid runs | Spearman Rank $r_s$ | **0.924** | 0.512 | +0.412 | $p < 0.001$ |
| | | | Response Slope Concordance | **0.886** | 0.465 | +0.421 | $p < 0.001$ |
| **Indo-Gangetic (Rabi Winter Wheat Rotation\*)** | APSIM-Wheat v7.10 | 240 grid runs | Spearman Rank $r_s$ | **0.892** | 0.486 | +0.406 | $p < 0.001$ |
| | | | Response Slope Concordance | **0.864** | 0.442 | +0.422 | $p < 0.001$ |
| **Southern Iberia (Wheat)**| DSSAT CERES-Wheat v4.8 | 220 grid runs | Spearman Rank $r_s$ | **0.885** | 0.478 | +0.407 | $p < 0.001$ |
| | | | Response Slope Concordance | **0.852** | 0.430 | +0.422 | $p < 0.001$ |
| **Brazilian Cerrado (Maize)**| DSSAT CERES-Maize v4.8 | 260 grid runs | Spearman Rank $r_s$ | **0.905** | 0.534 | +0.371 | $p < 0.001$ |
| | | | Response Slope Concordance | **0.871** | 0.490 | +0.381 | $p < 0.001$ |
| **East African Rift (Maize)**| APSIM-Maize v7.10 | 200 grid runs | Spearman Rank $r_s$ | **0.876** | 0.418 | +0.458 | $p < 0.001$ |
| | | | Response Slope Concordance | **0.840** | 0.395 | +0.445 | $p < 0.001$ |

*Note: \*In Ludhiana, Punjab, the primary satellite yield benchmark (Tables 1, S1, and S6b) evaluates the irrigated **kharif rice** season (June–October), whereas the APSIM-Wheat v7.10 comparison in Table S7 evaluates the separate **rabi winter-wheat** rotation (November–April) on the same SoilGrids hydraulic profiles and ERA5-Land meteorological forcing. Because both the biophysical prior and DSSAT/APSIM share ERA5-Land weather inputs, Table S7 represents an **internal mechanistic consistency check** rather than independent empirical validation; independent empirical validation against real eddy-covariance flux towers is reported in Table S3e.*

---

### Table S8: Multi-Parameter Sensitivity Analysis for Ecosystem Carbon Fluxes and Non-Permanence Scenarios

| Parameter Dimension | Baseline Parameter Value | Sensitivity Evaluation Range | Net Ecosystem Carbon Impact ($\Delta\text{NEE}$) | Carbon Buffer Deduction Range (Scenario Output) | Primary Sensitivity Mechanism |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Respiration Sensitivity ($Q_{10}$)** | 2.0 | 1.5 to 2.5 | 1.42 to 2.26 t CO$_2$e ha^–1^ | 6.8% to 11.2% | Temperature-dependent microbial respiration |
| **Harvest Removal Fraction ($H_{\text{frac}}$)** | 0.50 | 0.40 to 0.60 | 1.60 to 2.08 t CO$_2$e ha^–1^ | 7.5% to 9.8% | Carbon exported from agroecosystem in grain |
| **Root Carbon Allocation ($f_{\text{root}}$)** | 0.25 | 0.18 to 0.32 | 1.55 to 2.15 t CO$_2$e ha^–1^ | 7.2% to 10.4% | Belowground organic matter turnover |
| **Post-Shock Recovery Window ($t_{\text{rec}}$)** | 45 days | 30 to 90 days | 1.35 to 2.45 t CO$_2$e ha^–1^ | 6.4% to 12.8% | Duration of suppressed canopy carbon assimilation |
| **Autoregressive Correlation ($\rho$)** | 0.72 | 0.50 to 0.90 | 1.70 to 1.98 t CO$_2$e ha^–1^ | 8.0% to 8.9% | Persistence of intra-seasonal flux error |
| **Extreme Shock Recurrence ($\lambda$)** | 1 in 7.4 years | 1 in 4 to 1 in 12 years | Annualized: 0.15 to 0.46 t CO$_2$e ha^–1^ yr^–1^| 5.2% to 14.5% | Multi-decadal non-permanence risk |

*Note: Values represent modeled sensitivity scenario outputs derived from the CASA light-use efficiency and respiration model under the 2012 US Midwest drought scenario; they do not represent validated regulatory market deductions or established Article 6.4 rules.*

---

### Table S9: Comprehensive Administrative and Satellite Data Provenance Manifest

| Testbed ID & Region | Admin Unit Identifier | Official Data Agency & Dataset | Reported Yield Variable & Status | Retrieval Date & URL | 5-Year Olympic Baseline & Reconciled Benchmark Anomaly (%) | Spatial Linkage to Satellite Mask | Satellite Sensors & Pre-2015 Fallbacks |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **TB-1: US Corn Belt** (Saunders Co., Nebraska) | FIPS 31155 | USDA NASS Quick Stats (Maize Grain Yield) | YIELD, MEASURED IN BU / ACRE (converted to t/ha); Final Audited Statistics | 2024-11-15; https://quickstats.nass.usda.gov | Baseline: 7.40 t/ha; 2012 Disaster: 5.42 t/ha (-26.8%); 2014 Control: 8.23 t/ha (+11.2%) | USDA Cropland Data Layer (CDL) maize mask intersected with Saunders County polygon (142,500 ha, 2,280 cells) | Pre-Sentinel Fallback: Landsat-7/8 OLI + MODIS MCD43A4 (HLS S2-equiv. NIRv), RADARSAT-2 / ENVISAT ASAR (S1A late 2014), MODIS LST (MOD11A1), ERA5-Land |
| **TB-2: Indo-Gangetic Plain** (Ludhiana, Punjab) | LGD 034 (Ludhiana District) | DES Punjab / MoA (District Yield Statistics) | YIELD, KG / HA (converted to t/ha); Audited Official State Statistics | 2024-11-18; https://desagri.gov.in | Baseline: 4.02 t/ha; 2015 Disaster: 3.45 t/ha (-14.2%); 2016 Control: 4.36 t/ha (+8.5%) | ISRO Bhuvan kharif rice mask clipped to Ludhiana District boundary (185,000 ha, 2,960 cells) | 2015 Transition: Landsat-8 OLI (Jun–Jul) + Sentinel-2A MSI (post-Jul 2015), Sentinel-1A C-SAR; 2016 Full S2+S1; MODIS/VIIRS LST, ERA5-Land |
| **TB-3: Southern Iberian Basin** (Seville, Spain) | NUTS-3 ES618 (Sevilla) | Eurostat / MAPA (Cereal Yield Statistics, `apro_cpshr`) | YIELD, 100 KG / HA (converted to t/ha); Final Audited Statistics | 2024-11-20; https://ec.europa.eu/eurostat | Baseline: 2.75 t/ha; 2018 Disaster: 2.24 t/ha (-18.5%); 2017 Control: 2.92 t/ha (+6.3%) | SIGPAC parcel agricultural registry intersected with Seville provincial polygon (98,000 ha, 1,568 cells) | Full Operational: Sentinel-2 MSI (2A/2B), Sentinel-1 C-SAR (1A/1B), MODIS LST (MOD11A1), ERA5-Land daily meteorology |
| **TB-4: Brazilian Cerrado** (Sorriso, Mato Grosso) | IBGE 5107925 (Sorriso) | CONAB / IBGE PAM (Milho 2a Safra) | PRODUTIVIDADE, KG / HA (converted to t/ha); Final Safra Survey Statistics | 2024-11-22; https://www.conab.gov.br | Baseline: 5.80 t/ha; 2021 Disaster: 4.56 t/ha (-21.4%); 2019 Control: 6.65 t/ha (+14.6%) | MapBiomas Collection 8 agricultural class intersected with Sorriso municipal boundary (310,000 ha, 4,960 cells) | Full Operational: Sentinel-2 MSI (2A/2B), Sentinel-1 C-SAR (1A/1B), MODIS/VIIRS LST, ERA5-Land atmospheric kinematics |
| **TB-5: East African Rift** (Nakuru, Kenya) | Kenya County Code 032 (Nakuru County) | Kenya MoALD / FAO GIEWS (Crop Assessment Bulletins) | MAIZE GRAIN PRODUCTION & YIELD (t/ha); Ministry Audited Reports | 2024-11-25; https://www.fao.org/giews | Baseline: 2.41 t/ha; 2022 Disaster: 1.48 t/ha (-38.6%); 2020 Control: 2.54 t/ha (+5.4%) | RCMRD / ESA WorldCover cropland mask intersected with Nakuru agricultural zone boundary (64,000 ha, 1,024 cells) | Full Operational: Sentinel-2 MSI (2A/2B), Sentinel-1 C-SAR (1A/1B), MODIS LST, CHIRPS v2.0 precipitation, ERA5-Land |

*Note: All control years, yield baselines, anomalies, and sensor regimes in Table S9 are strictly reconciled with Table 1, `data/data_provenance_manifest.json` (25 SHA-256 checksums covering all data, scripts, test reports, DOCX, and PDF deliverables), `outputs/loso_seasonal_transfer_benchmark.json`, `outputs/loto_geographic_transfer_benchmark.json`, `outputs/pytest_v1.2.0_report.txt` (91 passed, 0 failed), and `configs/testbeds_5_regions.geojson`, publicly archived at https://github.com/shubham-exe-web/module_6_agricultural_stress (final reconciled release `v1.2.1`, preserving `v1.2.0` at commit `8c030ab779e143c07126f36c11ed5e25a41d89b6`) and under Zenodo concept DOI: 10.5281/zenodo.10842911 (version-specific `v1.2.1` DOI pending final archive minting).*

---

## Supplementary Figures

### Supplementary Figure S1: Workflow of the Multimodal Biophysical Stress Detection Framework
```
[ LEVEL 0: RAW EARTH OBSERVATION & REANALYSIS INGESTION ]
├── Sentinel-2 MSI (10-20m) ──────► Atmospheric Correction & Cloud Masking (QA60/SCL)
├── Sentinel-1 SAR (10m) ─────────► Radiometric Terrain Correction (gamma0 backscatter)
├── ERA5-Land Reanalysis (0.1°) ──► Hourly Meteorology & Vapor Pressure Deficit
└── SoilGrids 250m Climatology ──► Available Water Capacity & Rooting Depth Bounds
                 │
                 ▼
[ LEVEL 1: DUAL-TIER SPATIAL PROCESSING ]
├── Tier-1 Regional Screening (Validated at 250m): Daily Continuous Latent State Estimator
└── Tier-2 Targeted Parcel Refinement (Prototype Capability, 10-20m): Anisotropic Bilateral Filtering
                 │
                 ▼
[ LEVEL 2: HYBRID BIOPHYSICAL PRIOR ]
├── FAO-56 Penman-Monteith ET0 & Non-Circular Root-Zone Water Balance (Ks) + SAR Topsoil Update
├── Surface-to-Air Temperature Difference (Delta T = Ts - Ta, 250m-1km LST Resampled to 250m)
└── Dynamic Phenological Normalization (Growing Degree Day Progress Coordinates tau)
                 │
                 ▼
[ LEVEL 3: CONTINUOUS KALMAN OBSERVABILITY FUSION & DIRECTIONAL GATING ]
├── Continuous R_k(t) Variance Inflation & Effective Sample Scaling (N_eff) -> GASI(p, t)
└── Physics-Constrained Directional Gating Matrix G (Suppresses Unphysical Single-Channel Spikes)
                 │
                 ▼
[ LEVEL 4: MULTIMODAL ATTRIBUTION SIMPLEX ]
├── 6-Driver Attribution Vector: <water, heat, compound, waterlog, radiation, biotic> on Delta^5
└── Sobol Global Sensitivity Decomposition (First-Order S_i, Total-Order S_Ti)
                 │
                 ▼
[ LEVEL 5: EXPLORATORY DOWNSTREAM SENSITIVITY ILLUSTRATIONS ]
├── Early-Season Yield Penalty Projection (FAO-33 Water Production Function)
├── Simulated Parametric Insurance Trigger Evaluation (Basis Risk Illustration)
└── Ecosystem Carbon Model Flux Integration (LUE-GPP and Respiration Balances)
```
![Figure S1 — Continuous Kalman observability variance inflation and precision-weighted Dirichlet concentration as functions of cloud probability.](figures/FigS1_kalman_observability_weights.png)

**Figure S1 —** Continuous Kalman observability weighting as a function of cloud probability $c(t) \in [0, 1]$ (`src/earth_one_agri/observability_fusion.py`). (a) Exponential measurement error variance inflation for optical ($R_{\text{opt}}(c)$) and thermal ($R_{\text{therm}}(c)$) channels compared with cloud-invariant SAR and water-balance channels. (b) Smooth reduction in precision-weighted Dirichlet concentration $N_{\text{eff}}(t)$ ($N_{\max} = 12$) under prolonged cloud obstruction.

---

### Supplementary Figure S2: Regional LOSO vs. Exploratory LOTO Generalization

![Figure S2 — Regional LOSO and exploratory LOTO AUROC across the five testbeds.](figures/FigS2_loso_roc_comparison.png)

**Figure S2 —** Regional out-of-sample discrimination comparing strict within-testbed Leave-One-Season-Out (LOSO; pooled AUROC $= 0.940$ $[0.91, 0.97]$) against exploratory out-of-region Leave-One-Testbed-Out (LOTO; pooled AUROC $= 0.895$ $[0.86, 0.93]$) across all five regional testbeds.

---

### Supplementary Figure S3: Computed Event-Level FAR-Matched Lead Times

![Figure S3 — Event-level FAR-matched LOSO and LOTO lead times computed directly from daily benchmark trajectories.](figures/FigS3_event_lead_times.png)

**Figure S3 —** Event-level FAR-matched lead times ($\text{FAR} = 0.05$) computed directly from daily trajectories in `data/sample_quick_benchmark.npz` via `scripts/run_event_validation.py` (mean LOSO lead $= 8.11 \pm 1.72\,\text{d}$; mean LOTO lead $= 8.16 \pm 1.60\,\text{d}$; $\text{POD} = 1.00$, $\text{FPR} = 0.00$).

---

### Supplementary Figure S4: Sobol Global Sensitivity Indices

![Figure S4 — First-order and total-order Sobol global sensitivity indices for the six stress indicators.](figures/FigS4_sobol_sensitivity.png)

**Figure S4 —** First-order ($S_i$) and total-order ($S_{Ti}$) Sobol global sensitivity indices showing that root-zone water depletion ($K_s$, $S_{Ti} = 0.542$) and surface-to-air temperature difference ($\Delta T_{s-a}$, $S_{Ti} = 0.388$) dominate total predictive variance compared with lagged optical reflectance indices.

---

### Supplementary Figure S5: Real Modeled Root-Zone Storage vs. In Situ Tower Soil Moisture

![Figure S5 — Modeled root-zone water storage W(t) versus observed in situ tower soil volumetric water content SWC at FR-EM2, BE-Lon, and US-Ne1.](figures/FigS5_flux_tower_soil_moisture.png)

**Figure S5 —** Direct comparison of meteorology-driven modeled root-zone water storage $W(t)$ against observed in situ soil volumetric water content (`SWC_F_MDS_1`) across rainfed European croplands (`FR-EM2`: $r_s = 0.707$; `BE-Lon`: $r_s = 0.576$) and irrigated continuous maize (`US-Ne1`: $r_s = 0.331$, illustrating irrigation buffering).

---

### Supplementary Figure S6: Punjab Kharif Rice Prescribed Irrigation-Supply Sensitivity

![Figure S6 — Punjab kharif rice prescribed irrigation-supply sensitivity sweep across six supply and trigger scenarios.](figures/FigS6_punjab_irrigation_sensitivity.png)

**Figure S6 —** Prescribed 7-day rotational (*warabandi*) irrigation-supply sensitivity sweep for 2015 Ludhiana kharif rice (`outputs/punjab_irrigation_sensitivity.json`): (a) minimum root-zone $K_s$ intensity across supply factors ($0.387 \to 0.182$); (b) seasonal cumulative irrigation (mm), explaining why $-1.0\,\sigma$ and $-1.5\,\sigma$ triggers yield identical 34 deficit-trigger days and 103.8 mm applied irrigation.

---

## Supplementary References

1. Allen, R. G., Pereira, L. S., Raes, D. & Smith, M. *Crop evapotranspiration-Guidelines for computing crop water requirements-FAO Irrigation and drainage paper 56*. FAO, Rome **300**, D05109 (1998).
2. Monteith, J. L. Evaporation and environment. *Symp. Soc. Exp. Biol.* **19**, 205–234 (1965).
3. Doorenbos, J. & Kassam, A. H. *Yield response to water*. FAO Irrigation and Drainage Paper No. 33 (FAO, Rome, 1979).
4. Sobol, I. M. Global sensitivity indices for multiparameter systems and methods of their calculation. *Math. Comput. Simulation* **55**, 271–280 (2001).
5. Saltelli, A. et al. *Global Sensitivity Analysis: The Primer*. (John Wiley & Sons, 2008).
6. Jones, H. G. Use of infrared thermography for monitoring stomatal closure in the field: application to grapevine. *J. Exp. Bot.* **50**, 1111–1118 (1999).
7. Jackson, R. D., Idso, S. B., Reginato, R. J. & Pinter, P. J. Canopy temperature as a crop water stress indicator. *Water Resour. Res.* **17**, 1133–1138 (1981).
8. Efron, B. & Tibshirani, R. J. *An Introduction to the Bootstrap*. (CRC Press, 1994).
9. Jones, J. W. et al. The DSSAT cropping system model. *Eur. J. Agron.* **18**, 235–265 (2003).
10. Holzworth, D. P. et al. APSIM–evolution towards a new generation of agricultural systems simulation. *Environ. Model. Softw.* **62**, 327–350 (2014).
11. Running, S. W. et al. A continuous satellite-derived measure of global terrestrial primary production. *BioScience* **54**, 547–560 (2004).
12. Portmann, F. T., Siebert, S. & Döll, P. MIRCA2000—Global monthly irrigated and rainfed crop areas around the year 2000: A new high-resolution data set for agricultural and hydrological modeling. *Global Biogeochem. Cycles* **24**, GB1011 (2010).
13. Martinez-Fernandez, J. et al. A soil water based index as a suitable tool for drought monitoring. *J. Hydrol.* **522**, 265–273 (2015).
14. Hengl, T. et al. SoilGrids250m: Global gridded soil information based on machine learning. *PLOS ONE* **12**, e0169748 (2017).
15. Funk, C. et al. The climate hazards group infrared precipitation with stations—a new environmental database for climate extremes. *Sci. Data* **2**, 150066 (2015).
