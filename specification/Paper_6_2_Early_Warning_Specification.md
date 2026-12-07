# Earth One — Paper 6.2: Global Agricultural Stress Early Warning
## Frozen v1.0 Scientific Specification & Predictive Formulation

---

## 1. Executive Summary & Formal Claim

### 1.1 Formal Claim
> **Earth One achieves an operational agricultural stress early warning capability that forecasts imminent crop physiological failure 7 to 14 days in advance of traditional optical greenness collapse, operating autonomously across global croplands through multi-sensor biophysical precursor detection.**

### 1.2 Core Scientific Principles
1. **Biophysical Phase Lead vs. Optical Lag**:
   Vegetation indices (NDVI, NIRv, EVI) reflect foliar chlorophyll density and canopy structural geometry. In acute stress (flash droughts, atmospheric heat domes), stomatal defense triggers **instantaneous transpirational shutdown**, resulting in:
   - Root-zone hydraulic depletion ($K_s < 0.75$) within 24–48 hours.
   - Canopy thermal decoupling ($\Delta T_{\text{canopy-air}} > +1.5\,\text{K}$) within 1–3 days.
   - C-Band SAR dielectric backscatter collapse ($\gamma^0_{VH} < -1.2\,\text{dB}$) within 3–5 days.
   - **Optical chlorosis lags by 7 to 14 days**, as pigment degradation requires sustained cellular starvation.
2. **Autonomous Finite State Machine**:
   Every agricultural pixel $p$ evolves continuously through four discrete operational states:
   $$\text{Normal} \longrightarrow \text{Precursor} \longrightarrow \text{Emerging Stress} \longrightarrow \text{Severe Stress}$$
   with bidirectional return to $\text{Normal}$ upon environmental relief.
3. **Precursor Risk Aggregation**:
   Combines atmospheric demand surge, soil water depletion, canopy thermal excess, and SAR dielectric drop into a unified precursor intensity score $\Omega_{\text{prec}}(p, t) \in [0.0, 1.0]$.
4. **Empirical Lead Time Metric ($\tau_{\text{lead}}$)**:
   Quantified strictly as:
   $$\tau_{\text{lead}}(p) = t_{\text{optical\_collapse}}(p) - t_{\text{precursor\_alert}}(p)$$

---

## 2. Mathematical Formulation

### 2.1 Leading Indicator Likelihoods

```
Atmospheric Demand (VPD > 2.0 kPa) ─────┐
                                         │
Soil Moisture Depletion (Ks < 0.75) ─────┼──► [Precursor Detector] ──► Precursor Alert (t = 0)
                                         │
Canopy Thermal Heating (ΔT > 1.5 K) ─────┤                              │
                                         │                              ▼ (7 to 14 Day Lead Window)
SAR Dielectric Drop (Δγ° < -1.2 dB) ─────┘                              │
                                                                        ▼
Traditional Optical Chlorosis (NIRv < -0.15) ─────────────────────────► Optical Collapse (t = 10)
```

For pixel $p$ on day $t$:
$$\Omega_{\text{prec}}(p, t) = w_v \cdot f_v(\text{VPD}) + w_k \cdot (1 - K_s) + w_T \cdot f_T(\Delta T) + w_s \cdot f_s(\Delta \gamma^0_{VH})$$

Where:
- $f_v(\text{VPD}) = \text{clip}\left(\frac{\text{VPD} - 1.5}{1.5}, 0, 1\right)$
- $f_T(\Delta T) = \text{clip}\left(\frac{\Delta T_{\text{innov}}}{3.0}, 0, 1\right)$
- $f_s(\Delta \gamma^0_{VH}) = \text{clip}\left(\frac{-\gamma^0_{VH,\text{innov}}}{3.0}, 0, 1\right)$
- Weights: $w_v = 0.25, w_k = 0.35, w_T = 0.25, w_s = 0.15$.

### 2.2 Transition Rules
- $\text{Normal} \to \text{Precursor}$: If $\Omega_{\text{prec}} \ge 0.40$ (or $\ge 2$ leading triggers) while $\text{NIRv}_{\text{innov}} \ge -0.10$ (canopy still green).
- $\text{Precursor} \to \text{Emerging}$: If $P(\text{stress}) \ge 0.40$ or $\text{NIRv}_{\text{innov}} < -0.10$.
- $\text{Emerging} \to \text{Severe}$: If $P(\text{stress}) \ge 0.70$ and duration $D \ge 2$ days.
- Recovery $\to \text{Normal}$: If $P(\text{stress}) < 0.30$ and $\Omega_{\text{prec}} < 0.20$.

---

## 3. Empirical Benchmark Standards
- **Minimum True Positive Warning Rate**: $\ge 80.0\%$
- **Maximum False Alarm Rate**: $\le 15.0\%$
- **Mean Warning Lead Time Target**: $\ge 7.0$ days advance notice.
