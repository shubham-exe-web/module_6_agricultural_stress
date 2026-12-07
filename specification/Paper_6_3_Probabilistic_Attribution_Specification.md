# Earth One — Paper 6.3: Probabilistic Biophysical Stress Attribution
## Frozen v1.0 Scientific Specification & Mechanism Disentanglement

---

## 1. Executive Summary & Formal Claim

### 1.1 Formal Claim
> **Earth One resolves the biophysical equifinality problem in satellite crop monitoring by decomposing multi-sensor anomalies into an exact posterior probability simplex across five distinct physical drivers: Water Deficit, Heat Stress, Compound Extreme, Waterlogging, and Radiation Deficit.**

### 1.2 Core Scientific Principles
1. **The Equifinality Problem**: A decline in foliar greenness (NIRv) or transpirational flux can be induced by drought, heat dome, soil waterlogging (root hypoxia), or atmospheric solar dimming. Single-index monitoring cannot distinguish these causes.
2. **Multi-Sensor Mechanistic Disentanglement**:
   - **Water Deficit**: Root-zone hydraulic depletion ($K_s < 0.65$), low soil water storage ($W < 0.40 \cdot \text{AWC}$), high VPD, moderate canopy heating.
   - **Heat Stress**: Canopy temperature exceeding physiological threshold ($T_{\max} > T_{\text{crit}}$), severe thermal decoupling ($\Delta T > 2.0\,\text{K}$), while root-zone soil water is still available ($K_s > 0.75$).
   - **Compound Extreme**: Multiplicative physiological damage from simultaneous thermal ($T_{\max} > T_{\text{crit}}$) and hydraulic ($K_s < 0.65$) stress.
   - **Waterlogging / Anoxia**: Saturated soil ($W \ge 0.95 \cdot \text{AWC}$), high antecedent precipitation, cool canopy ($\Delta T \le 0.0\,\text{K}$), optical chlorosis driven by root hypoxia.
   - **Radiation Deficit**: Solar dimming ($R_s < 12\,\text{MJ/m}^2/\text{day}$) with adequate water and moderate temperature.
3. **Simplex Output Constraint**:
   $$\mathbf{P}_{\text{attribution}} = \big[ P_{\text{water}}, P_{\text{heat}}, P_{\text{compound}}, P_{\text{excess\_water}}, P_{\text{radiation}}, P_{\text{biotic}} \big], \quad \sum_{k=1}^6 P_k = 1.0$$
   (conditioned on $P(\text{stress}) \ge 0.25$; otherwise $\mathbf{P} = \mathbf{0}$ and driver is `NONE`).

---

## 2. Crop-Specific Critical Thresholds

| Crop Species | Scientific Name | Critical Temperature $T_{\text{crit}}$ (°C) | Flowering Sensitivity $K_y$ | Primary Failure Mode |
|---|---|---|---|---|
| **Maize** | *Zea mays* | $35.0^\circ\text{C}$ | $1.50$ | Pollen sterility, silk desiccation |
| **Rice** | *Oryza sativa* | $38.0^\circ\text{C}$ | $1.70$ | Spikelet sterility, chalkiness |
| **Wheat** | *Triticum aestivum* | $32.0^\circ\text{C}$ | $1.40$ | Grain weight shrinkage, early senesc. |
| **Soybean** | *Glycine max* | $36.0^\circ\text{C}$ | $1.20$ | Flower & pod abortion |

---

## 3. Subsystem Factor Decomposition
Decomposes total gated stress anomaly into four orthogonal biophysical fractions:
$$\text{Deficit}_{\text{total}} = z_{\text{soil\_water}} + z_{\text{thermal}} + \frac{z_{\text{nirv}} + z_{\text{ndre}} + z_{\text{ndwi}}}{3} + z_{\text{sar\_vh}}$$
Enables human decision-makers to audit the sensor contributions behind every attribution verdict.
