# Earth One — Paper 6.4: Agricultural Damage & Recovery Dynamics
## Frozen v1.0 Scientific Specification & Event Trajectory Kinetics

---

## 1. Executive Summary & Formal Claim

### 1.1 Formal Claim
> **Earth One models the complete temporal lifecycle of agricultural stress events, fits post-relief canopy recovery kinetics to estimate the recovery half-life ($t_{1/2}$), and quantifies irreversible yield loss via stage-dependent FAO yield response functions.**

### 1.2 Core Scientific Principles
1. **Event Trajectory Tracking**:
   Rather than treating stress as static daily snapshots, Earth One clusters consecutive days of distress into coherent agricultural events:
   $$\text{Quiescent} \longrightarrow \text{Onset} \longrightarrow \text{Peak Stress} \longrightarrow \text{Relieving} \longrightarrow \text{Recovered} \text{ or } \text{Permanent Loss}$$
2. **Recovery Kinetics Modeling**:
   Following environmental stress abatement ($K_s \to 1.0$), post-stress canopy recovery follows first-order exponential kinetics:
   $$y(t) = y_{\min} + (y_{\text{final}} - y_{\min}) \cdot \big(1 - \exp(-k \cdot t)\big)$$
   where $t$ is days post-relief, $k$ is the recovery rate constant, and recovery half-life is:
   $$t_{1/2} = \frac{\ln(2)}{k}$$
3. **Resilience Regimes**:
   - `RAPID_REBOUND`: $t_{1/2} < 4.0$ days, asymptotic recovery $\ge 90\%$.
   - `DELAYED_RECOVERY`: $4.0 \le t_{1/2} \le 12.0$ days, asymptotic recovery $\ge 75\%$.
   - `CHRONIC_IMPAIRMENT`: $t_{1/2} > 12.0$ days.
   - `PERMANENT_LOSS`: Recovery $< 70\%$ of expectation; structural foliar senescence or mortality.
4. **Phenology-Conditioned Yield Loss (FAO-33/56 $K_y$ Method)**:
   $$1 - \frac{Y}{Y_0} = \sum_{t=1}^T \frac{K_y(\Phi_t)}{\text{Cycle Length}} \cdot (1 - K_{s,t})$$
   where $K_y(\Phi)$ peaks during the critical reproductive/flowering phase ($K_y \approx 1.5 - 1.7$).
