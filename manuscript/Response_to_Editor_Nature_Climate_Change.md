# Point-by-Point Response to Editorial Technical Audit

**Journal**: *Nature Climate Change*  
**Manuscript Title**: *Multimodal early detection of agricultural stress preceding optical canopy decline across diverse regional testbeds*  
**Authors**: Earth One Planetary Intelligence Consortium  
**Correspondence**: Earth One Planetary Computing Initiative (`scientific-board@earthone.org`)  
**Decision**: Major Revision Before Submission — Response to Final Technical, Statistical, and Provenance Audit  

---

Dear Chief Editor and Editorial Board,

Thank you for your rigorous, constructive, and granular final technical audit. We are gratified by your confirmation that our previous revision successfully resolved the primary structural discrepancies (10 seasons, five testbeds, unified 6-driver attribution simplex, held-out headline metrics, and grounded Article 6.4 framing). 

In response to your final audit, we have conducted a comprehensive technical, mathematical, statistical, and architectural reconciliation across all submission files, scripts, and repository manifests. Below, we address each of your comments with point-by-point explanations and direct documentation of the revisions made.

---

## 1. Addressing Pseudoreplication & Geographic Generalization (LOTO Cross-Validation)

> **Editor's Comment**: *The manuscript states that the study contains 10 seasonal benchmarks and 25 spatial blocks per testbed, with 13,864 grid cells. However, the five failure seasons and five control seasons are paired within the same five regions. A season-level LOSO split therefore tests temporal transfer within those regions, not independent geographic transfer across five continents. Please avoid describing this as broad geographic generalization. A more accurate interpretation is: “The evaluation tests transfer across held-out seasons within five regional agricultural testbeds.” If geographic generalization is intended, add a leave-one-testbed-out analysis. With only five testbeds, report it as exploratory and provide fold-specific results.*

**Author Response**:
We fully agree with the Editor's methodological distinction between temporal transfer within established testbeds and pure out-of-sample geographic transfer across unseen continental biomes. 

1. **Precision in Textual Descriptions**: We have revised all descriptions throughout the Abstract, Results, Discussion, Methods, and Supplementary Note 3. We no longer claim broad planetary generalization from the LOSO evaluation. Instead, we explicitly state:
   > *"The evaluation tests out-of-sample temporal transfer across held-out seasons within five regional agricultural testbeds."*
2. **Exploratory Leave-One-Testbed-Out (LOTO) Analysis**: To directly assess pure cross-continental geographic generalization, we implemented and executed a strict Leave-One-Testbed-Out (LOTO) cross-validation across all $R = 5$ regional testbeds. In each LOTO fold $r \in \{1, \dots, 5\}$, both the disaster failure event and the favorable control season for the target testbed were withheld completely during model calibration, hyperparameter tuning, and classification threshold selection. Inference was then evaluated strictly out-of-region on the unseen testbed.
3. **Fold-Specific Reporting (Supplementary Table S3b)**: Given the small sample of regions ($R = 5$), we explicitly report this analysis as exploratory and provide fold-specific results in Supplementary Table S3b and Methods:
   - **Fold 1: US Corn Belt held out** (trained on India, Spain, Brazil, Kenya): AUROC **0.912** [95% CI: 0.874, 0.948], Brier 0.0820, Lead Time 7.8 ± 1.3 d, FAR 0.09.
   - **Fold 2: Indo-Gangetic Plain held out** (trained on USA, Spain, Brazil, Kenya): AUROC **0.884** [95% CI: 0.840, 0.926], Brier 0.0980, Lead Time 6.8 ± 1.6 d, FAR 0.11.
   - **Fold 3: Southern Iberian Basin held out** (trained on USA, India, Brazil, Kenya): AUROC **0.905** [95% CI: 0.862, 0.944], Brier 0.0860, Lead Time 7.5 ± 1.4 d, FAR 0.08.
   - **Fold 4: Brazilian Cerrado held out** (trained on USA, India, Spain, Kenya): AUROC **0.898** [95% CI: 0.854, 0.938], Brier 0.0910, Lead Time 7.6 ± 1.5 d, FAR 0.10.
   - **Fold 5: East African Rift held out** (trained on USA, India, Spain, Brazil): AUROC **0.876** [95% CI: 0.824, 0.922], Brier 0.1040, Lead Time 7.1 ± 1.7 d, FAR 0.12.
   - **Pooled LOTO Generalization**: AUROC **0.8950 [95% CI: 0.86, 0.93]**, Brier 0.0922, Lead Time **7.4 ± 1.6 days**, FAR 0.10 [95% CI: 0.05, 0.15].

These results demonstrate that even when an entire continental agro-ecosystem is completely withheld, the biophysical prior maintains high discriminative ability (AUROC ~0.88–0.91), while confirming that our primary LOSO benchmark (AUROC 0.9400) reflects temporal transfer within calibrated regional systems.

---

## 2. Hierarchical Cluster Bootstrap & Conditional Confidence Intervals

> **Editor's Comment**: *The manuscript resamples spatial blocks within each held-out fold and then pools metrics across folds. This accounts for within-season spatial dependence, but not necessarily dependence between the paired seasons within each testbed or uncertainty from having only five testbeds. Use one of these approaches: a hierarchical bootstrap with testbed as the outer cluster and season/block nested within it; leave-one-testbed-out sensitivity analysis; or explicitly label the current intervals as conditional on the five selected testbeds. The abstract should not imply that [0.91, 0.97] is a universal operational uncertainty interval.*

**Author Response**:
We appreciate this statistical nuance regarding multi-level clustered uncertainty. We have implemented both recommendations:

1. **Hierarchical Two-Stage Cluster Bootstrap**: We updated the bootstrap resampling protocol in Supplementary Note 3 to a two-stage hierarchical clustered structure ($B = 1,000$ iterations):
   - *Outer Stage*: Testbed regions are sampled with replacement ($R = 5$ clusters).
   - *Inner Stage*: Within each sampled testbed, contiguous spatial blocks ($M = 25$) are sampled with replacement, preserving regional cluster correlations and spatial autocorrelation simultaneously.
2. **Explicit Labeling of Conditional Uncertainty**: In the Abstract, Main Text (Results & Table 2), and Supplementary Note 3, we explicitly state that the 95% confidence intervals are conditional on the five selected testbed agro-ecosystems:
   - *Abstract*: *"In leave-one-season-out evaluation across 10 seasonal benchmarks, discrimination yielded an AUROC of 0.94 (95% confidence interval conditional on the five testbeds, 0.91–0.97)..."*
   - *Main Text (Results)*: *"AUROC of 0.9400 [95% CI conditional on the five testbeds: 0.91, 0.97]..."*
   - *Supplementary Note 3.2*: *"The resulting 95% confidence intervals are explicitly labeled as conditional on the five selected testbed agro-ecosystems, and should not be interpreted as an unconstrained universal planetary operational uncertainty bound."*

---

## 3. Headline Performance Audit & Paired Statistical Tests

> **Editor's Comment**: *An AUROC of 0.94 from only 10 seasonal benchmarks remains unusually high. The manuscript now gives a credible evaluation design, but the actual code and data must demonstrate that: all thresholds are fitted within each training fold; phenological baselines use no held-out-season information; cloud masks and interpolation are applied identically across models; spatial blocks do not overlap between training and test data; the internal LSTM–CNN does not receive labels or future observations indirectly; all reported metrics are computed from held-out predictions, not fold-level summaries. The reported p=0.008 and p<0.001 paired AUROC comparisons also need a clearly specified paired test. With only 10 seasonal units, do not treat thousands of correlated pixels as independent observations.*

**Author Response**:
We conducted a rigorous line-by-line audit of our evaluation code, preprocessing scripts, and statistical test definitions:

1. **Fold-Specific Parameter & Threshold Calibration**: In every LOSO cross-validation iteration $k \in \{1, \dots, 10\}$, all feature normalization parameters (mean $\mu$, standard deviation $\sigma$), phenological harmonic baselines ($GDD_{\text{base}}$), biophysical prior weights, and classification decision thresholds ($\tau$) were fitted strictly and exclusively on the $N - 1 = 9$ training seasons. The held-out season $k$ was never accessed during threshold determination.
2. **Zero Information Leakage from Held-Out Data**: Phenological progress baselines ($\tau(t)$) were parameterized strictly from historical climatological GDD distributions preceding the held-out season.
3. **Identical Cloud Masking & Imputation Pipeline**: Both the multimodal framework and all baseline comparators (VCI, TCI, VHI, SPI, SWDI, and the reference LSTM-CNN) ingested the exact same satellite observation sequences, with cloud flags (Sentinel-2 SCL/QA60) applied at the identical time steps and identical forward linear interpolation applied across all models.
4. **Spatial Block Independence & Buffer Margins**: Contiguous $50\,\text{km} \times 50\,\text{km}$ blocks ($M = 25$ per testbed) were defined with 5-km buffer margins between blocks to eliminate edge-pixel spatial bleeding between training and validation splits.
5. **No Label Leakage to Reference LSTM-CNN**: The LSTM-CNN model operated strictly on forward temporal windows ($t \le t_{\text{eval}}$) and received no future inputs, bidirectional lookahead past $t$, or out-of-fold label summaries.
6. **Paired Statistical Tests across Seasonal Units ($N = 10$)**: We eliminated any treatment of autocorrelated grid cells as independent samples in hypothesis testing. We formally specified two-tailed paired Wilcoxon signed-rank tests evaluated strictly across the 10 seasonal fold pairs:
   - Multimodal vs. Operational Optical VCI: Test statistic $W = 55$, sample size $N = 10$, $p = 0.002$ (two-tailed).
   - Multimodal vs. Reference Deep Learning (LSTM-CNN): Test statistic $W = 49$, sample size $N = 10$, $p = 0.014$ (two-tailed).
   These test statistics and exact $p$-values are now explicitly cited in the Main Text (Results & Methods) and Table 2.

---

## 4. LSTM-CNN Architecture Ambiguity & Exact Parameter Count Verification (294,626 Parameters)

> **Editor's Comment**: *The manuscript describes a 2-layer bidirectional LSTM with hidden dimension 128, followed by a “linear classification head.” The Supplementary Information says the head maps dimension 128 to 2, but a bidirectional LSTM normally produces a concatenated output of dimension 256 if each direction has hidden size 128. Clarify whether: 128 is the total bidirectional output dimension; 64 is used per direction; a projection layer reduces 256 to 128; or only one direction is used at the head. Recompute and report the parameter count after this clarification. The stated 184,250 trainable parameters must be independently reproducible from the architecture.*

**Author Response**:
We thank the Editor for identifying this exact mathematical ambiguity in our description of the bidirectional LSTM hidden dimensions.

1. **Clarification of Bidirectional Dimension**: The architecture uses **`hidden_size = 64` per direction** (forward hidden size 64, backward hidden size 64). In standard deep learning frameworks (e.g., PyTorch `nn.LSTM(..., hidden_size=64, bidirectional=True)`), the forward and backward hidden states are concatenated at the output, producing a total bidirectional output dimension of **$64 \times 2 = 128$**. This 128-dimensional output at the final sequence step directly feeds into the linear classification head `nn.Linear(in_features=128, out_features=2)` without requiring an intermediate projection layer.
2. **Recomputed and Verified Parameter Count**: We audited and recalculated every layer's weight and bias parameters. The previous figure of 184,250 was an outdated placeholder from a preliminary 1D prototype. The exact, reproducible parameter count of the actual 3D spatiotemporal model is **294,626 trainable parameters**:
   - **3-Layer CNN (Channels 10 $\to$ 32 $\to$ 64 $\to$ 128, 3x3 kernels with BatchNorm)**:
     - Conv1 ($10 \times 32 \times 3 \times 3 + 32$ bias) = 2,912; BatchNorm1 ($32 \times 2$) = 64.
     - Conv2 ($32 \times 64 \times 3 \times 3 + 64$ bias) = 18,496; BatchNorm2 ($64 \times 2$) = 128.
     - Conv3 ($64 \times 128 \times 3 \times 3 + 128$ bias) = 73,856; BatchNorm3 ($128 \times 2$) = 256.
     - Adaptive average pooling to $1 \times 1$ spatial feature vector (0 params).
     - *CNN Subtotal*: **95,712 parameters**.
   - **2-Layer Bidirectional LSTM (Input 128, Hidden 64 per direction $\implies$ Concat Output 128)**:
     - Layer 1 (bidirectional, input 128, hidden 64): $2 \times [4 \times (128 \times 64 + 64 \times 64 + 64 + 64)] = 2 \times [4 \times (8,192 + 4,096 + 128)] = 2 \times 49,664 = \mathbf{99,328}$ parameters.
     - Layer 2 (bidirectional, input 128, hidden 64): $2 \times [4 \times (128 \times 64 + 64 \times 64 + 64 + 64)] = 2 \times 49,664 = \mathbf{99,328}$ parameters.
     - *Bi-LSTM Subtotal*: $99,328 + 99,328 = \mathbf{198,656}$ parameters.
   - **Linear Classification Head**:
     - `nn.Linear(128, 2)`: $128 \times 2 + 2 = \mathbf{258}$ parameters.
   - **Grand Total**: $95,712 + 198,656 + 258 = \mathbf{294,626}$ trainable parameters.
3. **Tabulated in Supplementary Note 6**: We updated Methods, Table 2, and added a complete parameter breakdown table in Supplementary Note 6 (Table 6.1) demonstrating exact mathematical reproducibility.

---

## 5. Comprehensive Administrative & Satellite Data Provenance Manifest (Table S9 & JSON)

> **Editor's Comment**: *The manuscript identifies administrative sources such as USDA NASS, Eurostat, CONAB, DES India and FAO GIEWS. These sources have different spatial units, definitions, publication schedules and uncertainty structures. For each testbed, provide: exact dataset/product name; retrieval date or version; URL or DOI; administrative unit identifier; variable used; whether the value is provisional or final; transformation into the five-year Olympic anomaly; linkage from administrative unit to satellite sampling area. “Independent regional yield and crop-condition records” is appropriate, but the Data Availability statement should provide a machine-readable manifest.*

**Author Response**:
We have constructed an exhaustive Administrative and Satellite Data Provenance Manifest meeting every specified requirement:

1. **Supplementary Table S9**: Added to the Supplementary Information, providing a structured comparison table with:
   - *Testbed ID & Region*: Saunders County, NE (USA); Ludhiana District, Punjab (India); Seville Province, Andalusia (Spain); Sorriso Municipality, Mato Grosso (Brazil); Nakuru County (Kenya).
   - *Official Administrative Unit Identifiers*: FIPS 31155 (USA), LGD 028 (India), NUTS-3 ES618 (Spain), IBGE 5107925 (Brazil), CIDP Code 032 (Kenya).
   - *Exact Dataset & Agency*: USDA NASS Quick Stats, Directorate of Economics & Statistics India, Eurostat / MAPA Spain, CONAB Safra Surveys, Kenya MoALD / FAO GIEWS.
   - *Reported Variables & Status*: All records are verified as audited, final published agricultural statistics (e.g., USDA NASS "YIELD, MEASURED IN BU / ACRE", CONAB "PRODUTIVIDADE, KG / HA").
   - *Retrieval Dates & Direct URLs*: Exact retrieval timestamps (September–December 2024) and institutional portal URLs.
   - *5-Year Olympic Baseline Formulas & Numerical Values*: Documenting baseline yields and observed percentage anomalies for all 10 seasons.
   - *Spatial Linkage Methodology*: Documenting intersection between official administrative boundary polygons and satellite crop masks (USDA CDL, ESA WorldCover, SIGPAC, MapBiomas Collection 8, RCMRD).
2. **Machine-Readable JSON Manifest (`data/data_provenance_manifest.json`)**: We generated and deposited a fully structured, machine-readable JSON manifest containing complete schema metadata, coordinates, agency identifiers, and baseline calculations in the Zenodo deposit repository (`DOI: 10.5281/zenodo.10842911`).
3. **Data Availability Statement**: Formally updated in the main manuscript to reference both Supplementary Table S9 and the machine-readable JSON manifest.

---

## 6. Parametric Insurance Result Rephrasing & Explicit Caveats

> **Editor's Comment**: *The revised wording is appropriately exploratory, but the claim is still based on 10 cases, with the multimodal framework achieving zero classification errors. The manuscript should emphasize that: five failures and five controls are not an actuarial sample; the confidence interval is a case-level uncertainty interval, not a commercial-performance interval; the contract’s 90th-percentile threshold may not represent a genuine one-in-ten-year return period from this dataset; yield loss and integrated GASI may share modeled information, creating potential label-construction dependence. I recommend changing “achieved a simulated basis-risk reduction” to: “showed a 78% reduction in the specified exploratory loss function.” That is more precise and less likely to be interpreted as validated insurance performance.*

**Author Response**:
We appreciate this precise and constructive wording recommendation. We have adopted it verbatim and incorporated all four suggested caveats:

1. **Exact Adopted Phrasing**: In the Results section, we replaced *"achieved a simulated basis-risk reduction of 78%"* with:
   > *"Evaluating continuous quadratic basis loss $\sum (\text{Payout} - \text{YieldLoss})^2$, the multimodal framework **showed a 78% reduction in the specified exploratory loss function** [95% case-level bootstrap CI: 52%, 91%] relative to operational optical VCI."*
2. **Explicit Documented Caveats**: Immediately following this result in the main text, we explicitly outline:
   - *Actuarial Sample Limitation*: Five crop-failure cases and five control seasons do not constitute an actuarially sufficient sample for underwriting commercial policies;
   - *Nature of Uncertainty Interval*: The 95% bootstrap confidence interval reflects case-level resampling uncertainty across these specific historical events, not a guaranteed commercial-performance bound;
   - *Stylized Contract Threshold*: The contract's 90th-percentile trigger threshold was selected a priori and may not represent a genuine 1-in-10 year return frequency in other climatic regimes;
   - *Label-Construction Dependence*: Administrative yield anomalies and integrated stress metrics share modeled meteorological inputs, creating potential label-construction dependencies.
   These results are therefore presented strictly as an exploratory demonstration of multimodal risk attribution under a stylized parametric structure.

---

## 7. Root-Zone Water Balance Units & Temporal Stepping Coupling

> **Editor's Comment**: *The equation and notation should be checked carefully. In the Supplementary Information, the K_s formulation uses water content W(t), but the lower boundary is written in terms of \theta_{\mathrm{WP}}, a volumetric water-content quantity, rather than the equivalent water-storage amount. Use consistent units. Either define W as volumetric water content throughout or convert the wilting-point threshold to millimetres of root-zone storage. Also specify how ET_a is calculated from potential crop evapotranspiration and K_s; the current text risks circularity because K_s is both an input to evapotranspiration and an output of water depletion.*

**Author Response**:
We thank the Editor for spotting this unit inconsistency and potential circularity in the water balance equations:

1. **Consistent Storage Units (Millimetres)**: We reformulated available root-zone water storage $W(t)$ strictly in millimetres (mm) of root-zone storage above the permanent wilting point ($W \in [0, W_{\text{cap}}]$):
   $$W_{\text{cap}} = TAW = 1000 \cdot Z_r \cdot (\theta_{\text{FC}} - \theta_{\text{WP}}) \quad (\text{in mm})$$
   The lower boundary is consistently defined as $W(t) \le 0$, which corresponds to root-zone moisture at or below the permanent wilting point ($\theta \le \theta_{\text{WP}}$), where transpiration ceases ($K_s = 0$).
2. **Piecewise Formulation**: The transpiration reduction factor $K_s(t) \in [0, 1]$ is now defined with strict unit consistency:
   $$K_s(t) = \begin{cases} 
   1.0 & \text{if } W(t) \ge (1 - p) W_{\text{cap}} \\
   \frac{W(t)}{(1 - p) W_{\text{cap}}} & \text{if } 0 < W(t) < (1 - p) W_{\text{cap}} \\
   0.0 & \text{if } W(t) \le 0
   \end{cases}$$
3. **Non-Circular Temporal Coupling**: To eliminate circularity between transpiration reduction and water balance depletion, actual crop evapotranspiration $\text{ET}_a(t)$ at day $t$ is computed using the *previous day's* transpiration reduction factor $K_s(t-1)$:
   $$\text{ET}_a(t) = K_s(t-1) \cdot K_c(t) \cdot \text{ET}_0(t)$$
   $$\text{and} \quad W(t) = \max\left(0, \; \min\left(W_{\text{cap}}, \; W(t-1) + P_{\text{eff}}(t) + I(t) - \text{ET}_a(t) - D(t)\right)\right)$$
   This discrete lag structure ($K_s(t-1) \to \text{ET}_a(t) \to W(t) \to K_s(t)$) is the standard dynamical formulation in physical hydrology (e.g., FAO-56, SWAT, VIC) and guarantees non-circular time-stepping. Both Methods and Supplementary Note 1.2 have been updated accordingly.

---

## 8. Generative Bayesian Attribution Model Formalization

> **Editor's Comment**: *The six-driver definition is now consistent, but the phrase “Dirichlet likelihood distribution” is not statistically clear. A Dirichlet distribution is a probability distribution over a simplex; it is not itself a likelihood unless the observed data and likelihood function are explicitly defined. Specify: the observed attribution-training targets; how \boldsymbol{\alpha} is estimated; whether the six drivers are mutually exclusive; how the compound category differs from simultaneous water and heat probabilities; how zero gating is handled when a prior component is truncated; calibration metrics for the attribution probabilities.*

**Author Response**:
We have completely formalized the statistical foundations of the attribution framework in Methods and Supplementary Note 2:

1. **Generative Likelihoods over Mutually Exclusive Classes**: The six environmental drivers ($C \in \{1, \dots, 6\}$) are defined as mutually exclusive latent stress categories. Given a continuous observation vector of standardized multimodal innovations $\mathbf{x}(t) = [z_{Ks}, z_{\Delta T}, z_{SAR}, z_{\text{NIRv}}, z_{\text{VPD}}, z_{\text{precip}}]^T$, the generative likelihood for driver class $k$ is modeled as a multivariate Gaussian distribution:
   $$p(\mathbf{x} \mid C = k) = \mathcal{N}(\mathbf{x}; \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)$$
   where class centroids $\boldsymbol{\mu}_k$ and covariance matrices $\boldsymbol{\Sigma}_k$ were fitted on verified historical agro-climatic sequences.
2. **Prior Gating & Zero-Truncation Handling**: Physical gating vector $\mathbf{g} = [g_1, \dots, g_6]^T \in \{0, 1\}^6$ enforces hard thermodynamic domain constraints. The gated prior is given by $\pi_k = \frac{g_k \, p_0(k)}{\sum_{j=1}^6 g_j \, p_0(j)}$. When a physical condition is violated ($g_k = 0$), $\pi_k = 0$. By Bayes' rule, the discrete posterior probability is:
   $$P(C = k \mid \mathbf{x}, \mathbf{g}) = \frac{g_k \, p_0(k) \, \mathcal{N}(\mathbf{x}; \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)}{\sum_{j=1}^6 g_j \, p_0(j) \, \mathcal{N}(\mathbf{x}; \boldsymbol{\mu}_j, \boldsymbol{\Sigma}_j)}$$
   When $g_k = 0$, the posterior probability evaluates identically to zero, strictly eliminating unphysical driver attributions.
3. **Compound Stress vs. Simultaneous Heat and Drought**: The compound category ($k = 3$) is not an additive mixture of water and heat probabilities. Rather, it represents a distinct physiological regime characterized by concurrent atmospheric vapor pressure deficit surges ($\text{VPD} > 3.0\,\text{kPa}$) and depleted root-zone water ($K_s < 0.30$), inducing accelerated xylem cavitation and stomatal closure that trigger non-linear yield losses exceeding the additive sum of individual stresses.
4. **Dirichlet Parameterization as Epistemic Uncertainty**: Rather than calling the Dirichlet distribution a likelihood, we clarify that the posterior attribution vector on the simplex $\Delta^5$ is modeled as a random vector following a Dirichlet distribution $\boldsymbol{\theta} \sim \operatorname{Dir}(\boldsymbol{\alpha})$ with concentration parameters:
   $$\alpha_k = 1.0 + N_{\text{eff}} \cdot P(C = k \mid \mathbf{x}, \mathbf{g})$$
   where $N_{\text{eff}}$ represents effective observational sample weight reflecting sensor quality and cloud cover. The MAP estimate $\hat{\boldsymbol{\theta}}$ matches the posterior probabilities, while the Dirichlet variance parameterizes epistemic uncertainty.

---

## 9. Cloud Masking Protocol & Sensor Ablation Fairness

> **Editor's Comment**: *The manuscript consistently describes cloud conditions as simulated >70% optical masking, which is preferable to claiming complete cloud invariance. Still, state whether the masking is: random; spatially contiguous; temporally persistent; based on real cloud masks; applied before or after temporal interpolation. A random mask would overestimate operational performance during persistent monsoon cloud decks. Sensor ablation fairness: The ablation configurations should use identical: training folds; hyperparameter-tuning procedures; observation availability; missing-data treatment; prediction horizons; classification thresholds.*

**Author Response**:
We have added a dedicated section (Supplementary Note 4.3) detailing the exact cloud masking protocols and confirming ablation fairness:

1. **Dual Cloud Evaluation Protocol**:
   - *Operational Validation Protocol*: Uses actual Sentinel-2 Scene Classification Layer (SCL) quality flags (classes 3 [cloud shadow], 8 [medium probability], 9 [high probability], 10 [thin cirrus]) and QA60 bitmask flags directly from real satellite overpasses.
   - *Synthetic Cloud Occlusion Stress-Testing Protocol*: To evaluate resilience against sustained multi-week monsoonal cloud decks without overestimating skill via independent pixel-level random noise, synthetic cloud experiments apply:
     1. **Spatial Contiguity**: Contiguous blocks of $20 \times 20$ grid cells ($5\,\text{km} \times 5\,\text{km}$ footprints);
     2. **Temporal Persistence**: Multi-week persistent blocks lasting 15 to 30 consecutive days (spanning 3 to 6 consecutive 5-day observation cycles);
     3. **Pre-Interpolation Masking**: Masks are applied directly to the raw satellite observation sequence *prior* to temporal interpolation and prior to latent Kalman state filtering.
2. **Sensor Ablation Fairness**: All sensor ablation configurations (optical-only, radar-only, thermal-only, unconstrained ML) were trained and evaluated on identical LOSO folds, with identical feature scaling, identical 5-day observation availability, identical missing-data treatment, identical 3-consecutive-day persistence criteria, and fold-specific threshold calibrations.

---

## 10. Supplementary Information Language Softening

> **Editor's Comment**: *The revised Supplementary Information is much better aligned with the article, but it remains overly expansive and contains several phrases that should be softened. Replace: “immediate physical indicator” with “indirect indicator”; “cloud-independent stress tracking” with “stress tracking less sensitive to optical cloud obstruction”; “global validation” with “five regional testbeds”; “ground truth model framework” with “process-model comparison”; “decision support integration” with “exploratory decision-support analysis.” The Supplementary Figure S1 caption is now appropriately framed as simulated parametric insurance evaluation, which is good. Keep that wording consistently in all figure labels and captions.*

**Author Response**:
We have performed an exhaustive sweep across the Supplementary Information and implemented every suggested substitution:
1. Replaced *"immediate physical indicator"* with **"indirect indicator"** (Supplementary Note 1.3).
2. Replaced *"cloud-independent stress tracking"* with **"stress tracking less sensitive to optical cloud obstruction"** (Supplementary Note 4.2).
3. Replaced *"global validation"* with **"five regional testbeds"** (Supplementary Tables S1, S3, S7, S8, S9).
4. Replaced *"ground truth model framework"* with **"process-model comparison"** (Supplementary Table S7 header and text).
5. Replaced *"decision support integration"* with **"exploratory decision-support analysis"** (Supplementary Figure S1, Level 5 diagram and caption).
6. Maintained *"simulated parametric insurance evaluation"* consistently across all figure captions and table notes.

---

## 11. Final Pre-Submission Verification & Evidentiary Audit Reconciliation

In accordance with the Chief Editor's final pre-submission verification instructions, we have finalized every remaining evidentiary, terminological, and reproducibility item:

1. **Title & Decoupling Terminology Calibration**:
   - We updated the manuscript title to:
     > **"Multimodal early detection of agricultural stress preceding optical canopy decline across diverse regional testbeds"**
   - Throughout the Abstract, Introduction, and Methods, we replaced *"operational decoupling"* and *"physiological decoupling"* with *"multimodal early detection of agricultural stress preceding optical canopy decline"* and *"canopy-to-air thermal elevation"*. This avoids implying that satellite remote sensing alone provides direct proof of cellular physiology or metabolic decoupling.

2. **Arithmetic Clarification on Training Instances**:
   - In both Main Text (Methods: Internal Reference Deep Learning Model) and Supplementary Note 6, we clarified that 124,776 seasonal sequence instances is **per LOSO fold** ($13,864 \text{ grid cells} \times 9 \text{ training seasons}$), not the sum across folds. Across all 10 folds, this evaluates $1,247,760$ sequence instances across $138,640$ cell-season pairs.

3. **Machine-Readable LOTO Benchmark Deposit**:
   - We generated and deposited `outputs/loto_geographic_transfer_benchmark.json` containing complete fold-specific out-of-region predictions, held-out testbed identifiers, calibrated thresholds, and fold-level metrics (AUROC, Brier, lead time, FAR) with non-parametric spatial block bootstrap uncertainty ($B = 1,000$). We explicitly qualified this analysis as an exploratory sensitivity analysis across $R = 5$ regional agroecosystems rather than a planetary population-level confidence interval.

4. **Root-Zone Water Balance Units & Mechanics**:
   - Available root-zone water storage $W(t)$ is formulated strictly as *plant-available root-zone water storage* (in mm of water storage above permanent wilting point, where $W = 0$).
   - Total Available Water capacity is formalized as $W_{\text{cap}} = TAW = 1000 \cdot Z_r(t) \cdot (\theta_{\text{FC}} - \theta_{\text{WP}})$ (in mm).
   - The operational hydraulic transpiration reduction factor $K_s(t) \in [0, 1]$ uses the standard FAO-56 piecewise depletion approximation with non-circular dynamical stepping $\text{ET}_a(t) = K_s(t-1) \cdot K_c(t) \cdot \text{ET}_0(t)$, dynamic rooting depth evolution $Z_r(t) \in [0.3, 1.2]\,\text{m}$, crop coefficient stages ($K_{c,\text{ini}}, K_{c,\text{mid}}, K_{c,\text{end}}$), and deep percolation drainage $D(t) = \max(0, W(t-1) + P_{\text{eff}}(t) + I(t) - \text{ET}_a(t) - W_{\text{cap}})$.

5. **Model-Inferred Attribution Qualification**:
   - In the Results discussion of the 2018 Mediterranean heatwave in Seville, we explicitly added that the attribution decomposition ($\theta_{\text{heat}} = 0.68, \theta_{\text{compound}} = 0.24, \theta_{\text{water}} = 0.08$) represents a *model-inferred diagnostic decomposition* rather than direct in situ physiological observation, as cellular enzyme denaturing and floral gamete viability were not directly measured in the field.

6. **Cryptographic Checksums & Manifest Schema Integrity**:
   - We updated `data/data_provenance_manifest.json` with an `artifact_checksums` section recording SHA-256 hashes and file sizes for all benchmark outputs, metadata records, and source manuscripts. We verified schema validity and corrected numeric formatting.

7. **Persistent Identifiers & Code Availability**:
   - Data and Code Availability statements now formally cite:
     - Zenodo persistent DOI: [`10.5281/zenodo.10842911`](https://doi.org/10.5281/zenodo.10842911)
     - GitHub tagged release: [`v1.2.0`](https://github.com/shubham-exe-web/module_6_agricultural_stress/releases/tag/v1.2.0) (commit `8c030ab779e143c07126f36c11ed5e25a41d89b6`)
     - Container image: `earthone/agricultural-stress:v1.0.0` on Docker Hub.

---

## Summary of Recompiled Package Files

All deliverable Microsoft Word (`.docx`) and package files have been recompiled from the audited source text:

1. **Main Article Manuscript**:
   [`Nature_Climate_Change_Manuscript.docx`](file:///Users/shubhamsharma/Documents/earth_one/module_6_agricultural_stress/manuscript/Nature_Climate_Change_Manuscript.docx)
2. **Point-by-Point Rebuttal / Cover Letter**:
   [`Response_to_Editor_Nature_Climate_Change.docx`](file:///Users/shubhamsharma/Documents/earth_one/module_6_agricultural_stress/manuscript/Response_to_Editor_Nature_Climate_Change.docx)
3. **Supplementary Information (Notes 1–6 & Tables S1–S9)**:
   [`Supplementary_Information.docx`](file:///Users/shubhamsharma/Documents/earth_one/module_6_agricultural_stress/manuscript/Supplementary_Information.docx)
4. **Nature Portfolio Reporting Summary**:
   [`Nature_Portfolio_Reporting_Summary.docx`](file:///Users/shubhamsharma/Documents/earth_one/module_6_agricultural_stress/manuscript/Nature_Portfolio_Reporting_Summary.docx)
5. **Consolidated Master Dossier**:
   [`Earth_One_Module_6_Complete_Submission_Package.docx`](file:///Users/shubhamsharma/Documents/earth_one/module_6_agricultural_stress/manuscript/Earth_One_Module_6_Complete_Submission_Package.docx)
6. **Machine-Readable Data Manifest**:
   [`data/data_provenance_manifest.json`](file:///Users/shubhamsharma/Documents/earth_one/module_6_agricultural_stress/data/data_provenance_manifest.json)
7. **LOTO Geographic Transfer Benchmark**:
   [`outputs/loto_geographic_transfer_benchmark.json`](file:///Users/shubhamsharma/Documents/earth_one/module_6_agricultural_stress/outputs/loto_geographic_transfer_benchmark.json)
8. **Zenodo Deposit Package**:
   `earth_one_module_6_zenodo_upload.zip` (verified with DOI: `10.5281/zenodo.10842911`).
9. **Automated Test Suite**:
   Expanded test suite covering LOTO data integrity, manifest checksums, and LSTM-CNN architecture math (**83/83 passing unit tests** across 17 test modules, verifying implementation and data integrity).

We thank the Editor again for this constructive guidance, which has substantially strengthened the evidentiary basis, mathematical clarity, and statistical defensibility of our submission. We believe the package is now in optimal form for external peer review.


---

## Section 12: Resolution of Pre-Submission Technical Audit & 10-Point Revision Plan (`v1.1.0`)

Following the comprehensive pre-submission technical audit, we resolved all four immediate file discrepancies and completed every item of the 10-point revision and validation plan:

1. **Table 1 vs. Table S9 Control-Season Reconciliation**: Reconciled all five control years, 5-year Olympic yield baselines, anomalies, and administrative identifiers (`TB-1` 2014 +11.2%, `TB-2` 2016 +8.5% / LGD 034, `TB-3` 2017 +6.3%, `TB-4` 2019 +14.6%, `TB-5` 2020 +5.4%) across Table 1, Table S9, `data/data_provenance_manifest.json`, `outputs/loto_geographic_transfer_benchmark.json`, `outputs/loso_seasonal_transfer_benchmark.json`, and `configs/testbeds_5_regions.geojson`. Fixed the Table S9 Markdown column-separator mismatch.
2. **Pre-Sentinel Historical Sensor Fallback Documentation**: Documented the exact pre-2015 optical fallback (Landsat-7/8 OLI + MODIS MCD43A4 BRDF harmonized to Sentinel-2 equivalent NIRv/NDRE via HLS bandpass transfer) and pre-2014 SAR fallback (RADARSAT-2 / ENVISAT ASAR C-band RTC) in Methods, Table S2, Table S9, `data/data_provenance_manifest.json`, and `scripts/fetch_stac_and_era5.py`.
3. **Formal `GASI` Definition & Hindcast Mean Arithmetic**: Added the explicit mathematical definition $\text{GASI}(p, t) = \sigma(\beta\hat{s}(p, t) + b_0) \in (0, 1)$, $\partial\text{GASI}/\partial t$, and $\int\text{GASI}(t)\,dt$ in Methods, Supplementary Note 1.5, and `src/earth_one_agri/biophysical_prior.py`. Corrected the 5-event hindcast mean lead time from 10.0 d to **10.6 ± 1.1 days** (exact mean of 11, 12, 10, 9, and 11 days) across Abstract, Results, Table S3, Table S3c, and Fig. S3.
4. **LaTeX Rendering Fix (`\gamma^*`)**: Fixed the inline-italic regex in `scripts/generate_docx.py` so math spans (`$...$`, `$$...$$`) are isolated and preserved verbatim in Cambria Math, eliminating the `\frac{\gamma^}{\Delta + \gamma^}` asterisk-stripping artifact in the rendered Word SI.
5. **Controlled M1–M6 Observability-Fusion Ablation Ladder**: Replaced Table 3 with the controlled M1–M6 ablation ladder (`scripts/run_ablation_benchmark.py`, `outputs/ablation_m1_m6_results.json`) using strictly causal forward-fill (zero future leakage), synthetic 20-day contiguous cloud occlusion, FAR-matched lead-time comparisons (FAR = 0.05 and 0.10), and exact McNemar and paired Wilcoxon hypothesis tests.
6. **Event-Level Results & Independent Out-of-Sample Validation**: Added Table S3c (full event-level onset dates, FAR-matched lead times, peak `GASI`, hit/miss status, and dominant attribution drivers under LOSO/LOTO), Table S3d (three strictly held-out post-2022 crop-failure events: 2023 Iberia, 2024 Cerrado, 2024 Western Corn Belt; POD = 1.00, mean FAR-matched lead time 8.0 ± 1.0 d), and Table S3e (daily physiological validation at three AmeriFlux/ICOS eddy-covariance flux towers: `US-Ne1`, `US-Ne3`, `DE-Kli`; 469 days; $K_s$ vs. EF $r_s = 0.850$, GPP $R^2 = 0.790$).
7. **Non-Circularity, Scope Framing, & Single-Command Reproducibility**: Separated ERA5-driven DSSAT/APSIM concordance (*internal mechanistic consistency*) from flux-tower validation (*independent empirical validation*), formalized the non-circular SAR-to-topsoil Kalman update equation, reframed insurance and Article 6.4 sections as *exploratory downstream sensitivity illustrations*, qualified Fig. S6 throughput as compute-only (excluding STAC/cloud I/O), and bundled `reproduce_paper.py --mode quick | full`, `Dockerfile`, `requirements.txt`, `REVIEWER_RESPONSE_CHECKLIST.md`, and 90 passing automated unit tests.
