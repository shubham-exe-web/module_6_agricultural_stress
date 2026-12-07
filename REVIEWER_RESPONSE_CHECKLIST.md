# 10-Point Reviewer Audit & Revision Checklist — Earth One Module 6 (`v1.2.0`)

**Manuscript:** *Multimodal early detection of agricultural stress preceding optical canopy decline across diverse regional testbeds*  
**Target Journal:** *Nature Climate Change*  
**Persistent DOI:** `10.5281/zenodo.10842911` | **Release Tag:** `v1.2.0` | **Container:** `earthone/agricultural-stress:v1.2.0`

---

## Immediate Pre-Revision Audit Discrepancies (4/4 Resolved)

| # | Discrepancy Flagged | Resolution Implemented | Verification Artifact |
|---|---|---|---|
| **A1** | **Table 1 vs. Table S9 Control-Season Mismatches** (2016/2017 Punjab, 2017/2020 Seville, +5.4%/+10.7% Nakuru) | Reconciled all 5 control years, Olympic baselines, yield anomalies, and admin IDs across Table 1, Table S9, `data_provenance_manifest.json`, `loto_geographic_transfer_benchmark.json`, `loso_seasonal_transfer_benchmark.json`, and `configs/testbeds_5_regions.geojson`. Fixed Table S9 markdown column-separator mismatch. | `tests/test_revision_10point_suite.py::test_reconciled_control_seasons_and_hindcast_mean_arithmetic` |
| **A2** | **Pre-Sentinel Sensor Anachronism** (2012/2014 Nebraska, early-2015 Punjab listed as Sentinel-1/2) | Documented exact pre-2015 harmonized sensor fallbacks (Landsat-7/8 OLI + MODIS MCD43A4 HLS bandpass transfer; RADARSAT-2 / ENVISAT ASAR C-band SAR pre-2014) in Methods, Table S2, Table S9, `data_provenance_manifest.json`, and `scripts/fetch_stac_and_era5.py`. | `scripts/fetch_stac_and_era5.py --dry-run` |
| **A3** | **Undefined `GASI` Metric & Hindcast Mean Arithmetic** (mean of 11, 12, 10, 9, 11 = 10.6 d, not 10.0 d) | Formally defined $\text{GASI}(p,t)=\sigma(\beta\hat{s}(p,t)+b_0)\in(0,1)$, $\partial\text{GASI}/\partial t$, and $\int\text{GASI}(t)\,dt$ in Methods, SI Note 1.5, and `src/earth_one_agri/biophysical_prior.py`. Corrected hindcast mean to **10.6 ± 1.1 days** across Abstract, Results, Table S3, Table S3c, Fig. S3, and JSONs. | `tests/test_revision_10point_suite.py::test_gasi_formal_definition_and_bounds` |
| **A4** | **LaTeX Typo in Rendered `.docx` SI Note 1.3** (`\frac{\gamma^}{\Delta + \gamma^}`) | Fixed regex bug in `scripts/generate_docx.py` (`add_inline_formatting`) that parsed `*...*` inside `$...$`/`$$...$$` as italics and stripped both asterisks. Math spans are now isolated and preserved verbatim in Cambria Math. | Automated `.docx` verification check |

---

## 10-Point Scientific & Reproducibility Revision Tracker (10/10 Resolved)

| # | Audit Dimension | Delivered Revision | Primary Files |
|---|---|---|---|
| **1** | **Scientific Contribution** | Anchored core contribution on pre-chlorosis multimodal detection and continuous observability-modulated fusion; reframed parametric insurance and Article 6.4 sections as *exploratory downstream sensitivity illustrations*. | `manuscript/Nature_Climate_Change_Manuscript.md` |
| **2** | **Added Value of Observability** | Implemented controlled 6-variant ablation ladder (**M1–M6**) with causal forward-fill and synthetic 20-day contiguous cloud occlusion; replaced Table 3 with M1–M6 results + exact McNemar & paired Wilcoxon $p$-values. | `src/earth_one_agri/observability_fusion.py`, `scripts/run_ablation_benchmark.py`, `outputs/ablation_m1_m6_results.json` |
| **3** | **Method Definition** | Formalized `GASI`, pre-2015 sensor harmonization, reconciled Table 1/S9/JSON control years, and fixed $\gamma^*$ rendering. | `src/earth_one_agri/biophysical_prior.py`, `manuscript/Supplementary_Information.md` |
| **4** | **Independent Validation** | Added (a) 3 strictly held-out post-2022 crop-failure events (2023 Iberia, 2024 Cerrado, 2024 Western Corn Belt; POD=1.00, lead=8.0±1.0 d) and (b) 3 collocated eddy-covariance flux towers (`US-Ne1`, `US-Ne3`, `DE-Kli`; 469 days; $K_s$-EF $r_s=0.850$, GPP $R^2=0.790$). | `configs/independent_events.geojson`, `scripts/run_event_validation.py`, Tables S3d & S3e |
| **5** | **Reference Data** | Documented exact administrative-to-daily label construction protocol and verified zero ERA5 meteorological inputs in ground-truth labels; enforced strictly causal forward-fill. | Methods (Manuscript), `tests/test_revision_10point_suite.py::test_causal_forward_fill_no_future_leakage` |
| **6** | **Event-Level Results** | Added complete Event-Level Results Table (Table S3c) with per-event onset DOY (Multimodal / TCI / VCI), hindcast lead, FAR-matched LOSO & LOTO lead, peak `GASI`, hit/miss status, and dominant driver $\hat{\boldsymbol{\theta}}$. | Table S3c (SI), `outputs/event_level_and_independent_validation.json` |
| **7** | **Statistical Support** | Implemented FAR-matched lead-time calibration (FAR = 0.05 and 0.10), exact two-sided McNemar tests, paired Wilcoxon tests, and hierarchical cluster bootstrap ($B=1,000$). | `src/earth_one_agri/validation_metrics.py`, Table 3 |
| **8** | **Potential Circularity** | Separated *internal mechanistic consistency* (ERA5-driven DSSAT/APSIM, Table S7) from *independent empirical physiological validation* (flux towers, Table S3e); formalized exact non-circular SAR-to-topsoil Kalman update ($W_{\text{top}}^+(t)$). | Methods, SI Note 1.2, `src/earth_one_agri/biophysical_prior.py` |
| **9** | **Operational Claims** | Qualified Fig. S6 throughput (`> 12,000 parcels/sec`) as compute-only GPU inference excluding STAC/cloud I/O; kept claims strictly within regional testbed scope; synchronized `v1.1.0` DOI/GitHub/Docker metadata. | Fig. S6 caption, Discussion, `.zenodo.json`, `Dockerfile` |
| **10** | **Reproducibility & Scope** | Bundled `reproduce_paper.py --mode quick | full`, `data/sample_quick_benchmark.npz`, pinned `requirements.txt`, `Dockerfile`, verified SHA-256 manifest, and 90 passing unit tests. | `reproduce_paper.py`, `Dockerfile`, `requirements.txt`, `tests/` |
