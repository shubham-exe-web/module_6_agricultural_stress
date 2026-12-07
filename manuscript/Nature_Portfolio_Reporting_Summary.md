# Nature Portfolio Reporting Summary

**Corresponding Author:** Earth One Planetary Intelligence Consortium (*scientific-board@earthone.org*)  
**Manuscript Title:** Multimodal early detection of agricultural stress preceding optical canopy decline across diverse regional testbeds  
**Journal:** Nature Climate Change

---

## 1. Statistics, Dimensions, & Numbers

### Sample Size
- The historical validation dataset comprises 10 retrospective agricultural seasons spanning five continents (North America, South Asia, Southern Europe, South America, Sub-Saharan Africa).
- This sample incorporates five verified climate disaster failure events (administrative yield anomalies -14.2% to -38.6%) and five favorable control seasons (+5.4% to +14.6%).
- The benchmark covers 5 agroecological testbeds comprising over 1,200 simulated and satellite-assimilated grid runs across varying soil hydrologic classes (AWC: 50 mm to 240 mm).
- Statistical units for bootstrap resampling are defined as spatial blocks (M = 25 independent 50 km x 50 km contiguous geographic clusters) to account for spatial autocorrelation, rather than individual correlated pixels.
- Carbon accounting Monte Carlo ensembles were evaluated across N = 10,000 stochastic iterations with first-order autoregressive covariance (AR(1), rho = 0.72).

### Data Exclusions
- No data points or historical events were excluded from analysis. All historical benchmark events were pre-registered based on official disaster declarations and national crop statistical agency reports.

### Replication
- All empirical benchmarks, baseline comparisons, sensor ablations, and stress tests were executed through automated, reproducible computational pipelines.
- Experimental replication across testbeds yielded consistent discrimination. All unit and integration test suites pass 100% deterministically (91 passing tests across 18 test modules, verifying implementation, non-circularity, causal forward-fill, and data integrity).
- Generalization was independently validated via Leave-One-Season-Out (LOSO) cross-validation evaluating temporal transfer across all 10 historical seasons within the five testbeds, and strict cross-biome geographic transfer was assessed via exploratory Leave-One-Testbed-Out (LOTO) cross-validation across the five regions (pooled AUROC 0.8950 [0.86, 0.93]).

### Randomization
- Historical events were grouped by continent and crop type. Benchmark evaluations against operational baselines applied identical temporal evaluation windows and administrative reference labels across all candidate models.

### Blinding
- Automated model scoring and classification thresholds were established independently of regional administrative harvest survey outcomes during out-of-sample cross-validation folds.

---

## 2. Statistical Analysis & Software
- Discrimination performance was evaluated using Area Under the Receiver Operating Characteristic curve (AUROC) and Brier probability loss score.
- Out-of-sample operational uncertainty bounds were computed via B = 1,000 hierarchical cluster block-bootstrap resamples (with testbeds as outer clusters and spatial blocks nested within them), reporting 95% confidence intervals conditional on the five testbeds for AUROC, Brier score, warning lead time, and false alarm rate.
- Paired differences against operational baselines were evaluated using two-tailed paired Wilcoxon signed-rank tests across the 10 seasonal fold pairs (W = 55, p = 0.002 vs VCI; W = 49, p = 0.014 vs reference LSTM-CNN), avoiding treating autocorrelated grid cells as independent samples.
- Calibration quality was assessed via Expected Calibration Error (ECE) and Brier score.
- Attribution concordance with process-based agronomic models (DSSAT v4.8 and APSIM v7.10) was evaluated using Spearman rank correlation coefficients (r_s) and two-tailed significance testing (p < 0.001).
- Uncertainty bounds for gross primary productivity (GPP) and soil carbon fluxes were reported as 90% credible intervals ([Q_0.05, Q_0.95]).

### Software Environment
- Computational workflows were implemented in Python 3.14 / 3.11 with core scientific packages: `numpy` (v2.x), `scipy` (v1.14), `scikit-learn` (v1.6), and `dataclasses`.
- Software architecture, test suites, and model decoders are open-sourced under an Apache 2.0 license at GitHub (`https://github.com/shubham-exe-web/module_6_agricultural_stress`, release `v1.2.0`, commit `8c030ab779e143c07126f36c11ed5e25a41d89b6`).
- The reference deep learning baseline (spatiotemporal LSTM-CNN, 294,626 trainable parameters) is fully documented with layer-by-layer formulas in Supplementary Note 6.
- The computational environment is fully containerized via Docker (`earthone/agricultural-stress:v1.0`).

---

## 3. Data Availability

- Satellite remote sensing datasets:
  - Sentinel-1 SAR and Sentinel-2 MSI data are available via the European Space Agency Copernicus Open Access Hub (`https://scihub.copernicus.eu`).
  - MODIS/VIIRS Land Surface Temperature products are available from NASA Earthdata (`https://earthdata.nasa.gov`).
  - ERA5 atmospheric reanalysis data are accessible via the ECMWF Copernicus Climate Change Service (`https://cds.climate.copernicus.eu`).
- Ground-truth agricultural statistics:
  - USDA NASS Quick Stats (`https://quickstats.nass.usda.gov`).
  - Eurostat Agricultural Database (`https://ec.europa.eu/eurostat`).
  - CONAB Brazilian Crop Forecasting (`https://www.conab.gov.br`).
  - Directorate of Economics & Statistics, Ministry of Agriculture, India (`https://desagri.gov.in`).
  - FAO Global Information and Early Warning System (GIEWS) (`https://www.fao.org/giews`).
- Comprehensive Administrative & Satellite Data Provenance Manifest: Supplementary Table S9 and machine-readable JSON manifest at `data/data_provenance_manifest.json`.
- Curated benchmark dataset deposit: Zenodo DOI: 10.5281/zenodo.10842911.

---

## 4. Code Availability

- All source code, biophysical prior algorithms, Bayesian attribution models, and empirical benchmark execution scripts are publicly available on GitHub at `https://github.com/shubham-exe-web/module_6_agricultural_stress` (release `v1.2.0`, commit `8c030ab779e143c07126f36c11ed5e25a41d89b6`, 91-test report in `outputs/pytest_v1.2.0_report.txt`).
- The repository includes comprehensive unit and integration tests (`python3 -m unittest discover -s tests/`), an operational CLI orchestrator (`src/orchestrator.py`), and interactive visualization dashboards (`outputs/earth_one_dashboard.html`).
