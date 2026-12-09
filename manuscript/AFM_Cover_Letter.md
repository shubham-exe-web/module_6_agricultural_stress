# Cover Letter

**Date:** December 9, 2026  
**To:** Editors-in-Chief, *Agricultural and Forest Meteorology* (Elsevier)  
**From:** Shubham Sharma, School of Studies in Environmental Science, Pandit Ravishankar Shukla University, Raipur, Chhattisgarh, India (`ss677997@gmail.com`)

Dear Editors-in-Chief,

Please find enclosed my manuscript entitled **“Regime-dependent performance of land–atmosphere indicators for agricultural stress detection”** for consideration for publication in *Agricultural and Forest Meteorology*.

Operational crop stress monitoring relies heavily on optical vegetation indices that detect canopy deterioration only after chlorophyll breakdown progresses. In this study, I evaluate whether coupled land–atmosphere indicators—atmospheric evaporative demand, a strictly mass-conservative FAO-56 Penman–Monteith root-zone water balance, surface energy partitioning ($LE$, $H$, evaporative fraction), and radiometric surface-to-air temperature difference ($\Delta T_{s-a} = T_s - T_a$)—precede optical canopy decline and demonstrate how detection performance depends strongly on irrigation and hydroclimatic regime.

All empirical analyses are computed directly from archived public observations paired with an auditable external yield-season registry (`configs/testbed_season_registry.json`):

1. **Four-tower eddy-covariance validation across two continents:** Across 3,770 quality-controlled active-canopy days from four CC-BY-4.0 cropland flux towers (`US-Ne1`, `BE-Lon`, `FR-Gri`, `FR-EM2`; Zenodo DOI `10.5281/zenodo.24085324`), the meteorology-driven water balance tracks observed daily tower ET ($r_s = 0.698$, $\text{RMSE} = 1.49\,\text{mm d}^{-1}$, $p = 0.001$ at all four sites) while radiative $\Delta T_{s-a}$ tracks sensible heat flux ($r = 0.481$) and evaporative fraction ($r_s = -0.439$).
2. **Real-data five-testbed LOSO/LOTO evaluation:** Using 34,695 daily NASA POWER point records (2005–2023) and 335 ORNL DAAC MODIS Terra `MOD13Q1` $9 \times 9$ pixel NDVI scenes (`data/raw/testbeds/`) with strictly outer-fold-isolated retrospective climatologies, genuine out-of-sample L2-logistic training showed higher within-testbed daily AUROC than MODIS VCI in the two paired rainfed-drought records (Nakuru 2022: 0.984 vs. 0.859; Nebraska 2012: 0.702 vs. 0.670; exploratory 10-season group-level LOTO AUROC 0.720 versus pooled daily LOTO AUROC 0.596) while decoupling under groundwater-buffered irrigation (Punjab 2015) and wet-spring anomalies (Seville 2018); under the sustained cross-fitted event-alert protocol, 0 of 5 failure seasons were detected in either LOSO or LOTO, underscoring the distinction between daily score discrimination and reliable event-level detection.
3. **Controlled synthetic cloud-occlusion simulation:** Separately labeled M1–M6 synthetic simulations isolate continuous Kalman observability weighting under 20-day cloud gaps.

All code, raw NASA POWER and MODIS inputs, 300 DPI figures, automated unit tests, and SHA-256 artifact checksums are openly archived on GitHub (`https://github.com/shubham-exe-web/module_6_agricultural_stress`, release `v2.1.5`).

This manuscript is original, has not been published previously, and is not under consideration elsewhere. I declare no competing financial or personal interests, and no external funding was received for this work.

Thank you for your time and consideration.

Sincerely,  
**Shubham Sharma**  
School of Studies in Environmental Science, Pandit Ravishankar Shukla University, Raipur, Chhattisgarh, India  
Email: `ss677997@gmail.com`
