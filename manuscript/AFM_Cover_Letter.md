# Cover Letter

**Date:** December 9, 2026  
**To:** Editors-in-Chief, *Agricultural and Forest Meteorology* (Elsevier)  
**From:** Shubham Sharma, School of Studies in Environmental Science, Pandit Ravishankar Shukla University (`ss677997@gmail.com`)

Dear Editors-in-Chief,

Please find enclosed our original research manuscript entitled **“Land–atmosphere coupling signals reveal crop water stress before optical canopy decline”** for consideration for publication in *Agricultural and Forest Meteorology*.

Operational crop stress monitoring relies heavily on optical vegetation indices that detect canopy deterioration only after chlorophyll breakdown has begun. In this study, we test when coupled land–atmosphere signals—atmospheric evaporative demand, a strictly mass-conservative FAO-56 Penman–Monteith root-zone water balance, surface energy partitioning ($LE$, $H$, evaporative fraction), and radiometric surface-to-air temperature difference ($\Delta T_{s-a} = T_s - T_a$)—provide detectable precursors before optical canopy decline, and when management or non-drought regimes decouple these signals.

Every empirical result in this submission is computed end-to-end from archived public observations without hand-entered event profiles or preset performance metrics:

1. **Four-tower eddy-covariance validation across two continents:** Across 3,770 quality-controlled active-canopy days from four CC-BY-4.0 cropland flux towers (`US-Ne1`, `BE-Lon`, `FR-Gri`, `FR-EM2`; Zenodo DOI `10.5281/zenodo.24085324`), the meteorology-driven water balance tracks observed daily tower ET ($r_s = 0.698$, $\text{RMSE} = 1.49\,\text{mm d}^{-1}$, $p = 0.001$ at all four sites) while radiative $\Delta T_{s-a}$ tracks sensible heat flux ($r = 0.481$) and evaporative fraction ($r_s = -0.439$).
2. **Real-data five-testbed LOSO/LOTO evaluation:** Using 34,695 daily NASA POWER records (2005–2023) and 335 real 250 m NASA MODIS Terra `MOD13Q1` NDVI scenes (`data/raw/testbeds/`), genuine out-of-sample L2-logistic training outperforms MODIS VCI during severe rainfed droughts (Nakuru 2022 AUROC 0.975 vs. 0.859; Nebraska 2012 AUROC 0.691 vs. 0.670 with a 37-day physical precursor lead) while transparently documenting physical decoupling under groundwater-buffered irrigation (Punjab 2015) and wet-spring anomalies (Seville 2018).
3. **Controlled synthetic cloud-occlusion simulation:** Separately labeled M1–M6 synthetic simulations isolate the benefit of continuous Kalman observability weighting under 20-day cloud gaps.

All retrieval scripts, real-data evaluation scripts, 300 DPI figures, and 91 automated unit tests are openly archived on GitHub (`https://github.com/shubham-exe-web/module_6_agricultural_stress`, release `v2.1.0`) with cryptographic SHA-256 verification.

This manuscript is original, has not been published previously, and is not under consideration elsewhere. The author declares no competing financial or personal interests, and no external funding was received for this work.

Thank you for your time and consideration.

Sincerely,  
**Shubham Sharma**  
School of Studies in Environmental Science, Pandit Ravishankar Shukla University  
Email: `ss677997@gmail.com`
