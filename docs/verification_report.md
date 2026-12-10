# GalaxyFlow 1.0 & 2.0 PyTorch Verification Report (`h277`, $z=0$)

This report documents our PyTorch implementation and quantitative verification of **both** algorithms in [`papers/`](../papers/) on the `h277` Milky Way-like cosmological zoom-in simulation from EUDAT B2SHARE:

1. **GalaxyFlow 1.0** — Lim, Raman, Buckley & Shih (2024), *GalaxyFlow: Upsampling Hydrodynamical Simulations for Realistic Mock Stellar Catalogs* ([`2211.11765v2.pdf`](../papers/2211.11765v2.pdf), MNRAS 533, 143): 6D factorized Continuous Normalizing Flow (CNF) vs. bandwidth-optimized adaptive KDE (EnBiD) and small-bandwidth EnBiD on the 3.5 kpc Solar neighborhood of `h277` (Appendix C).
2. **GalaxyFlow 2.0** — The ClearPotential Collaboration (2026), *Synthetic Gaia DR4 Catalogs from Hydrodynamical Simulations* ([`2612.13932v1.pdf`](../papers/2612.13932v1.pdf)): full-galaxy 9D Conditional Flow Matching (CFM) over phase space, age, and two metallicities on all 7.35M star particles of `h277` (Section 3).

---

## 1. Data Resolution & Extraction Audit

The `h277-g14` simulation outputs on EUDAT B2SHARE are split across 5 records (`0653h-as743` holds snapshots 24–144; `9c9ma-sex71` holds snapshots 456–512 plus simulation parameter files). Because both GalaxyFlow papers evaluate `h277` at redshift $z=0$ (final snapshot `00512`), [`scripts/download_h277.sh`](../scripts/download_h277.sh) fetches `h277.g14.00512.tar.gz` (2.22 GB) and `h277.cosmo50cmb.3072g14HMbwK.param` from `9c9ma-sex71`.

Extracting Halo 1 (`ID = 8755308381541545388`) via [`src/extract_h277.py`](../src/extract_h277.py) matches the published `h277` physical statistics:

| Physical Property (`h277`, $z=0$) | Published Value (Papers 1 & 2) | Extracted from B2SHARE `00512` |
|---|---|---|
| Present-day Halo 1 stellar mass | $4.24 \times 10^{10}\,M_\odot$ | **$4.243 \times 10^{10}\,M_\odot$** |
| Halo 1 valid star particles (Paper 2) | `7,348,181` | **`7,348,193`** (99.9998% match) |
| Distinct discrete stellar ages | `~16,000` (spacing `~0.84 Myr`) | **`15,955`** (median spacing **`0.838 Myr`**) |
| Max $[\mathrm{Fe/H}]$ (requires $< c = 0.45$) | `< 0.45` | **`0.4163`** |
| Radial halo extent | `~250 kpc` | **`226.5 kpc`** |
| Solar 3.5 kpc sphere count (Paper 1 App. C) | `153,724` (max speed `433.8 km/s`) | **`174,520`** (max speed **`448.5 km/s`**)\* |
| $15^\circ$ ICRS patch progenitors (Fig. C1) | `440` | **`456`**\* |

*\*Small difference reflects the arbitrary azimuthal disk rotation angle around the $z$-axis in face-on alignment.*

---

## 2. GalaxyFlow 1.0 Verification (CNF vs. EnBiD)

| Benchmark Metric | Paper 1 (Lim et al. 2024) | Our PyTorch Implementation |
|---|---|---|
| Optimal EnBiD scale $c_h$ (Fig. 3 / App. C) | `0.3348 ± 0.0016` (`h277`), `0.356 ± 0.001` (Auriga 6) | **`0.3645 ± 0.0015`** (val NLL `7.1646`) |
| CNF Ensemble held-out 6D test NLL | — | **`7.1521`** |
| Classifier ROC AUC (Opt. EnBiD vs. CNF) | `0.577` (Sec. 5.3) | **`0.5763 ± 0.0004`** |
| $\mathrm{LP}(\text{EnBiD})$ on test particles | `-0.736 ± 0.003` (Table C1) / `-0.724 ± 0.003` (Table 1) | **`-0.724 ± 0.003`** |
| $\mathrm{LP}(\text{CNF})$ on test particles | **`-0.681 ± 0.003`** (Table C1) / **`-0.683 ± 0.003`** (Table 1) | **`-0.685 ± 0.004`** |
| Small-BW EnBiD vs. CNF (App. B2) | AUC `0.831` (reg.), $\mathrm{LP}(\text{Small}) < -2.48$, $\mathrm{LP}(\text{CNF}) > -0.54$ | AUC **`0.7793`**, $\mathrm{LP}(\text{Small}) = -1.273$, $\mathrm{LP}(\text{CNF}) = -0.618$ |

### Figures
![EnBiD bandwidth optimization curve (Paper 1 Fig. 3)](../results/fig3_enbid_bandwidth.png)
![1D Galactocentric marginals and pull distributions (Paper 1 Fig. 7)](../results/fig7_v1_marginals_pulls.png)
![Proper motion smoothness comparison (Paper 1 Figs. 4 & B1)](../results/fig4_v1_proper_motions.png)
![6D ICRS corner plot for CNF-upsampled h277 patch (Paper 1 Fig. C1)](../results/figC1_v1_icrs_corner.png)
![Multi-model classifier posterior distributions (Paper 1 Figs. 8 & B2)](../results/fig8_v1_classifier_posteriors.png)

---

## 3. GalaxyFlow 2.0 Verification (9D CFM on Full `h277` Galaxy)

### Two-Sample Classifier Tests (Held-Out Validation Particles vs. CFM Samples)

| Feature Subset | Paper 2 Target (Residual MLP) | Our Residual MLP Test AUC | Independent `HistGradientBoosting` AUC |
|---|---|---|---|
| Positions only $(x, y, z)$ | `0.500 ± 0.001` | **`0.4999 ± 0.0011`** | **`0.5014`** |
| Velocities only $(v_x, v_y, v_z)$ | `0.500 ± 0.001` | **`0.5002 ± 0.0013`** | **`0.5003`** |
| Age & metallicities $(\tau, [\mathrm{Fe/H}], [\mathrm{M/H}])$ | `0.500 ± 0.001` | **`0.5003 ± 0.0013`** | **`0.5093`** |
| Positions & velocities (6D) | `0.500 ± 0.001` | **`0.4987 ± 0.0013`** | **`0.5003`** |
| All 9 features (physical) | `0.500 ± 0.001` | **`0.4993 ± 0.0012`** | **`0.5029`** |
| All 9 features (preprocessed) | `0.500 ± 0.001` | **`0.5014 ± 0.0013`** | `0.5008` (no-dropout MLP) |
| *Positive control (permuted age/metals)* | *Should strongly separate* | **`0.8577 ± 0.0009`** | — |

### 1D Marginal Moments & Distribution Metrics (Held-Out Validation vs. CFM)

| Feature | Real Mean | CFM Mean | Real Std | CFM Std | KS Statistic | Wasserstein-1 |
|---|---:|---:|---:|---:|---:|---:|
| $x$ (kpc) | `-0.479` | `-0.466` | `9.283` | `9.343` | `0.0016` | `0.0447` |
| $y$ (kpc) | `-0.061` | `-0.053` | `6.921` | `6.924` | `0.0014` | `0.0279` |
| $z$ (kpc) | `0.232` | `0.210` | `9.087` | `9.198` | `0.0032` | `0.0532` |
| $v_x$ (km/s) | `0.397` | `0.495` | `139.07` | `139.20` | `0.0018` | `0.3057` |
| $v_y$ (km/s) | `-0.386` | `-0.159` | `142.40` | `142.21` | `0.0025` | `0.3591` |
| $v_z$ (km/s) | `0.347` | `0.493` | `84.77` | `84.42` | `0.0022` | `0.4677` |
| age (Gyr) | `8.527` | `8.534` | `3.024` | `3.018` | `0.0031` | `0.0142` |
| $[\mathrm{Fe/H}]$ | `-0.663` | `-0.662` | `0.491` | `0.490` | `0.0024` | `0.0019` |
| $[\mathrm{M/H}]$ | `-0.726` | `-0.725` | `0.417` | `0.416` | `0.0026` | `0.0017` |

### Figures
![1D marginals and Poisson ratio bands across all 9 features (Paper 2 Fig. 7)](../results/fig7_v2_9d_marginals.png)
![Face-on and edge-on stellar density colored by mean age (Paper 2 Fig. 2)](../results/fig2_v2_morphology.png)
![Galactocentric cylindrical velocity distributions within 2 kpc of Sun (Paper 2 Fig. 4)](../results/fig4_v2_cylindrical_vel.png)
![Age-metallicity [M/H] vs age distribution (Paper 2 Fig. 6)](../results/fig6_v2_age_metallicity.png)
