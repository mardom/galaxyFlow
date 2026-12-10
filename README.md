# GalaxyFlow 1.0 & 2.0 — PyTorch Implementation & Verification on `h277`

PyTorch reproduction and quantitative verification of **both** stellar phase-space upsampling algorithms described in the included papers (`papers/`), evaluated on the cosmological zoom-in simulation **`h277`** ($z=0$, snapshot `00512`) from EUDAT B2SHARE:

1. **GalaxyFlow 1.0** — Lim, Raman, Buckley & Shih (2024), *GalaxyFlow: Upsampling Hydrodynamical Simulations for Realistic Mock Stellar Catalogs* ([`papers/2211.11765v2.pdf`](papers/2211.11765v2.pdf), MNRAS 533, 143):
   - Factorized 6D Continuous Normalizing Flow (CNF): $f(\vec{r},\vec{v}) = p(\vec{r})\,p(\vec{v}\mid\vec{r})$ using 4×32 GELU MLPs, 20-step RK4, exact analytical forward-mode 3D Jacobian trace, open-ball `atanh` preprocessing, CUDA Graphs acceleration, and multi-seed ensemble averaging.
   - Bandwidth-optimized adaptive KDE based on EnBiD entropy binary space partitioning (BSP) with GPU Newton-Raphson MLE scale optimization ($c_h$), plus small-bandwidth EnBiD (Appendix B1).
   - Multi-Model Classifier Test (`[2048, 1024, 128, 128]` LeakyReLU MLP) evaluating log-posterior scores on held-out `h277` Solar-neighborhood star particles (3.5 kpc sphere).

2. **GalaxyFlow 2.0** — The ClearPotential Collaboration (2026), *Synthetic Gaia DR4 Catalogs from Hydrodynamical Simulations* ([`papers/2612.13932v1.pdf`](papers/2612.13932v1.pdf)):
   - Full-galaxy 9D Conditional Flow Matching (CFM) over $X_1 = (x, y, z, v_x, v_y, v_z, \tau, [\mathrm{Fe/H}], [\mathrm{M/H}])$ across all **7,348,193** `h277` star particles using a 4-block ResNet (4.30M params, width 512, SiLU, 16 flow-time Fourier features, 64 age Fourier frequencies) and fixed-step RK4 sampling ($\Delta t = 0.01$, 100 steps).
   - Exact invertible preprocessing: $\mathrm{asinh}(r/1\,\mathrm{kpc})\hat{x}$, $\log_{10}(0.45 - [\mathrm{Fe/H}])$, discrete age smearing ($\Delta\tau \approx 0.84$ Myr) $\to$ empirical CDF $\to \mathcal{N}(0,1)$ (with inverse flooring back to the discrete simulation grid), and standardization.
   - Two-sample Residual MLP Classifier Tests across all 5 feature subsets (plus independent `HistGradientBoostingClassifier` and correlation-break positive control).

---

## Summary of Verified Results (`h277`, $z=0$)

### GalaxyFlow 1.0 (Paper 1 Appendix C — 3.5 kpc Solar Neighborhood)

| Metric | Paper 1 (Lim et al. 2024) | This PyTorch Implementation |
|---|---|---|
| EnBiD optimal bandwidth scale $c_h$ | `0.3348 ± 0.0016` (`h277`) / `0.356 ± 0.001` (Auriga 6) | **`0.3645 ± 0.0015`** (val NLL `7.1646`) |
| CNF Ensemble held-out 6D test NLL | — | **`7.1521`** |
| Multi-model Classifier AUC (EnBiD vs. CNF) | `0.577` | **`0.5763 ± 0.0004`** |
| $\mathrm{LP}(\text{EnBiD})$ on test particles | `-0.736 ± 0.003` (Table C1) / `-0.724 ± 0.003` (Table 1) | **`-0.724 ± 0.003`** |
| $\mathrm{LP}(\text{CNF})$ on test particles | **`-0.681 ± 0.003`** (Table C1) / **`-0.683 ± 0.003`** (Table 1) | **`-0.685 ± 0.004`** |
| Small-BW EnBiD vs. CNF (App. B2) | AUC `0.831` (reg.), $\mathrm{LP}(\text{Small}) < -2.48$, $\mathrm{LP}(\text{CNF}) > -0.54$ | AUC **`0.7793`**, $\mathrm{LP}(\text{Small}) = -1.273$, $\mathrm{LP}(\text{CNF}) = -0.618$ |

<p align="center">
  <img src="results/fig8_v1_classifier_posteriors.png" width="85%" alt="GalaxyFlow 1.0 Classifier Posteriors">
</p>

### GalaxyFlow 2.0 (Paper 2 Section 3 — Full Galaxy, 7.35M Star Particles)

| Feature Subset | Paper 2 Target | Our Residual MLP AUC | Independent `HistGradientBoosting` AUC |
|---|---|---|---|
| Positions only $(x, y, z)$ | `0.500 ± 0.001` | **`0.4999 ± 0.0011`** | `0.5014` |
| Velocities only $(v_x, v_y, v_z)$ | `0.500 ± 0.001` | **`0.5002 ± 0.0013`** | `0.5003` |
| Age & metallicities $(\tau, [\mathrm{Fe/H}], [\mathrm{M/H}])$ | `0.500 ± 0.001` | **`0.5003 ± 0.0013`** | `0.5093` |
| Positions & velocities (6D) | `0.500 ± 0.001` | **`0.4987 ± 0.0013`** | `0.5003` |
| All 9 features (physical) | `0.500 ± 0.001` | **`0.4993 ± 0.0012`** | `0.5029` |
| *Positive control (broken chemo-spatial correlations)* | *Should separate* | **`0.8577 ± 0.0009`** | — |

<p align="center">
  <img src="results/fig7_v2_9d_marginals.png" width="48%" alt="GalaxyFlow 2.0 9D Marginals">
  <img src="results/fig2_v2_morphology.png" width="48%" alt="GalaxyFlow 2.0 Morphology">
</p>

See [`docs/verification_report.md`](docs/verification_report.md) for the complete analysis, moment tables, and all nine reproduced diagnostic plots.

---

## Repository Structure

```text
.
├── docs/
│   └── verification_report.md     # Full comparison report with all 9 reproduced plots
├── papers/
│   ├── 2211.11765v2.pdf           # GalaxyFlow 1.0 (Lim et al. 2024)
│   └── 2612.13932v1.pdf           # GalaxyFlow 2.0 & StarBrush (ClearPotential 2026)
├── data/
│   ├── h277_v1_solar3p5.npz       # Extracted 3.5 kpc Solar neighborhood (174,520 stars, 4.0 MB)
│   ├── h277_v2_shards/            # Full 9D h277 galaxy (7,348,193 stars in 5 compressed shards)
│   ├── h277.cosmo50cmb.3072g14HMbwK.param
│   └── h277_extraction_summary.json
├── checkpoints/
│   ├── galaxyflow_v1_cnf_ensemble.pt   # Trained 5-member CNF ensemble (10 neural ODEs)
│   ├── galaxyflow_v2_cfm.pt            # Trained 9D CFM ResNet (4.30M params)
│   └── galaxyflow_v2_preprocessor.npz  # Fitted GalaxyFlow 2.0 preprocessor state
├── results/
│   ├── v1_metrics.json            # GalaxyFlow 1.0 quantitative benchmarks
│   ├── v2_metrics.json            # GalaxyFlow 2.0 quantitative benchmarks
│   └── fig*.png                   # All 9 reproduced figures
├── scripts/
│   └── download_h277.sh           # Downloads raw 2.22 GB h277 z=0 snapshot from B2SHARE
├── src/
│   ├── extract_h277.py            # Pure-NumPy Tipsy + AHF Halo 1 particle extractor
│   ├── preprocessing.py           # Exact GalaxyFlow 1.0 & 2.0 preprocessors
│   ├── galaxyflow_v1.py           # 3D/conditional CNF with analytical trace & CUDA Graphs
│   ├── enbid_kde.py               # EnBiD entropy BSP tree + GPU Newton-Raphson MLE c_h
│   ├── galaxyflow_v2.py           # 9D CFM ResNet with Fourier features & RK4 sampling
│   ├── classifiers.py             # Paper 1 Multi-Model MLP & Paper 2 Residual MLP tests
│   ├── coords.py                  # Galactocentric <-> ICRS & cylindrical velocity transforms
│   ├── plotting.py                # Publication-style diagnostic figures
│   ├── run_galaxyflow_v1.py       # End-to-end GalaxyFlow 1.0 pipeline
│   └── run_galaxyflow_v2.py       # End-to-end GalaxyFlow 2.0 pipeline
├── pyproject.toml
└── uv.lock
```

---

## Quickstart

### 1. Environment Setup (with `uv`)
```bash
uv sync --python 3.12
```

### 2. Run Directly on Included Extracted Datasets
Both extracted datasets (`data/h277_v1_solar3p5.npz` and `data/h277_v2_shards/`) and trained checkpoints (`checkpoints/`) are included in the repository:

```bash
# Re-evaluate GalaxyFlow 1.0 using saved CNF checkpoint (or omit --load-cnf to retrain)
PYTHONPATH=src uv run python src/run_galaxyflow_v1.py --load-cnf --n-ensemble 5 --n-clf-repeats 5

# Train & evaluate GalaxyFlow 2.0 CFM on all 7.35M star particles
PYTHONPATH=src uv run python src/run_galaxyflow_v2.py --epochs 300 --n-samples 5000000
```

### 3. (Optional) Re-Extract from Raw B2SHARE Simulation Snapshot
The raw 2.22 GB `h277` $z=0$ tarball from EUDAT B2SHARE (`9c9ma-sex71`, part 5 of the `h277-g14` series whose part 1 is `0653h-as743`) is excluded from Git due to GitHub's file-size limits, and can be re-downloaded at any time:

```bash
bash scripts/download_h277.sh
PYTHONPATH=src uv run python src/extract_h277.py
```
