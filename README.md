# NIOSH Occupational Noise Exposure Analytics & Predictive Modeling

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-0F2942?logo=python&logoColor=white)](pyproject.toml)
[![Methodology CRISP-DM](https://img.shields.io/badge/Methodology-CRISP--DM-0D7377)](docs/portfolio/portfolio-case-study.md)
[![Static Dashboard](https://img.shields.io/badge/Dashboard-Static%20HTML%2FSVG%2FJS-15803D)](dashboard/index.html)

I built and packaged this end-to-end Occupational Health & Safety (OHS) data science suite from my MSc Data Science research on the public **CDC/NIOSH Health Hazard Evaluation (HHE) Noise Measurements** dataset. My goal was to replace fragmented, manual dosimetry spreadsheets with a reproducible automated pipeline, an interactive zero-dependency OHS dashboard, and auditable tree-based models that flag hazardous noise exposures (**>= 85 dBA NIOSH REL**) and estimate continuous **8-hour Time-Weighted Average (TWA dBA)** levels directly from job and task metadata.

---

## Three Core Demonstrated Capabilities

| Capability | What I Built | Key Verified Outcome |
|---|---|---|
| **1. OHS Data Science** | Automated multi-sheet ingestion (`COMPANY_DETAILS`, `AREA_NOISE`, `PERSONAL_NOISE`), `HHE No.` deduplication, regex job-title normalization, domain-grounded outlier preservation (`53` extreme roles kept), and Chi-Square feature/collinearity auditing. | Reconciled `1,584` personal & `150` company rows into **`1,479` analytical records**; proved `NORA Sector` vs. `NAICS Code` collinearity ($\chi^2 = 9,964.95, df = 252, p \approx 0.0$) to prune redundant features cleanly. |
| **2. OHS Analytics (Spreadsheet Replacement)** | Zero-manual-step CLI pipeline (`scripts/run_pipeline.py`) generating 6 publication-quality `300 DPI` Matplotlib charts, structured JSON/CSV metrics, and a self-contained static web dashboard (`dashboard/`) with live sector/NAICS/job filtering and `?embed=1` iframe support. | Surfaced **`63.29%` (`936/1,479`) NIOSH REL exceedance** and **`40.77%` (`603/1,479`) OSHA PEL Danger (`>=90 dBA`)** rates across `77` facilities without a single Excel VLOOKUP or manual pivot table. |
| **3. Predictive Modeling (Classification & Regression)** | Pure-NumPy, leakage-free CART classifiers (comparing train-only Label Encoding vs. Target Encoding / Target+Label Encoding across depths `1..15`) plus a 50-tree Random Forest continuous `NIOSH REL (dBA)` regressor with interactive node-by-step decision path tracing. | **88.06% test accuracy** (`0.9429` AUC) at Target+Label Depth 7; **87.19% Not Safe recall** (`0.9460` AUC) at Depth 5; **`2.63 dBA` MAE** (`RMSE = 4.50 dBA`, `R² = 0.8225`) on continuous dBA regression, beating the `MAE <= 4.0 dBA` benchmark. |

---

## Quickstart & Reproducibility

This project uses [`uv`](https://docs.astral.sh/uv/) and has zero runtime dependencies outside the core scientific stack (`numpy`, `pandas`, `scipy`, `matplotlib`, `openpyxl`).

### 1. Run the Automated Pipeline (Regenerates Metrics, JSON & 6 Charts)

```powershell
uv sync
uv run python scripts/run_pipeline.py
```

### 2. Launch the Interactive OHS Dashboard

```powershell
uv run python -m noise_exposure.serve --port 8000
```
*(Serves `./dashboard` on `http://127.0.0.1:8000/` and `/?embed=1`. `uv run noise-dashboard --port 8000` or `python -m http.server 8000 --directory dashboard` also work.)*

### 3. Run the Automated Verification Suite

```powershell
uv sync --extra dev
uv run pytest -v
```

---

## Key Analytical & Modeling Results (`n = 1,479`, 70/30 Stratified Split)

All metrics below match the live pipeline output in [`outputs/metrics/pipeline_summary.json`](outputs/metrics/pipeline_summary.json):

| Model / Evaluation Track | Train Acc | Test Acc | Recall (`Not Safe >=85 dBA`) | Specificity (`Safe <85 dBA`) | ROC AUC | Notes |
|---|---|---|---|---|---|---|
| **Baseline Label-Encoded CART (Depth 7)** | `88.79%` | `86.94%` | `85.05%` | `90.18%` | `0.9319` | Train-only `BaselineLabelEncoder`; `TN=147, FP=16, FN=42, TP=239` |
| **Enhanced Target+Label CART (Depth 5)** | `91.59%` | `86.94%` | **`87.19%`** | `86.50%` | **`0.9460`** | Highest `Not Safe` safety recall & AUC in optimal `3–7` zone (`FN=36, TP=245`) |
| **Enhanced Target+Label CART (Depth 7)** | `91.11%` | **`88.06%`** | `85.41%` | **`92.64%`** | `0.9429` | Highest test accuracy (`95.24%` precision; `TN=151, FP=12, FN=41, TP=240`) |

| Continuous `NIOSH REL (dBA)` Regression (`Test n = 444`) | MAE (dBA) | Benchmark (`<= 4.0 dBA`) | RMSE (dBA) | $R^2$ | 3-Tier Compliance Acc | Binary Exceedance Recall |
|---|---|---|---|---|---|---|
| **Single CART Regression Tree (Depth 6)** | `2.70 dBA` | **Met** (`<= 4.0`) | `4.64 dBA` | `0.8113` | `80.86%` | `91.10%` |
| **Random Forest Regressor (`50` trees, `depth=8`)** | **`2.63 dBA`** | **Met** (`<= 4.0`) | **`4.50 dBA`** | **`0.8225`** | `79.73%` | `88.97%` |

---

## Visual Summary Gallery

| Exposure Distribution & Compliance Tiers | Sector & Noise Pattern Risk Landscape | Chi-Square Feature & Collinearity Audit |
|---|---|---|
| ![Noise Distribution](outputs/charts/01_noise_distribution_compliance.png) | ![Sector and Noise Risk](outputs/charts/02_sector_and_noise_type_risk.png) | ![Chi-Square Audit](outputs/charts/03_chi_square_feature_importance.png) |

| Depth Sweep (1–15) Bias-Variance Trade-Off | Baseline vs. Target-Encoded Validation | Continuous dBA Random Forest Regression |
|---|---|---|
| ![Depth Sweep](outputs/charts/04_depth_sweep_bias_variance.png) | ![ROC and Confusion Matrices](outputs/charts/05_roc_and_confusion_comparison.png) | ![RF Regression](outputs/charts/06_regression_predicted_vs_actual.png) |

---

## Repository Structure

```text
├── scripts/
│   └── run_pipeline.py                 # Single-command CLI regenerating metrics, JSON & 6 charts
├── src/noise_exposure/
│   ├── config.py                       # Thresholds (85/90 dBA, MAE 4.0), palette & citation URL
│   ├── data_pipeline.py                # 3-sheet Excel ingestion, deduplication, Chi-Square & split
│   ├── models.py                       # Pure-NumPy CART classifiers, RF regressor & encoders
│   ├── charts.py                       # 300-DPI Matplotlib visual suite
│   ├── export_dashboard.py             # Exports pipeline_summary.json, CSVs & dashboard_data.json
│   └── serve.py                        # Stdlib static HTTP server for the dashboard
├── dashboard/                          # Zero-dependency static web app (GitHub Pages & iframe ready)
│   ├── index.html                      # 4-tab OHS dashboard (supports ?embed=1 mode)
│   ├── styles.css
│   ├── app.js                          # Interactive SVG charts, filters & client-side tree tracing
│   └── data/dashboard_data.json        # Compiled records, metrics & serialized inference trees
├── outputs/
│   ├── charts/                         # 6 publication-quality PNGs (300 DPI)
│   └── metrics/                        # pipeline_summary.json, depth_sweep.csv, chi_square_results.csv
├── docs/
│   └── portfolio/
│       └── portfolio-case-study.md     # First-person technical case study & domain rationale
├── tests/                              # Unit, pipeline, hygiene & Playwright E2E checks
├── niosh_noise_data/                   # Original NIOSH HHE source workbook & reference PDFs
└── pyproject.toml
```

---

## Case Study

- **Technical Case Study & Domain Context:** [`docs/portfolio/portfolio-case-study.md`](docs/portfolio/portfolio-case-study.md)

---

## Public Dataset Attribution & References

- **Primary Dataset:** National Institute for Occupational Safety and Health (NIOSH). (2024). *NIOSH Health Hazard Evaluation Program noise measurements* [Data set]. Centers for Disease Control and Prevention (CDC). Source URL: <https://data.cdc.gov/National-Institute-for-Occupational-Safety-and-Hea/NIOSH-Health-Hazard-Evaluation-Program-Noise-Measu/87ea-ip25/about_data>
- **NIOSH Reference Protocols:** `niosh_noise_data/pdfs/Data-dictionary-508.pdf` and `niosh_noise_data/pdfs/Noise-measurement-methods-detailed-508.pdf` (NIOSH REL 85 dBA / 3 dB exchange rate vs. OSHA PEL 90 dBA / 5 dB exchange rate).
- **Methodology Framework:** Kotu, V., & Deshpande, B. (2019). *Data Science: Concepts and Practice* (2nd ed.). Morgan Kaufmann (CRISP-DM lifecycle).
