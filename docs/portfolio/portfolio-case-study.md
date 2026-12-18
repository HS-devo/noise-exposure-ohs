# Portfolio Case Study: Predicting Occupational Noise Exposure & Automating OHS Analytics

**Author:** HS (`HS-devo`)  
**Portfolio Target:** [`https://hs-devo.github.io/HS-Portfolio/`](https://hs-devo.github.io/HS-Portfolio/)  
**Framework:** CRISP-DM (Cross-Industry Standard Process for Data Mining)  
**Primary Dataset:** National Institute for Occupational Safety and Health (NIOSH). (2024). *NIOSH Health Hazard Evaluation Program noise measurements* [Data set]. Centers for Disease Control and Prevention (CDC).  
**Canonical Source URL:** <https://data.cdc.gov/National-Institute-for-Occupational-Safety-and-Hea/NIOSH-Health-Hazard-Evaluation-Program-Noise-Measu/87ea-ip25/about_data>

---

## Executive Summary

I originally developed this project during my MSc Data Science studies to solve a practical Occupational Health & Safety (OHS) problem: **industrial hygienists spend weeks manually reconciling dosimetry spreadsheets and running reactive full-shift noise surveys without knowing which job titles or activities are most likely to exceed the 85.0 dBA NIOSH Recommended Exposure Limit (REL).**

To turn that MSc analysis into a production-ready, portfolio-grade system, I wrapped the entire CRISP-DM workflow into an automated Python package (`src/noise_exposure/`), a single-command reproducible CLI (`scripts/run_pipeline.py`), a suite of 6 high-DPI analytical figures, and a zero-dependency interactive static dashboard (`dashboard/`).

Across **1,479 cleaned personal dosimetry measurements** spanning **77 facilities** and **199 job titles**, my final models deliver:
- **88.06% test accuracy** (`0.9429` ROC AUC, `85.41%` hazardous-exposure recall) with a Target+Label encoded Decision Tree at Depth 7, and **87.19% hazardous-exposure recall** (`86.94%` test accuracy, `0.9460` ROC AUC) at Depth 5.
- **`2.63 dBA` Mean Absolute Error (MAE)** (`RMSE = 4.50 dBA`, `R² = 0.8225`) using a 50-tree Random Forest continuous `NIOSH REL (dBA)` regressor—beating the MSc benchmark of **`MAE <= 4.0 dBA`** with **80.6%** of held-out test predictions falling within $\pm 4.0\text{ dBA}$.

---

## Demonstrated Skills Breakdown

I structured this repository around three core capabilities that map directly to applied OHS Data Science and Analytics roles:

1. **OHS Data Science:** Multi-sheet relational ingestion, duplicate/orphan resolution, regex text normalization, domain-grounded outlier retention (`53` extreme measurements), Chi-Square feature independence testing, and statistical collinearity pruning (`NORA Sector` vs. `NAICS Code`).
2. **OHS Analytics (Replacing Manual Spreadsheets):** Eliminating manual Excel VLOOKUPs and pivot tables via an automated pipeline and a 4-tab interactive static dashboard featuring live compliance stratification (`Safe <85`, `Warning 85–89.9`, `Danger >=90 dBA`), multi-dimensional filtering, and zero external CDN dependencies.
3. **Predictive Modeling (Classification & Regression):** Pure-NumPy, auditable CART classification and Random Forest regression, leak-free train-only Target Encoding for high-cardinality categories (`199` job titles, `97` activities), bias-variance depth pruning (`depths 1–15`), safety-first recall optimization, and transparent metric auditing.

---

## OHS Domain Expertise: Nature of Noise & Key Concepts

With **12 years of experience in Occupational Health & Safety (OHS)**, I framed every analytical and modeling choice around how acoustic hazards actually behave in industrial workplaces:

- **A-Weighted Decibels (`dBA`):** `dBA` is a frequency-weighted loudness scale that mirrors the sensitivity of the human ear—emphasizing the mid-to-high frequencies where noise-induced hearing loss (NIHL) occurs.
- **Logarithmic Sound Energy & the 3 dB Exchange Rate:** Because decibels are logarithmic, every **+3 dBA** increase represents a **doubling of sound energy**. Under the **NIOSH Recommended Exposure Limit (REL)** of **`85.0 dBA`** (8-hour Time-Weighted Average, 3 dB exchange rate), allowable exposure time is cut in half for every +3 dBA (`85 dBA` for 8 hours, `88 dBA` for 4 hours, `91 dBA` for 2 hours). By contrast, the **OSHA Permissible Exposure Limit (PEL)** is **`90.0 dBA`** with a less protective 5 dB exchange rate (and an `85.0 dBA` Action Level).
- **8-Hour Time-Weighted Average (`TWA`):** The full-shift integrated noise dose used to trigger mandatory **Hearing Conservation Program (HCP)** enrollment, baseline/annual audiometry, and engineering controls.
- **Personal Dosimetry vs. Area Sound Level Meters (SLM):** Personal dosimeters worn at the worker's collar capture true shift-long exposure, but they are expensive, time-consuming to deploy, and impractical to run on every worker—creating a strong business case for pre-sampling predictive triage.
- **Acoustic Regimes (`C` / `IMP` / `I`):** **Continuous (`C`)** steady-state machinery noise, **Intermittent (`I`)** cycling equipment, and **Impulse/Impact (`IMP`)** sharp acoustic bursts (which carry acute mechanical trauma risk).
- **Hearing Protection Use (`HPU`) & Ototoxic Chemicals:** Earplugs or earmuffs attenuate sound reaching the inner ear when properly fitted, but they **do not reduce ambient workplace noise levels**. Similarly, **ototoxic chemicals** (solvents, heavy metals) compound clinical hearing loss synergistically without registering on a dosimeter—which is why I excluded both from predicting ambient `NIOSH REL (dBA)`.

---

## Capability 1: OHS Data Science — Ingestion, Cleaning & Feature Selection

### Approach Decisions & Rationale

#### 1. Adopting CRISP-DM Over Ad-Hoc Exploration
I structured the entire lifecycle around **CRISP-DM** (Business Understanding $\rightarrow$ Data Understanding $\rightarrow$ Data Preparation $\rightarrow$ Modeling $\rightarrow$ Evaluation $\rightarrow$ Deployment), following Kotu & Deshpande (2019). In OHS, a model is only useful if its thresholds (`85.0 dBA` NIOSH REL with a 3 dB exchange rate; `90.0 dBA` OSHA PEL with a 5 dB exchange rate) tie directly to Hearing Conservation Program (HCP) enrollment decisions. Framing the problem around actionable compliance tiers kept every preprocessing and modeling choice aligned with industrial hygiene practice.

#### 2. Automating Multi-Sheet Deduplication & Handling `HHE No.` Orphans
The canonical workbook (`niosh_noise_data/NIOSH_dataset.xlsx`) arrived across three separate tabs: `COMPANY_DETAILS` (`150` rows), `AREA_NOISE` (`1,117` rows), and `PERSONAL_NOISE` (`1,584` rows). In earlier exploratory work, joining and deduplicating `HHE No.` records required manual spreadsheet inspection. I replaced that entirely in `src/noise_exposure/data_pipeline.py`:
- **Deduplication:** I deduplicated `COMPANY_DETAILS` strictly on `HHE No.` (`150` $\rightarrow$ `77` unique HHE investigations), and removed exact row duplicates from `AREA_NOISE` (`1,117` $\rightarrow$ `1,111`) and `PERSONAL_NOISE` (`1,584` $\rightarrow$ `1,572`).
- **Orphan & Company-Only Handling:** Left-joining `COMPANY_DETAILS` onto `PERSONAL_NOISE` on `HHE No.` produced `1,587` rows across `31` columns—`1,572` personal dosimetry records plus `15` company investigations that had zero personal dosimetry measurements (`77` company HHEs vs. `62` personal HHEs; `0` personal orphans lacking company metadata). I then coerced `NIOSH REL (dBA)` to numeric (converting `'X'` placeholders to `NaN`) and dropped rows missing the target or any of the 5 categorical pillars, leaving **`1,479` validated analytical rows**.
- **Text & Key Normalization:** I normalized `Job Title` via regex (`r'[^a-zA-Z\s]'` $\rightarrow$ `''`, lowercase, stripped) to merge punctuation/casing variants into `199` clean titles, and explicitly coerced `NAICS Code` to string (`"488119"`, stripping trailing `.0`) so numeric Excel parsing never causes lookup mismatches during client-side dashboard inference.

#### 3. Retaining All 53 Mathematical Outliers on OHS Domain Grounds
Exploratory profiling of `NIOSH REL (dBA)` (`mean = 88.12 dBA`, `SD = 10.02 dBA`, `median = 87.70 dBA`, `min = 51.80`, `Q1 = 82.49`, `Q3 = 94.70`, `max = 116.70`, `skew = -0.2066`) yielded `1.5× IQR` bounds of **`[64.17, 113.02] dBA`**, flagging **`53` statistical outliers** (`44` low, `9` high).

I intentionally **retained all 53 outliers** rather than trimming or winsorizing them. Inspecting those records confirmed they are physically valid occupational extremes, not sensor glitches:
- **Low-end valid roles:** Race car `public relations` (`51.8 dBA`), airline `attendant` (`56.8 dBA`), and `team owner` (`58.0 dBA`).
- **High-end extreme hazards:** Firearms `shooter` (`114.0–115.0 dBA`) and electronics `demanufactorer` (`116.7 dBA`).

Dropping extreme dBA readings in an OHS model would blind the classifier to the exact high-impact tasks that cause rapid acoustic trauma.

![Personal Noise Exposure Distribution and Compliance Tiers](../../outputs/charts/01_noise_distribution_compliance.png)

#### 4. Why I Excluded `HPU (Y/N/U)`, `Exp. ototoxic chems. (Y/N/U)`, and Co-Measured Acoustic Columns
Out of the `31` merged columns, I retained only **4 pre-sampling operational predictors** (`NAICS Code`, `Job Title`, `Noise-generating activities`, `Noise type (C/IMP/I)`) and deliberately excluded:
- **`HPU (Y/N/U)` (Hearing Protection Use):** Contains `166` non-informative entries (`128` `'U'` Unknown, `23` `'X'`, `15` `NaN`) and represents worker PPE compliance *during* a survey rather than an intrinsic acoustic source. A predictive pre-sampling model must estimate ambient hazard *before* deciding whether hearing protection is required.
- **`Exp. ototoxic chems. (Y/N/U)`:** Contains `87` `'X'`/`NaN` entries and records chemical co-exposure rather than physical sound energy (`dBA`). While ototoxins compound hearing loss risk clinically, they do not generate decibels on a personal dosimeter.
- **Co-measured acoustic outputs (`OSHA PEL`, `OSHA AL`, `Leq`, `Dosimeter`):** `OSHA PEL (dBA)` (`206` `'X'` entries) and `Leq (dBA)` (`1,384` `'X'` entries) are simultaneous measurements from the same dosimetry shift. Including them would constitute trivial target leakage rather than genuine pre-sampling prediction.

#### 5. Chi-Square Independence & Collinearity Proof for Dropping `NORA Sector`
I tested each of the 5 categorical pillars against the binary `NIOSH REL (<85 vs. >=85 dBA)` target using Pearson Chi-Square tests (`outputs/metrics/chi_square_results.csv`):

| Categorical Pillar | Unique Categories | Pearson $\chi^2$ | Degrees of Freedom | $p$-value | Modeling Decision |
|---|---|---|---|---|---|
| `Job Title` | `199` | **`1053.3506`** | `198` | `1.24e-116` | **Keep** (Target-encoded) |
| `Noise-generating activities` | `97` | **`952.0908`** | `96` | `5.47e-141` | **Keep** (Target-encoded) |
| `NAICS Code` | `37` | **`835.1601`** | `36` | `4.64e-152` | **Keep** (Label-encoded) |
| `NORA Sector` | `8` | `479.4543` | `7` | `2.09e-99` | **Drop** (Collinear with NAICS) |
| `Noise type (C/IMP/I)` | `5` | `84.2768` | `4` | `2.16e-17` | **Keep** (Label-encoded) |

Because `NORA Sector` is a coarse aggregation of `NAICS Code`, I ran a contingency Chi-Square test directly between `NORA Sector` and `NAICS Code`, yielding **$\chi^2 = 9,964.9547, df = 252, p \approx 0.0$**. That empirical collinearity proof justified dropping `NORA Sector` from the model inputs while keeping the granular 6-digit `NAICS Code` (37 industry classifications) to avoid redundant splits—while retaining `NORA Sector` inside the exploratory dashboard for executive filtering.

![Feature Selection by Chi-Square Independence and Multicollinearity Audit](../../outputs/charts/03_chi_square_feature_importance.png)

---

## Capability 2: OHS Analytics — Replacing Manual Spreadsheets

### From Static Workbooks to Automated Stratification & Interactive Exploration

Manual Excel analysis obscures how exposure concentrates across industries and acoustic regimes. My automated pipeline replaces all manual aggregation steps and compiles a single static `dashboard_data.json` bundle powering [`dashboard/index.html`](../../dashboard/index.html).

Key analytical findings from the `1,479`-worker cohort:
- **High Overall Exceedance:** **`936` workers (`63.29%`)** meet or exceed the `85.0 dBA` NIOSH REL, while **`543` (`36.71%`)** remain below `85.0 dBA`.
- **3-Tier Regulatory Stratification:**
  - **Safe (`< 85.0 dBA`):** `543` (`36.71%`)
  - **Warning (`85.0 – 89.99 dBA`, Exceeds NIOSH REL):** `333` (`22.52%`)
  - **Danger (`>= 90.0 dBA`, Exceeds OSHA PEL):** `603` (`40.77%`)
- **Sector & Noise-Type Risk Concentration:** `Construction` shows **`100.0%` exceedance (`54/54`)**, `Wholesale and Retail Trade` shows **`91.6%` (`120/131`)**, and `Manufacturing` represents both the largest sample volume (`n = 526`, `35.56%`) and **`85.2%` exceedance (`448/526`)**. Impulse-containing noise patterns (`IMP/I`, `IMP`) exhibit the highest median exposure levels well above `90 dBA`, whereas continuous (`C`, `n = 862`) and intermittent (`I`, `n = 427`) noise span broad distributions driven by specific machinery and job roles.

![Occupational Noise Risk Landscape Across Sectors and Noise Types](../../outputs/charts/02_sector_and_noise_type_risk.png)

---

## Capability 3: Predictive Modeling — Classification, Decision Paths & Regression

### Approach Decisions & Rationale

#### 1. Stratified 70/30 Split & Pure-NumPy Auditable CART Implementation
I split the `1,479` records using a deterministic stratified 70/30 split (`1,035` train / `444` test, `random_state = 42`), preserving the exact `36.71% Safe / 63.29% Not Safe` class balance. To ensure zero opaque runtime dependencies and full client-side explainability in the dashboard, I implemented pure-NumPy `CARTDecisionTreeClassifier`, `CARTDecisionTreeRegressor`, and `RandomForestNoiseRegressor` classes in `src/noise_exposure/models.py` with `class_weight="balanced"` weighted-leaf semantics ($w_c = N / (2 \cdot N_c)$) and JSON tree export (`export_tree()` / `export_forest()`).

#### 2. Why I Replaced Sparse Label Encoding with Train-Only Target Encoding
`Job Title` (`199` categories) and `Noise-generating activities` (`97` categories) are high-cardinality nominal variables. Under integer `LabelEncoder`, arbitrary alphabetical IDs force a Decision Tree to waste depth isolating individual integer ranges (`NAICS Code` absorbed `54.35%` of split importance at Baseline Depth 7, while `Job Title` received only `22.10%`).

To fix this without introducing data leakage, I designed `TargetAndLabelEncoder`:
- **Fit strictly on `X_train` + continuous `y_train_dba`:** Maps each `Job Title` and `Noise-generating activity` to its training mean `NIOSH REL (dBA)` (with global training mean fallback for unseen categories during inference), while applying train-only integer mapping (`-1` unseen sentinel) to lower-cardinality `NAICS Code` (`37`) and `Noise type` (`5`).
- **Result:** Signal shifted directly onto the dominant causal predictors—`Job Title` importance rose to **`85.50%`** (Depth 5) and **`84.35%`** (Depth 7), lifting Test ROC AUC from **`0.9319`** to **`0.9460`** (Depth 5) and **`0.9429`** (Depth 7).

#### 3. Depth Pruning (`Depth 3–7`) & Prioritizing `Not Safe` Recall Over Raw Accuracy
Sweeping `max_depth` from `1` to `15` (`outputs/metrics/depth_sweep.csv`) demonstrates classic bias-variance trade-offs:
- Shallow trees (`Depth 2`) underfit (`Not Safe Recall = 82.21%`, dropping below the `85%` safety floor).
- Deep trees (`Depth >= 8`) push training accuracy up to `92.56%` without improving held-out test accuracy (`87.39%–87.84%`)—memorizing rare job titles.
- **The `Depth 3–7` Optimal Zone** balances generalization and safety recall:
  - **Enhanced Depth 5** delivers the highest operational safety recall (**`87.19%`**, only `36` false negatives out of `281` hazardous test cases) and **`0.9460` ROC AUC** at `86.94%` test accuracy.
  - **Enhanced Depth 7** delivers the highest test accuracy (**`88.06%`**), **`92.64%` Safe specificity**, **`95.24%` Not Safe precision**, and **`85.41%` Not Safe recall** (`0.9429` ROC AUC).

In occupational health, a False Negative (classifying a hazardous `>= 85 dBA` role as `Safe`) leaves workers unprotected against permanent hearing loss, whereas a False Positive triggers a relatively inexpensive verification survey. I therefore treat **`Not Safe Recall >= 85%`** as a hard deployment gate rather than optimizing raw accuracy alone.

![Depth Sweep Bias-Variance Trade-Off](../../outputs/charts/04_depth_sweep_bias_variance.png)

#### 4. Refining My MSc Implementation for Reproducible Production
When I refactored my original MSc script into this standalone Python package, I reviewed every metric calculation and encoding step and fixed two subtle issues from my earlier implementation:

1. **Explicit `Safe` / `Not Safe` Label Ordering in Classification Metrics:**  
   In my original MSc script, calling `classification_report(y_test, y_pred, target_names=['Safe', 'Not Safe'])` without an explicit `labels=['Safe', 'Not Safe']` argument caused scikit-learn to sort string labels alphabetically (`'Not Safe'` before `'Safe'`). As a result, my earlier report printed `Safe` recall (`141/163 = 86.50%`) under the `'Not Safe'` row, whereas true `'Not Safe'` recall from the confusion matrix (`TN=141, FP=22, FN=40, TP=241`) was `241/281 = 85.77%`—and the same transposition affected the depth-sweep recall table.  
   **How I fixed it here:** `evaluate_classification()` in `src/noise_exposure/models.py` enforces explicit `['Safe', 'Not Safe']` ordering (`TN`, `FP`, `FN`, `TP`), computing `recall_not_safe = TP / (TP + FN)` and `specificity_safe = TN / (TN + FP)` unambiguously across all models and all 15 sweep depths.
2. **Moving `BaselineLabelEncoder` Inside the Train/Test Split:**  
   In my initial MSc exploration, `LabelEncoder` was fit on the full dataset prior to splitting. When packaging this repository, I moved both `BaselineLabelEncoder` and `TargetAndLabelEncoder` strictly inside the training fold—fitting **only on `X_train`** (mapping unseen test categories cleanly to `-1` or the training global mean)—and implemented exact balanced weighted-leaf probabilities matching `class_weight='balanced'`. Reporting the leak-free results honestly shifts the numbers slightly compared to my earlier notebook:
   - **Baseline Label-Encoded (Depth 7):** `86.94%` test accuracy, `85.05%` Not Safe recall, `0.9319` ROC AUC (vs. `86.04%` / `0.9072` AUC in the initial script).
   - **Enhanced Target+Label (Depth 5):** `86.94%` test accuracy, `87.19%` Not Safe recall, `0.9460` ROC AUC.
   - **Enhanced Target+Label (Depth 7):** `88.06%` test accuracy, `85.41%` Not Safe recall, `0.9429` ROC AUC (matching my earlier `88.06%` test accuracy and `0.9430` AUC within `0.0001`).

![Baseline vs Target-Encoded Validation and ROC Comparison](../../outputs/charts/05_roc_and_confusion_comparison.png)

#### 5. Continuous `NIOSH REL (dBA)` Regression & 3-Tier Compliance Wrapper
Beyond binary classification, my MSc project specification established a continuous regression benchmark of **`MAE <= 4.0 dBA`**. Using the exact same 4 pre-sampling features, 70/30 stratified split, and leak-free `TargetAndLabelEncoder`, I trained both an interpretable single regression tree (`CARTDecisionTreeRegressor(max_depth=6)`) and a 50-tree ensemble (`RandomForestNoiseRegressor(n_estimators=50, max_depth=8)`):

- **`RandomForestNoiseRegressor (50 trees, depth=8)`:** Achieves **`MAE = 2.63 dBA`**, **`RMSE = 4.50 dBA`**, and **`R² = 0.8225`** on the 444 held-out test workers—comfortably beating the `MAE <= 4.0 dBA` target (`80.6%` of test residuals lie within $\pm 4.0\text{ dBA}$). Wrapping continuous predictions into the 3-tier OHS compliance bands (`<85`, `85–89.99`, `>=90 dBA`) yields **`79.73%` 3-tier accuracy** and **`88.97%` binary exceedance recall (`>=85 dBA`)**.
- **`CARTDecisionTreeRegressor (depth=6)`:** Achieves **`MAE = 2.70 dBA`**, **`RMSE = 4.64 dBA`**, **`R² = 0.8113`**, **`80.86%` 3-tier accuracy**, and **`91.10%` binary exceedance recall**, serving as the transparent step-by-step decision trace companion inside the dashboard whenever the Random Forest model is selected.

![Continuous NIOSH REL Random Forest Regression Evaluation](../../outputs/charts/06_regression_predicted_vs_actual.png)

---

## Verification

- **Reproducibility:** Running `scripts/run_pipeline.py` regenerates `outputs/metrics/pipeline_summary.json`, `depth_sweep.csv`, `chi_square_results.csv`, all 6 `300 DPI` PNG charts, and `dashboard/data/dashboard_data.json` deterministically with zero manual intervention.
- **Portfolio:** Hosted live at [`https://hs-devo.github.io/HS-Portfolio/#noise-exposure-analytics`](https://hs-devo.github.io/HS-Portfolio/#noise-exposure-analytics).
