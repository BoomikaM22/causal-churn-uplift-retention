# Dataset Documentation: Orange Belgium Customer Churn Uplift Dataset

## 1. Provenance & Citation
- **Source Paper:** Verhelst, T., Mercier, D., Shrestha, J., & Bontempi, G. (2023/2025). *"A churn prediction dataset from the telecom sector: a new benchmark for uplift modeling."* arXiv:2312.07206 / ECML-PKDD.
- **Repository:** `https://github.com/TheoVerhelst/Churn-Uplift-Dataset-Paper`
- **Local Dataset File:** `data/churn_uplift_anonymized (1).csv`
- **License:** Distributed for academic/research benchmarking under **CC BY-NC-ND 4.0** (Attribution-NonCommercial-NoDerivatives). Commercial redistribution or re-identification attempts are prohibited.

## 2. Verified Schema & Empirical Findings (Direct Inspection)
- **Dimensions:** 11,896 rows × 180 columns (`0` exact duplicate rows, `0` missing/null values).
- **Feature Columns (178 total):**
  - `PC1` – `PC160` (160 continuous numeric Principal Components derived from anonymized telecom customer attributes: usage, billing, tenure, tariff, and demographic signals).
  - `FACTOR1` – `FACTOR18` (18 anonymized categorical variables taking string levels `V1`..`V20`).
- **Treatment & Outcome Columns (2 total):**
  - `t` ∈ `{0, 1}`: Retention campaign treatment indicator (outbound retention call assignment).
    - `t = 0` (Control): **2,886** customers (**24.26%**)
    - `t = 1` (Treatment): **9,010** customers (**75.74%**)
  - `y` ∈ `{0, 1}`: Customer churn indicator within two months (`1` = churned, `0` = retained).
    - `y = 0` (Retained): **11,488** customers (**96.57%**)
    - `y = 1` (Churned): **408** customers (**3.43%**)
- **Joint `(t, y)` Contingency Table:**
  - `(t=0, y=0)`: 2,781 | `(t=0, y=1)`: 105 → Control churn rate = **3.6383%**
  - `(t=1, y=0)`: 8,707 | `(t=1, y=1)`: 303 → Treated churn rate = **3.3629%**
  - Unadjusted difference in churn rate (`P(Y=1|T=1) - P(Y=1|T=0)`): **-0.2753 percentage points** (i.e., +0.2753 pp raw retention gain).

## 3. Data Quality & Methodological Caveats Discovered
1. **Zero/Near-Zero Variance Columns:**
   - `FACTOR3` is strictly constant (`'V2'` across all 11,896 records).
   - `PC160` exhibits floating-point machine-epsilon variance (`std < 1e-12`, values around `1e-16`), indicating rank-deficient PCA projection. Both are dropped during feature preprocessing while preserved in raw dataset audit metadata.
2. **Heavy-Tailed PCA Outliers:**
   - Leading PCs contain extreme customer outliers (e.g., `PC1` max = `220.63`, `PC2` min = `-244.31` vs. std `4.27` and `3.59`), requiring robust scaling / clipping for linear propensity & outcome models.
3. **Non-Random Row Ordering (Wave Drift):**
   - Treatment rate shifts across file order (`68.16%` in the first 5,948 rows vs. `83.32%` in the second 5,948 rows). Naive unshuffled K-fold splitting introduces fold-level treatment shift; therefore, **all splits and CV folds MUST shuffle and stratify jointly on `(t, y)`**.
4. **Covariate-Dependent Treatment Assignment:**
   - Shuffled 5-fold cross-validated propensity models achieve ROC-AUC ≈ `0.641` (Logistic Regression) and `0.643` (Random Forest), confirming that treatment assignment `P(T=1|X)` is **not** uniformly random across customer covariates. However, 98% of estimated propensities fall within `[0.42, 0.96]`, supporting overlap/positivity under propensity-adjusted doubly robust estimation (`CausalForestDML`).
5. **Dataset Limitations:**
   - Severe outcome imbalance (3.43% positive churn) limits statistical power for small treatment-effect heterogeneity.
   - Anonymization (`PC1..PC160`, `FACTOR1..FACTOR18`) prevents direct domain naming of raw business attributes; interpretability operates on anonymized latent factors/components.
   - The observed intervention `t` represents a single binary retention call campaign; it does **not** experimentally test multiple discount tiers. Any multi-tier offer or revenue/cost curves in the Business Simulator are **explicitly labeled configurable business simulations**, not observed experimental effects.
